import time
import sys
from types import SimpleNamespace

import numpy as np

from app.cognition import ActiveInferenceModel
from app.sensors.scene_observer import (
    DetectedObject,
    detect_objects,
    extract_world_state,
)
from app.reporting.reporter import (
    band_free_energy,
    band_fatigue,
    band_recall_similarity,
    build_thought_event,
    explain_state,
    route_intents,
    thought_event_signature,
)
from app.api.schemas import WorldStatePayload
from app import database
from app.graph_store import graph_query, infer_context, record_world_context
from app.sensors.state import SensorState


def _face() -> SimpleNamespace:
    points = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    points[61] = SimpleNamespace(x=0.42, y=0.52)
    points[291] = SimpleNamespace(x=0.58, y=0.52)
    points[13] = SimpleNamespace(x=0.5, y=0.48)
    points[14] = SimpleNamespace(x=0.5, y=0.57)
    points[107] = SimpleNamespace(x=0.42, y=0.35)
    points[336] = SimpleNamespace(x=0.58, y=0.35)
    points[33] = SimpleNamespace(x=0.42, y=0.43)
    points[263] = SimpleNamespace(x=0.58, y=0.43)
    points[1] = SimpleNamespace(x=0.5, y=0.46)
    return SimpleNamespace(landmark=points)


def test_scene_observer_extracts_geometry_and_lighting() -> None:
    frame = np.full((240, 320, 3), 180, dtype=np.uint8)

    world = extract_world_state(
        frame,
        [_face()],
        [],
        [DetectedObject("laptop", 0.91, "on the left", 0.20, 0.50)],
        time.monotonic(),
    )

    assert world["face_present"] is True
    assert world["mouth_state"] == "open"
    assert world["lighting"] == "well-lit room"
    assert world["head_direction"] == "looking directly at me"
    assert world["objects"][0]["label"] == "laptop"


def test_scene_observer_handles_missing_geometry_safely() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    world = extract_world_state(frame, [], [], [], time.monotonic())

    assert world["face_present"] is False
    assert world["head_direction"] == "looking away"
    assert world["hand_gesture"] == "none"
    assert world["lighting"] == "dim indoor light"


def test_detector_uses_hand_crop_to_locate_a_held_phone(monkeypatch) -> None:
    class FakeImage:
        def __init__(self, image_format, data):
            self.image_format = image_format
            self.data = data

    monkeypatch.setitem(
        sys.modules,
        "mediapipe",
        SimpleNamespace(Image=FakeImage, ImageFormat=SimpleNamespace(SRGB="srgb")),
    )

    class FakeDetector:
        def __init__(self):
            self.calls = 0

        def detect(self, image):
            self.calls += 1
            return SimpleNamespace(detections=[
                SimpleNamespace(
                    categories=[SimpleNamespace(category_name="cell phone", score=0.82)],
                    bounding_box=SimpleNamespace(
                        origin_x=30,
                        origin_y=30,
                        width=50,
                        height=60,
                    ),
                ),
            ])

    points = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
    points[0] = SimpleNamespace(x=0.45, y=0.4)
    points[1] = SimpleNamespace(x=0.55, y=0.65)
    detector = FakeDetector()

    objects = detect_objects(
        detector,
        np.zeros((240, 320, 3), dtype=np.uint8),
        (0.5, 0.5),
        hand_landmarks=SimpleNamespace(landmark=points),
        include_hand_crop=True,
        include_full_frame=False,
    )

    assert detector.calls == 1
    assert len(objects) == 1
    assert objects[0].label == "cell phone"
    assert objects[0].in_hand is True
    assert objects[0].position == "in your hand"


def test_reporter_routes_combined_intents_and_bands() -> None:
    question = "Why did the face policy change and what objects do you see?"

    intents = route_intents(question)

    assert "VISION_OBJECTS" in intents
    assert "USER_EXPRESSION" in intents
    assert "CAUSAL_WHY" in intents
    assert band_recall_similarity(0.44) == "unfamiliar"
    assert band_recall_similarity(0.60) == "faint deja vu"
    assert band_recall_similarity(0.80) == "sharp aversive recall"
    assert band_free_energy(2.6) == "startled"
    assert band_fatigue(0.7) == "heavy load"


def test_reporter_explains_action_with_current_model_evidence() -> None:
    payload = ActiveInferenceModel().step(SensorState().snapshot())

    answer = explain_state(
        payload,
        "Why did SOMA choose this action?",
        profile_id=1,
        aversive_episode_count=0,
        recall_similarity=0.0,
    )

    assert "The model selected" in answer
    assert "lowest expected free energy (G=" in answer
    assert f"F={payload.variational_free_energy:.3f}" in answer
    assert "not human-style reasoning" in answer


def test_reporter_declines_questions_outside_supported_facets() -> None:
    payload = ActiveInferenceModel().step(SensorState().snapshot())

    answer = explain_state(
        payload,
        "Write me a poem about the ocean",
        profile_id=1,
        aversive_episode_count=0,
        recall_similarity=0.0,
    )

    assert "could not match that question" in answer
    assert "stored memory" in answer


def test_reporter_answers_holding_question_with_detected_object() -> None:
    payload = ActiveInferenceModel().step(SensorState().snapshot())
    payload.world_state = WorldStatePayload(
        objects=[{
            "label": "cell phone",
            "confidence": 0.82,
            "position": "in your hand",
            "in_hand": True,
            "center_x": 0.5,
            "center_y": 0.5,
        }],
        object_detail="cell phone in your hand (0.82)",
    )

    answer = explain_state(
        payload,
        "What am I holding?",
        profile_id=1,
        aversive_episode_count=0,
        recall_similarity=0.0,
        corrections=[{
            "question": "What am I holding?",
            "correction": "You are holding a cup.",
        }],
    )

    assert "cell phone in your hand" in answer
    assert "confidence 0.82" in answer


def test_reporter_is_explicit_about_unsupported_charger_category() -> None:
    payload = ActiveInferenceModel().step(SensorState().snapshot())

    answer = explain_state(
        payload,
        "Is this a charger?",
        profile_id=1,
        aversive_episode_count=0,
        recall_similarity=0.0,
    )

    assert "cannot confirm a charger" in answer
    assert "no dedicated charger category" in answer


def test_decision_note_explains_high_free_energy_with_current_policy() -> None:
    payload = ActiveInferenceModel().step(SensorState().snapshot())
    payload = payload.model_copy(update={"variational_free_energy": 3.14})

    note = build_thought_event(payload, recall_similarity=0.1, previous_engagement=0.5)

    assert note is not None
    text, trigger = note
    assert trigger == "free_energy"
    assert "F=3.14" in text
    assert payload.action.replace("_", " ") in text
    assert "lowest expected free energy" in text
    assert "not a human feeling" in text


def test_decision_note_describes_partial_recall_without_claiming_same_scene() -> None:
    payload = ActiveInferenceModel().step(SensorState().snapshot())
    payload = payload.model_copy(update={"variational_free_energy": 0.1})

    note = build_thought_event(payload, recall_similarity=0.71, previous_engagement=0.5)

    assert note is not None
    text, trigger = note
    assert trigger == "recall"
    assert "similarity=0.71" in text
    assert "not proof" in text


def test_unchanged_decision_signal_has_the_same_deduplication_signature() -> None:
    payload = ActiveInferenceModel().step(SensorState().snapshot())
    first = payload.model_copy(update={"variational_free_energy": 3.1})
    second = payload.model_copy(update={"variational_free_energy": 4.2})
    first_event = build_thought_event(first, 0.1, 0.5)
    second_event = build_thought_event(second, 0.1, 0.5)

    assert first_event is not None
    assert second_event is not None
    assert thought_event_signature(first, 0.1, first_event) == thought_event_signature(
        second,
        0.1,
        second_event,
    )
    changed_action = second.model_copy(update={"action": "enter_soothe_posture"})
    changed_event = build_thought_event(changed_action, 0.1, 0.5)
    assert changed_event is not None
    assert thought_event_signature(changed_action, 0.1, changed_event) != (
        thought_event_signature(first, 0.1, first_event)
    )


def test_persistent_graph_records_context_and_supports_inference(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "graph.db")
    database.initialize()
    world = {
        "lighting": "dim indoor light",
        "hand_gesture": "open_palm",
        "mouth_corner_state": "raised",
        "head_direction": "looking directly at me",
        "objects": [{"label": "person", "confidence": 0.91}],
    }
    record_world_context(
        1,
        world,
        "orient_gaze_to_motion",
        fatigue=0.7,
        free_energy=2.8,
    )

    inferred = infer_context(
        1,
        {
            "lighting": "dim indoor light",
            "gesture": "open_palm",
            "expression": "raised",
            "head_direction": "looking directly at me",
        },
    )
    evidence = graph_query(1, ("person", "open_palm", "night", "dim indoor light"))

    assert inferred["available"] is True
    assert evidence
    assert any(row["subject"] == "person" or row["object"] == "person" for row in evidence)


def test_missing_sensor_context_does_not_infer_from_unknown_labels(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "unknown-context.db")
    database.initialize()

    inferred = infer_context(
        1,
        {
            "lighting": "unknown",
            "gesture": "none",
            "expression": "neutral",
            "head_direction": "looking away",
        },
    )

    assert inferred["available"] is False
