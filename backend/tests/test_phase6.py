import json
import time
import numpy as np
from fastapi.testclient import TestClient

from app import database
from app.cognition import ActiveInferenceModel
from app.curiosity_worker import (
    WikipediaLookupError,
    expand_knowledge_keywords,
    extract_top_keywords,
    match_knowledge_memories,
    search_knowledge_with_fallback,
    store_wikipedia_memory,
)
from app.main import app, cognition_runtime
from app.nars_reasoner import deduce_causal_implication
from app.reporting.semantic_parser import parse_question
from app.sensors.state import SensorState


def test_semantic_parser_extracts_causal_query_slots() -> None:
    parsed = parse_question("Why did you look away when I clapped?")

    assert parsed.query_type == "WHY"
    assert parsed.target_action == "look_away"
    assert parsed.cause_cue == "loud_audio"
    assert parsed.has_causal_frame is True


def test_phase6_causal_pipeline_explains_clap_and_reassures(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()

    with database.connect() as connection:
        connection.execute(
            """
            INSERT INTO episodes(profile_id, timestamp, ignition, sensor_snapshot, valence)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                1,
                "2026-01-01T00:00:00+00:00",
                2.9,
                json.dumps({
                    "observations": {"vision_obs": 1, "audio_obs": 3, "tactile_obs": 0, "interoception_obs": 0},
                    "action": "enter_soothe_posture",
                    "focus_target": "audio_obs",
                }),
                -1.0,
            ),
        )

    payload = ActiveInferenceModel().step(SensorState().snapshot())
    cognition_runtime._latest = payload.model_copy(update={"variational_free_energy": 1.1})

    with TestClient(app) as client:
        cognition_runtime._latest = payload.model_copy(update={"variational_free_energy": 1.1})
        response = client.get(
            "/api/memory/explain",
            params={"question": "Why did you look away when I clapped?", "profile_id": 1},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "EXPLAIN_CAUSE + REASSURE"
    assert "<loud_audio =/> look_away>" in body["nars_statement"]
    assert "clap" in body["answer"].lower()
    assert "2.90" in body["answer"]
    assert "calm now" in body["answer"].lower()


def test_wikipedia_context_is_recalled_in_chat_explain(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()
    store_wikipedia_memory(
        1,
        "Active inference",
        {
            "title": "Active inference",
            "summary": "Active inference is a theoretical framework in neuroscience and cognitive science.",
            "url": "https://en.wikipedia.org/?curid=123",
        },
    )

    matches = match_knowledge_memories(1, "Active inference")
    assert matches
    assert matches[0]["title"] == "Active inference"

    payload = ActiveInferenceModel().step(SensorState().snapshot())
    with TestClient(app) as client:
        cognition_runtime._latest = payload
        response = client.get(
            "/api/memory/explain",
            params={"question": "Active inference", "profile_id": 1},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "EXPLAIN_KNOWLEDGE"
    assert body["knowledge_title"] == "Active inference"
    assert "Active inference" in body["answer"]
    assert "theoretical framework" in body["answer"]


def test_knowledge_search_falls_back_to_duckduckgo(monkeypatch) -> None:
    def fail_wiki(_query: str) -> dict[str, str]:
        raise WikipediaLookupError("Wikipedia has no matching article", 404)

    monkeypatch.setattr("app.curiosity_worker.search_wikipedia", fail_wiki)
    monkeypatch.setattr(
        "app.curiosity_worker.search_duckduckgo_instant",
        lambda query: {
            "title": "DuckDuckGo Topic",
            "summary": f"Fallback summary for {query}.",
            "url": "https://duckduckgo.com/",
        },
    )

    result = search_knowledge_with_fallback("Unusual topic")

    assert result["title"] == "DuckDuckGo Topic"
    assert "Fallback summary" in result["summary"]


def test_top_keywords_and_background_expansion(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()

    summary = (
        "Naruto is a Japanese manga series written by Masashi Kishimoto. "
        "It follows Naruto Uzumaki, a ninja who dreams of becoming the Hokage."
    )
    keywords = extract_top_keywords("Naruto", "Naruto", summary, limit=3)
    assert len(keywords) == 3
    assert "Naruto Uzumaki" in keywords
    assert "Masashi Kishimoto" in keywords

    expanded = expand_knowledge_keywords(
        1,
        "Naruto",
        keywords,
        fetcher=lambda kw: {
            "title": kw,
            "summary": f"Details about {kw}.",
            "url": "https://en.wikipedia.org/?curid=999",
        },
    )
    assert len(expanded) == 3
    matches = match_knowledge_memories(1, "Masashi Kishimoto")
    assert matches and matches[0]["title"] == "Masashi Kishimoto"


def test_causal_question_is_not_hijacked_by_stored_wikipedia_memory(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()
    store_wikipedia_memory(
        1,
        "Naruto",
        {
            "title": "Naruto",
            "summary": "Naruto is a Japanese manga series written by Masashi Kishimoto.",
            "url": "https://en.wikipedia.org/?curid=111",
        },
    )
    with database.connect() as connection:
        connection.execute(
            """
            INSERT INTO episodes(profile_id, timestamp, ignition, sensor_snapshot, valence)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                1,
                "2026-01-01T00:00:00+00:00",
                2.9,
                json.dumps({
                    "observations": {"vision_obs": 1, "audio_obs": 3, "tactile_obs": 0, "interoception_obs": 0},
                    "action": "enter_soothe_posture",
                    "focus_target": "audio_obs",
                }),
                -1.0,
            ),
        )

    payload = ActiveInferenceModel().step(SensorState().snapshot())
    with TestClient(app) as client:
        cognition_runtime._latest = payload.model_copy(update={"variational_free_energy": 0.92})
        response = client.get(
            "/api/memory/explain",
            params={"question": "Why did you look away when I clapped?", "profile_id": 1},
        )

    body = response.json()
    assert body["intent"] == "EXPLAIN_CAUSE + REASSURE"
    assert body["knowledge_title"] is None
    assert "naruto" not in body["answer"].lower()
    assert "clap" in body["answer"].lower()


def test_curiosity_gap_and_user_teaching_locks_into_memory(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()

    payload = ActiveInferenceModel().step(SensorState().snapshot())
    with TestClient(app) as client:
        cognition_runtime._latest = payload
        unknown = client.get(
            "/api/memory/explain",
            params={"question": "What do you think about Sasuke?", "profile_id": 1},
        ).json()
        assert unknown["intent"] == "EXPRESS_CURIOSITY"
        assert "tell me" in unknown["answer"].lower()

        taught = client.get(
            "/api/memory/explain",
            params={"question": "He is an anime character from Konoha", "profile_id": 1},
        ).json()
        assert taught["intent"] == "LEARN_AND_LOCK"
        assert taught["knowledge_title"] == "Sasuke"
        assert "locked" in taught["answer"].lower()

        followup = client.get(
            "/api/memory/explain",
            params={"question": "What do you think about Sasuke?", "profile_id": 1},
        ).json()
        assert followup["intent"] == "EXPLAIN_KNOWLEDGE"
        assert "konoha" in followup["answer"].lower()


def test_unrelated_subject_does_not_false_match_manga_stop_words(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()
    store_wikipedia_memory(
        1,
        "Manga",
        {
            "title": "Manga",
            "summary": "Manga are comics or graphic novels about Japanese art and culture.",
            "url": "https://en.wikipedia.org/?curid=222",
        },
    )

    payload = ActiveInferenceModel().step(SensorState().snapshot())
    with TestClient(app) as client:
        cognition_runtime._latest = payload
        response = client.get(
            "/api/memory/explain",
            params={"question": "what do you think about sasuke", "profile_id": 1},
        ).json()

    assert response["intent"] == "EXPRESS_CURIOSITY"
    assert response["knowledge_title"] is None
    assert "sasuke" in response["answer"].lower()
    assert "manga" not in response["answer"].lower()


def test_social_chat_greetings_and_wellbeing_use_live_state(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()
    sensor = SensorState().snapshot()
    sensor["vision"]["world_state"]["face_present"] = True
    sensor["vision"]["world_state"]["mouth_corner_state"] = "smiling"
    model = ActiveInferenceModel()
    model.step(sensor)
    payload = model.step(sensor)

    with TestClient(app) as client:
        cognition_runtime._latest = payload
        hi = client.get("/api/memory/explain", params={"question": "Hi", "profile_id": 1}).json()
        how = client.get("/api/memory/explain", params={"question": "how are u", "profile_id": 1}).json()
        doing = client.get("/api/memory/explain", params={"question": "what u doing", "profile_id": 1}).json()

    assert hi["intent"] == "SOCIAL_GREETING"
    assert "smiling" in hi["answer"].lower()
    assert how["intent"] == "SOCIAL_WELLBEING"
    assert "f=" in how["answer"].lower()
    assert doing["intent"] == "SOCIAL_ACTIVITY"


def test_voice_tts_arousal_modulation_self_filter_and_ws_stream(
    tmp_path,
    monkeypatch,
) -> None:
    from app.main import self_output_filter
    from app.sensors.voice_tts import (
        arousal_to_length_scale,
        build_voice_audio_chunks,
        synthesize_voice_wav,
    )

    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()

    assert arousal_to_length_scale(0.95) < arousal_to_length_scale(0.1)

    result = synthesize_voice_wav(
        "I turned away because your clap spiked my surprise.",
        arousal=0.8,
        emotion="startled",
        interjection="woahh",
    )
    assert result.spoken_text.lower().startswith("woahh")
    assert result.duration_ms >= 300
    chunks = build_voice_audio_chunks(result)
    assert chunks and chunks[0]["type"] == "VOICE_AUDIO"

    self_output_filter.mark_output("audio", 3500, now=100.0)
    assert self_output_filter.audio_is_self_generated(now=103.0) is True
    assert self_output_filter.audio_is_self_generated(now=103.6) is False

    payload = ActiveInferenceModel().step(SensorState().snapshot())
    with TestClient(app) as client:
        with client.websocket_connect("/stream/cognition") as socket:
            cognition_runtime._latest = payload
            response = client.get(
                "/api/memory/explain",
                params={"question": "Hi", "profile_id": 1, "speak": True},
            )
            assert response.status_code == 200
            received_types = []
            for _ in range(10):
                msg = socket.receive_json()
                received_types.append(msg.get("type"))
                if msg.get("type") == "VOICE_AUDIO":
                    assert msg["audio_base64"]
                    assert msg["emotion"]
                    break
            assert "VOICE_AUDIO" in received_types


def test_object_detection_wires_into_pomdp_gaze_and_attention() -> None:
    sensor = SensorState().snapshot()
    sensor["cpu_percent"] = 25.0
    sensor["camera_available"] = True
    sensor["interoception_updated_at"] = time.monotonic()
    sensor["vision"]["world_state"]["mean_luminance"] = 100.0
    sensor["vision"]["world_state"]["objects"] = [
        {
            "label": "cup",
            "confidence": 0.88,
            "position": "in your hand",
            "center_x": 0.85,
            "center_y": 0.25,
            "in_hand": True,
        }
    ]
    model = ActiveInferenceModel()
    model.step(sensor)
    payload = model.step(sensor)

    assert payload.observations["vision_obs"] >= 1
    assert payload.attention_schema.cause_of_focus == "held_object:cup"
    assert payload.attention_schema.internal_drives["object_curiosity"] >= 0.8
    assert payload.motor_targets.gaze_x > 0.4


def test_proactive_question_gate_and_teach_back_updates_object_labels(
    tmp_path,
    monkeypatch,
) -> None:
    from app.main import self_output_filter
    from app.graph_store import learned_corrections

    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()

    cognition_runtime._last_proactive_at = 0.0
    cognition_runtime._asked_object_labels.clear()
    cognition_runtime._pending_curiosity.clear()
    cognition_runtime._sad_streak = 0
    self_output_filter._audio_until = 0.0

    sensor = SensorState().snapshot()
    sensor["cpu_percent"] = 25.0
    sensor["vision"]["world_state"]["objects"] = [
        {
            "label": "remote",
            "confidence": 0.72,
            "position": "in your hand",
            "center_x": 0.5,
            "center_y": 0.5,
            "in_hand": True,
        }
    ]
    model = ActiveInferenceModel()
    model.step(sensor)
    payload = model.step(sensor)

    # Suppressed while user is speaking (audio_obs >= 2)
    speaking_payload = payload.model_copy(
        update={"observations": {**payload.observations, "audio_obs": 2}}
    )
    assert cognition_runtime.evaluate_proactive_question(speaking_payload, 0.0, now=100.0) is None

    # Suppressed while SOMA itself is speaking
    self_output_filter.mark_output("audio", 1000, now=100.0)
    assert cognition_runtime.evaluate_proactive_question(payload, 0.0, now=100.5) is None

    # Fires on novel object once both are silent
    proactive = cognition_runtime.evaluate_proactive_question(payload, 0.0, now=102.0)
    assert proactive is not None
    assert proactive.reason == "novel_object"
    assert "remote" in proactive.question.lower()

    # Answering SOMA's proactive question locks both knowledge and learned_object_labels
    with TestClient(app) as client:
        cognition_runtime._latest = payload
        reply = client.get(
            "/api/memory/explain",
            params={"question": "It is a power bank", "profile_id": 1},
        ).json()
    assert reply["intent"] == "LEARN_AND_LOCK"
    assert reply["knowledge_title"] == "power bank"
    _, learned_labels = learned_corrections(1)
    assert learned_labels.get("remote") == "power bank"


def test_proactive_question_detects_sad_expression_after_streak(
    tmp_path,
    monkeypatch,
) -> None:
    from app.main import self_output_filter

    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()
    cognition_runtime._last_proactive_at = 0.0
    cognition_runtime._asked_object_labels.clear()
    cognition_runtime._pending_curiosity.clear()
    cognition_runtime._sad_streak = 0
    self_output_filter._audio_until = 0.0

    sensor = SensorState().snapshot()
    sensor["cpu_percent"] = 25.0
    sensor["camera_available"] = True
    sensor["interoception_updated_at"] = time.monotonic()
    sensor["vision"]["world_state"]["mean_luminance"] = 100.0
    sensor["vision"]["face_count"] = 1
    sensor["vision"]["face_center_x"] = 0.5
    sensor["vision"]["world_state"]["face_present"] = True
    sensor["vision"]["world_state"]["mouth_corner_state"] = "lowered"
    sensor["vision"]["world_state"]["eyebrow_state"] = "furrowed"
    model = ActiveInferenceModel()
    model.step(sensor)
    payload = model.step(sensor)

    asked = None
    for step in range(8):
        asked = cognition_runtime.evaluate_proactive_question(payload, 0.0, now=200.0 + step * 0.1)
    assert asked is not None
    assert asked.reason == "sad_expression"
    assert "sad" in asked.question.lower()


def test_rolling_vote_buffer_locks_at_three_of_six_and_decays() -> None:
    from app.sensors.scene_observer import DetectedObject
    from app.sensors.vision import RollingObjectVoteBuffer

    buffer = RollingObjectVoteBuffer(maxlen=6, min_votes=3, decay_seconds=1.5)
    cup = DetectedObject("cup", 0.34, "in your hand", 0.5, 0.5, in_hand=True, x1=0.4, y1=0.4, x2=0.6, y2=0.6)

    assert buffer.update([cup], now=10.0)[0].label == "cup"
    assert buffer.update([], now=10.1) == []
    buffer.update([cup], now=10.2)
    buffer.update([cup], now=10.3)

    # 3 votes in last 6 frames locks held_object across empty frames for 1.5s
    held_during_gap = buffer.update([], now=11.0)
    assert len(held_during_gap) == 1
    assert held_during_gap[0].label == "cup"

    # Once votes fall below 3/6 and 1.5s decay expires, it clears
    buffer.update([], now=11.2)
    assert buffer.update([], now=12.8) == []


def test_few_shot_visual_prototype_binding_and_recall(
    tmp_path,
    monkeypatch,
) -> None:
    from app.sensors.vision import match_visual_prototype, store_visual_prototype
    from app.main import webcam_worker

    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()

    rng = np.random.default_rng(77)
    cube_crop = np.zeros((256, 256, 3), dtype=np.uint8)
    cube_crop[40:210, 40:210] = (30, 180, 220)
    cube_crop[80:160, 80:160] = (200, 50, 40)
    noisy_cube = np.clip(cube_crop.astype(np.int16) + rng.integers(-6, 7, cube_crop.shape), 0, 255).astype(np.uint8)
    different_crop = np.full((256, 256, 3), 240, dtype=np.uint8)

    store_visual_prototype(1, "Rubik's cube", cube_crop)
    matched = match_visual_prototype(1, noisy_cube)
    assert matched is not None
    assert matched[0] == "Rubik's cube"
    assert matched[1] > 0.80
    assert match_visual_prototype(1, different_crop) is None

    # Test end-to-end Chat visual teaching ("Remember this as ...")
    with webcam_worker._focus_lock:
        webcam_worker._latest_hand_crop = cube_crop
    payload = ActiveInferenceModel().step(SensorState().snapshot())
    with TestClient(app) as client:
        cognition_runtime._latest = payload
        resp = client.get(
            "/api/memory/explain",
            params={"question": "Remember this as my custom mug", "profile_id": 1},
        ).json()
    assert resp["intent"] == "LEARN_AND_LOCK"
    assert resp["knowledge_title"] == "custom mug"
    recalled = match_visual_prototype(1, noisy_cube)
    assert recalled is not None and recalled[0] == "custom mug"


def test_identity_query_and_dual_threshold_nms_yolo_parser() -> None:
    from app.sensors.vision import YoloOnnxDetector

    payload = ActiveInferenceModel().step(SensorState().snapshot())
    with TestClient(app) as client:
        cognition_runtime._latest = payload
        who = client.get("/api/memory/explain", params={"question": "who are you?", "profile_id": 1}).json()
    assert who["intent"] == "SOCIAL_IDENTITY"
    assert "soma" in who["answer"].lower()

    # Verify YOLO post-NMS & raw tensor output parsing respects conf_threshold
    fake_detector = object.__new__(YoloOnnxDetector)
    fake_detector.input_size = 640
    fake_detector.input_name = "images"

    class FakeSession:
        def run(self, _out, _inp):
            # [1, N, 6] post-NMS format: class 41='cup' at 0.34, class 39='bottle' at 0.62
            return [np.array([[[100, 100, 220, 260, 0.34, 41], [300, 120, 420, 380, 0.62, 39]]], dtype=np.float32)]

    fake_detector.session = FakeSession()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    full_pass = fake_detector.detect_bgr(frame, conf_threshold=0.45)
    hand_pass = fake_detector.detect_bgr(frame, conf_threshold=0.28)
    assert [item[0] for item in full_pass] == ["bottle"]
    assert [item[0] for item in hand_pass] == ["cup", "bottle"]
