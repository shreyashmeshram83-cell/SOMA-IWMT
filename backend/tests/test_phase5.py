import json
import time
from contextlib import closing

import numpy as np
import pytest

from app import database
from app.affect_state import AFFECT_HALF_LIFE_SECONDS, AffectiveState
from app.cognition import (
    ActiveInferenceModel,
    compute_sensory_precision,
    encode_observations,
)
from app.curiosity_worker import search_wikipedia, store_wikipedia_memory
from app.dreamer import (
    DREAM_ABSENCE_SECONDS,
    DreamState,
    consolidate_high_surprise_memories,
)
from app.memory import EpisodicMemoryWorker
from app.sensors.state import SensorState
from app.self_filter import SelfOutputFilter


def test_dream_state_enters_after_two_minutes_and_wakes_on_activity() -> None:
    state = DreamState()
    sensor = SensorState().snapshot()
    sensor["trackpad_updated_at"] = 0

    assert not state.update(sensor, now=10).entered
    started = state.update(sensor, now=10 + DREAM_ABSENCE_SECONDS)
    assert started.entered and started.synthesis_due and state.active

    sensor["audio_rms"] = 0.2
    awake = state.update(sensor, now=10 + DREAM_ABSENCE_SECONDS + 0.02)
    assert awake.woke and not state.active


def test_dream_consolidation_records_new_episode_once(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()
    with closing(database.connect()) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO episodes(
                    profile_id, timestamp, ignition, sensor_snapshot, valence
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    1,
                    "2025-01-01T22:00:00+00:00",
                    3.2,
                    json.dumps({
                        "action": "orient_gaze_to_motion",
                        "policy_scores": {
                            "hold_idle": 1.2,
                            "orient_gaze_to_motion": 0.7,
                        },
                        "world_state": {
                            "lighting": "dim indoor light",
                            "objects": [{"label": "cup", "confidence": 0.9}],
                        },
                    }),
                    -1,
                ),
            )

    first = consolidate_high_surprise_memories(1)
    second = consolidate_high_surprise_memories(1)

    assert first.replay_count == 1
    assert first.policy_weights == {"orient_gaze_to_motion": 1.0}
    assert second.replay_count == 0
    with closing(database.connect()) as connection:
        synthesis_count = connection.execute(
            "SELECT COUNT(*) FROM dream_syntheses WHERE profile_id=1"
        ).fetchone()[0]
        graph_edge_count = connection.execute(
            "SELECT COUNT(*) FROM graph_edges WHERE profile_id=1"
        ).fetchone()[0]
    assert synthesis_count == 2
    assert graph_edge_count > 0


def test_affect_uses_slow_decay_and_clamped_sensor_load() -> None:
    affect = AffectiveState()
    sensor = SensorState().snapshot()
    sensor["cpu_percent"] = 100
    start = time.monotonic()
    first = affect.update(
        sensor,
        free_energy=4,
        recall_similarity=0.9,
        timestamp=start,
    )
    second = affect.update(
        sensor,
        free_energy=4,
        recall_similarity=0.9,
        timestamp=start + AFFECT_HALF_LIFE_SECONDS,
    )
    third = affect.update(
        sensor,
        free_energy=4,
        recall_similarity=0.9,
        timestamp=start + 2 * AFFECT_HALF_LIFE_SECONDS,
    )

    assert first.metabolic_load == 1
    assert -1 <= first.valence <= 1
    assert 0 <= first.arousal <= 1
    assert third.valence - second.valence == pytest.approx(
        (second.valence - first.valence) / 2,
        abs=0.01,
    )


def test_sensor_precision_downweights_dim_vision_and_preserves_signal_observations() -> None:
    sensor = SensorState().snapshot()
    sensor["camera_available"] = True
    sensor["audio_available"] = True
    sensor["vision"]["world_state"]["mean_luminance"] = 20
    sensor["vision"]["motion_magnitude"] = 6
    sensor["trackpad_updated_at"] = time.monotonic() - 2

    precision = compute_sensory_precision(sensor)
    observation = encode_observations(sensor)
    payload = ActiveInferenceModel().step(sensor)

    assert precision["vision_obs"] < precision["audio_obs"]
    assert observation["vision_obs"] == 3
    assert payload.sensory_precision == precision


def test_self_output_filter_suppresses_only_marked_output_window() -> None:
    filter_state = SelfOutputFilter()
    filter_state.mark_output("audio", 300, now=10)

    assert filter_state.audio_is_self_generated(now=10.1)
    assert not filter_state.audio_is_self_generated(now=10.31)
    assert not filter_state.motion_is_self_generated(now=10.1)


def test_self_generated_audio_is_tagged_and_removed_from_observation() -> None:
    sensor = SensorState().snapshot()
    sensor["audio_rms"] = 0.3
    sensor["self_generated_audio"] = True

    payload = ActiveInferenceModel().step(sensor)

    assert payload.observations["audio_obs"] == 0
    assert payload.self_generated_audio


def test_mistake_learning_penalizes_selected_action_and_persists_outcome(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()
    model = ActiveInferenceModel()
    worker = EpisodicMemoryWorker()
    worker.configure_profile(1, model._A, model._B)
    worker._process_tick(_tick(energy=1.0))
    worker._process_tick(_tick(energy=3.0))

    outcomes = worker._concentrations[1][1]
    assert all(np.isfinite(matrix).all() for matrix in outcomes)
    with closing(database.connect()) as connection:
        outcome = connection.execute(
            """
            SELECT action, post_action_free_energy, penalty,
                   length(context_hypervector)
            FROM action_outcomes
            """
        ).fetchone()
    assert outcome[:3] == (
        "orient_gaze_to_motion",
        3.0,
        pytest.approx(0.064),
    )
    assert outcome[3] == 512


def test_wikipedia_search_sends_topic_with_bounded_timeout(monkeypatch) -> None:
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self, _):
            return json.dumps({
                "query": {
                    "pages": {
                        "42": {
                            "pageid": 42,
                            "title": "Waveguide",
                            "extract": "A structure that guides waves.",
                        }
                    }
                }
            }).encode()

    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr("app.curiosity_worker.urlopen", fake_urlopen)
    result = search_wikipedia("waveguide")

    assert result["title"] == "Waveguide"
    assert "gsrsearch=waveguide" in captured["url"]
    assert captured["timeout"] == 2.0
    assert "audio" not in captured["url"]


def test_wikipedia_result_is_saved_with_a_packed_4096_bit_memory(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    database.initialize()

    store_wikipedia_memory(
        1,
        "waveguide",
        {
            "title": "Waveguide",
            "summary": "A structure that guides waves.",
            "url": "https://en.wikipedia.org/?curid=42",
        },
    )

    with closing(database.connect()) as connection:
        row = connection.execute(
            "SELECT query, title, length(hypervector) FROM knowledge_memories"
        ).fetchone()
    assert row == ("waveguide", "Waveguide", 512)


def _tick(*, energy: float):
    from app.memory import MemoryTick

    return MemoryTick(
        profile_id=1,
        timestamp="2025-01-01T00:00:00+00:00",
        surprisal=2.2,
        variational_free_energy=energy,
        expected_free_energy=1.1,
        observations={
            "vision_obs": 1,
            "audio_obs": 2,
            "tactile_obs": 0,
            "interoception_obs": 0,
        },
        beliefs={
            "env_activity": (0.2, 0.7, 0.1),
            "user_engagement": (0.1, 0.8, 0.1),
            "internal_homeostasis": (0.8, 0.1, 0.1),
        },
        focus_target="vision_obs",
        action="orient_gaze_to_motion",
        ignition=False,
    )
