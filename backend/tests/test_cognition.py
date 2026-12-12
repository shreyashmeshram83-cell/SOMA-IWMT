import time

import numpy as np
import pytest

from app.cognition import (
    ACTIONS,
    ActiveInferenceModel,
    encode_observations,
)
from app.sensors.state import SensorState


def test_sensor_values_are_discretized_into_expected_observation_spaces() -> None:
    sensor = SensorState().snapshot()
    sensor["vision"].update(face_count=1, face_center_x=0.5)
    sensor["audio_rms"] = 0.2
    sensor["trackpad_velocity"] = 2
    sensor["cpu_percent"] = 90

    observations = encode_observations(sensor)

    assert observations == {
        "vision_obs": 2,
        "audio_obs": 3,
        "tactile_obs": 2,
        "interoception_obs": 1,
    }


def test_pomdp_returns_finite_distinct_free_energy_measures() -> None:
    model = ActiveInferenceModel()
    payload = model.step(SensorState().snapshot())

    assert np.isfinite(payload.surprisal)
    assert np.isfinite(payload.variational_free_energy)
    assert np.isfinite(payload.expected_free_energy)
    assert set(payload.policy_scores) == set(ACTIONS)
    assert set(payload.beliefs) == {
        "env_activity",
        "user_engagement",
        "internal_homeostasis",
    }
    for belief in payload.beliefs.values():
        assert sum(belief) == pytest.approx(1, abs=1e-5)
        assert all(np.isfinite(value) for value in belief)


def test_centered_face_updates_user_engagement_belief() -> None:
    model = ActiveInferenceModel()
    sensor = SensorState().snapshot()
    sensor["camera_available"] = True
    sensor["interoception_updated_at"] = time.monotonic()
    sensor["vision"]["world_state"]["mean_luminance"] = 100
    sensor["vision"].update(face_count=1, face_center_x=0.5)

    payload = model.step(sensor)

    assert sum(payload.beliefs["user_engagement"][1:]) > 0.8


def test_audio_energy_changes_avatar_posture() -> None:
    sensor = SensorState().snapshot()
    sensor["audio_rms"] = 0.2

    payload = ActiveInferenceModel().step(sensor)

    assert payload.observations["audio_obs"] == 3
    assert payload.motor_targets.posture == "attentive"


def test_aversive_memory_bias_changes_policy_preferences_not_state_inference() -> None:
    sensor = SensorState().snapshot()
    baseline = ActiveInferenceModel().step(sensor)
    biased = ActiveInferenceModel().step(sensor, aversive_strength=1.0)

    for factor, beliefs in baseline.beliefs.items():
        assert biased.beliefs[factor] == pytest.approx(beliefs)
    assert biased.variational_free_energy == pytest.approx(
        baseline.variational_free_energy
    )
    assert biased.policy_scores != pytest.approx(baseline.policy_scores)


def test_system_overload_selects_low_power_embodiment() -> None:
    sensor = SensorState().snapshot()
    sensor["cpu_percent"] = 95
    sensor["interoception_updated_at"] = time.monotonic()

    payload = ActiveInferenceModel().step(sensor)

    assert payload.observations["interoception_obs"] == 1
    assert payload.action == "throttle_low_power"
    assert payload.motor_targets.posture == "soothe"


def test_warmed_pomdp_tick_stays_within_latency_budget() -> None:
    model = ActiveInferenceModel()
    sensor = SensorState().snapshot()
    model.step(sensor)

    durations = []
    for _ in range(10):
        started = time.perf_counter()
        model.step(sensor)
        durations.append((time.perf_counter() - started) * 1000)

    assert max(durations) < 12


def test_phase4_uses_three_step_policy_trajectories() -> None:
    model = ActiveInferenceModel()

    payload = model.step(SensorState().snapshot())

    assert len(payload.policy_trajectory) == 3
    assert set(payload.policy_trajectory).issubset(set(ACTIONS))
    assert payload.action == payload.policy_trajectory[0]
    assert len(payload.world_state.model_dump()) >= 10


def test_adapted_precision_cache_reuses_weighted_likelihoods() -> None:
    model = ActiveInferenceModel()
    sensor = SensorState().snapshot()
    adapted = (
        [np.expand_dims(matrix.copy(), axis=0) for matrix in model._A],
        [np.expand_dims(matrix.copy(), axis=0) for matrix in model._B],
    )

    first = model.step(sensor, adapted_matrices=adapted)
    cache_size_after_first = len(model._precision_cache)
    second = model.step(sensor, adapted_matrices=adapted)

    assert cache_size_after_first == 1
    assert len(model._precision_cache) == cache_size_after_first
    assert np.isfinite(first.variational_free_energy)
    assert np.isfinite(second.variational_free_energy)
    assert second.action in ACTIONS

