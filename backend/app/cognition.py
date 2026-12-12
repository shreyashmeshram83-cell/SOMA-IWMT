from __future__ import annotations

from datetime import datetime, timezone
from functools import partial
import time
from typing import Any

import numpy as np
from jax import jit, numpy as jnp, vmap
from pymdp.agent import Agent
from pymdp import control
from pymdp import inference as pymdp_inference

from app.api.schemas import (
    AttentionSchema,
    CognitionPayload,
    MotorTargets,
    WorldStatePayload,
)


ENV_STATES = ("quiet", "active_motion", "abrupt_startle")
ENGAGEMENT_STATES = ("absent", "passive_present", "interacting")
HOMEOSTASIS_STATES = ("optimal", "fatigued_hot", "understimulated_bored")
VISION_OBSERVATIONS = ("none", "peripheral_motion", "face_centered", "rapid_approach")
AUDIO_OBSERVATIONS = ("silence", "ambient_airflow", "calm_speech", "startle_spike")
TACTILE_OBSERVATIONS = ("no_touch", "gentle_stroke", "rapid_tap")
INTEROCEPTION_OBSERVATIONS = ("nominal", "high_cpu_or_low_bat", "idle_stagnant")
ACTIONS = (
    "hold_idle",
    "orient_gaze_to_motion",
    "emit_curious_chirp",
    "enter_soothe_posture",
    "throttle_low_power",
)
POLICY_TRAJECTORIES = {
    "hold_idle": ("hold_idle", "hold_idle", "hold_idle"),
    "orient_gaze_to_motion": ("orient_gaze_to_motion", "hold_idle", "hold_idle"),
    "emit_curious_chirp": ("orient_gaze_to_motion", "emit_curious_chirp", "hold_idle"),
    "enter_soothe_posture": ("enter_soothe_posture", "enter_soothe_posture", "hold_idle"),
    "throttle_low_power": ("throttle_low_power", "enter_soothe_posture", "hold_idle"),
}


def _transition_matrix(changes: dict[tuple[int, int], float]) -> np.ndarray:
    matrix = np.eye(3, dtype=np.float64)
    for (destination, source), probability in changes.items():
        matrix[destination, source] += probability
        matrix[source, source] -= probability
    return matrix


def _action_transitions() -> list[np.ndarray]:
    unchanged = np.repeat(np.eye(3, dtype=np.float64)[:, :, None], len(ACTIONS), axis=2)
    engagement = unchanged.copy()
    engagement[:, :, 1] = _transition_matrix({(1, 0): 0.25, (2, 1): 0.15})
    engagement[:, :, 2] = _transition_matrix({(1, 0): 0.18, (2, 1): 0.25})
    engagement[:, :, 3] = _transition_matrix({(1, 2): 0.3})
    homeostasis = unchanged.copy()
    homeostasis[:, :, 2] = _transition_matrix({(0, 2): 0.2})
    homeostasis[:, :, 3] = _transition_matrix({(0, 1): 0.3})
    homeostasis[:, :, 4] = _transition_matrix({(0, 1): 0.6})
    return [unchanged, engagement, homeostasis]


def _likelihoods() -> list[np.ndarray]:
    vision_by_engagement = np.array(
        [
            [
                [0.85, 0.12, 0.02, 0.01],
                [0.05, 0.87, 0.03, 0.05],
                [0.05, 0.08, 0.02, 0.85],
            ],
            [
                [0.55, 0.08, 0.34, 0.03],
                [0.05, 0.35, 0.55, 0.05],
                [0.02, 0.1, 0.18, 0.7],
            ],
            [
                [0.2, 0.05, 0.7, 0.05],
                [0.02, 0.13, 0.65, 0.2],
                [0.01, 0.04, 0.15, 0.8],
            ],
        ],
        dtype=np.float64,
    )
    vision = np.transpose(vision_by_engagement, (2, 1, 0))
    return [
        vision,
        np.array(
            [
                [0.78, 0.2, 0.02],
                [0.12, 0.25, 0.03],
                [0.09, 0.5, 0.1],
                [0.01, 0.05, 0.85],
            ],
            dtype=np.float64,
        ),
        np.array(
            [
                [0.95, 0.6, 0.15],
                [0.04, 0.35, 0.45],
                [0.01, 0.05, 0.4],
            ],
            dtype=np.float64,
        ),
        np.array(
            [
                [0.82, 0.1, 0.12],
                [0.08, 0.82, 0.08],
                [0.1, 0.08, 0.8],
            ],
            dtype=np.float64,
        ),
    ]


def encode_observations(sensor: dict[str, Any]) -> dict[str, int]:
    vision = sensor["vision"]
    world_state = vision.get("world_state", {})
    objects = world_state.get("objects", [])
    has_held_or_novel = bool(world_state.get("unclassified_hand_item", False)) or any(
        isinstance(item, dict) and item.get("in_hand")
        for item in objects
    )
    motion = (
        0.0
        if sensor.get("self_generated_motion", False)
        else float(vision["motion_magnitude"])
    )
    face_count = int(vision["face_count"])
    face_x = vision["face_center_x"]
    face_centered = face_count > 0 and face_x is not None and 0.25 <= face_x <= 0.75
    if face_centered:
        vision_index = 2
    elif motion >= 5:
        vision_index = 3
    elif face_count > 0 or motion >= 0.5 or has_held_or_novel:
        vision_index = 1
    else:
        vision_index = 0

    rms = float(sensor["audio_rms"])
    if rms >= 0.18:
        audio_index = 3
    elif rms >= 0.025:
        audio_index = 2
    elif rms >= 0.003:
        audio_index = 1
    else:
        audio_index = 0

    velocity = float(sensor["trackpad_velocity"])
    pressure = float(sensor["trackpad_pressure"])
    if velocity >= 1.5:
        tactile_index = 2
    elif velocity >= 0.08 or pressure >= 0.15:
        tactile_index = 1
    else:
        tactile_index = 0

    battery = sensor["battery_percent"]
    overloaded = float(sensor["cpu_percent"]) >= 82 or (
        battery is not None and float(battery) <= 20
    )
    stagnant = (
        float(sensor["cpu_percent"]) <= 5
        and rms < 0.003
        and motion < 0.2
    )
    interoception_index = 1 if overloaded else 2 if stagnant else 0
    return {
        "vision_obs": vision_index,
        "audio_obs": audio_index,
        "tactile_obs": tactile_index,
        "interoception_obs": interoception_index,
    }


def compute_sensory_precision(sensor: dict[str, Any]) -> dict[str, float]:
    world_state = sensor.get("vision", {}).get("world_state", {})
    luminance = float(world_state.get("mean_luminance", 0))
    if not sensor.get("camera_available", False):
        vision = 0.25
    elif luminance <= 1:
        vision = 0.65
    elif luminance < 40:
        vision = 0.35
    elif luminance < 90:
        vision = 0.7
    else:
        vision = 1.0
    audio = 1.0 if sensor.get("audio_available", False) else 0.25
    if 1 < luminance < 40 and sensor.get("audio_available", False):
        audio = 1.2
    tactile = 1.0
    now = time.monotonic()
    interoception_age = now - float(sensor.get("interoception_updated_at", 0))
    interoception = 1.0 if interoception_age <= 2.0 else 0.55
    return {
        "vision_obs": vision,
        "audio_obs": audio,
        "tactile_obs": tactile,
        "interoception_obs": interoception,
    }


def _precision_weighted_likelihoods(
    likelihoods: list[Any],
    precisions: dict[str, float],
) -> list[jnp.ndarray]:
    weighted: list[jnp.ndarray] = []
    for matrix, modality in zip(
        likelihoods,
        ("vision_obs", "audio_obs", "tactile_obs", "interoception_obs"),
        strict=True,
    ):
        values = np.asarray(matrix, dtype=np.float64)
        exponent = min(1.25, max(0.25, precisions[modality]))
        values = np.power(np.maximum(values, 1e-12), exponent)
        values /= np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
        weighted.append(jnp.asarray(values, dtype=jnp.float32))
    return weighted


class ActiveInferenceModel:
    def __init__(self, curiosity: float = 0.5, stress_threshold: float = 0.7) -> None:
        self._A = _likelihoods()
        self._B = _action_transitions()
        self._D = [
            np.array([0.65 - 0.2 * curiosity, 0.25 + 0.12 * curiosity, 0.1 + 0.08 * curiosity]),
            np.array([0.45, 0.4, 0.15]),
            np.array([0.72, 0.14, 0.14]),
        ]
        self._D = [prior / prior.sum() for prior in self._D]
        self._C = self._preferences(curiosity, stress_threshold)
        self._agent = self._create_agent()
        self._precision_cache: dict[tuple[Any, ...], list[jnp.ndarray]] = {}
        self._adapted_cache_key: tuple[bytes, ...] | None = None

        policy_inference = partial(
            control.update_posterior_policies_inductive,
            self._agent.policies.policy_arr,
            A_dependencies=self._agent.A_dependencies,
            B_dependencies=self._agent.B_dependencies,
            use_utility=self._agent.use_utility,
            use_states_info_gain=self._agent.use_states_info_gain,
            use_param_info_gain=self._agent.use_param_info_gain,
            use_inductive=self._agent.use_inductive,
        )
        state_inference = partial(
            pymdp_inference.update_posterior_states,
            A_dependencies=self._agent.A_dependencies,
            B_dependencies=self._agent.B_dependencies,
            num_iter=self._agent.num_iter,
            method=self._agent.inference_algo,
            distr_obs=True,
            return_info=True,
        )

        def inference(
            observations: list[Any],
            empirical_prior: list[np.ndarray],
            aversive_strength: Any,
            circadian_alertness: Any,
            metabolic_load: Any,
            likelihoods: list[Any],
            transitions: list[Any],
        ) -> tuple[Any, Any, Any, Any]:
            observation_vectors = self._agent.process_obs(observations)
            posterior, diagnostics = vmap(state_inference)(
                likelihoods,
                transitions,
                observation_vectors,
                None,
                prior=empirical_prior,
            )
            latest_belief = [value[:, -1] for value in posterior]
            preferences = list(self._agent.C)
            preferences[0] = preferences[0].at[..., 3].add(-2.0 * aversive_strength)
            preferences[1] = preferences[1].at[..., 3].add(-2.0 * aversive_strength)
            preferences[2] = preferences[2].at[..., 2].add(-2.0 * aversive_strength)
            preferences[0] = preferences[0].at[..., 2].add(
                0.2 * (circadian_alertness - 0.5)
            )
            preferences[3] = preferences[3].at[..., 1].add(0.35 * metabolic_load)
            policy_posterior, negative_efe = vmap(policy_inference)(
                latest_belief,
                likelihoods,
                transitions,
                preferences,
                self._agent.E,
                self._agent.pA,
                self._agent.pB,
                I=self._agent.I,
                gamma=self._agent.gamma,
                inductive_epsilon=self._agent.inductive_epsilon,
            )
            return posterior, diagnostics["vfe"], policy_posterior, negative_efe

        self._inference = jit(inference)
        self._beliefs = [prior.copy() for prior in self._D]
        self._last_action = 0
        self._attention = np.full(4, 0.25, dtype=np.float64)

    @staticmethod
    def _preferences(curiosity: float, stress_threshold: float) -> list[np.ndarray]:
        preferences = [
            np.array([0.16, 0.28 + 0.12 * curiosity, 0.48, 0.08], dtype=np.float64),
            np.array([0.34, 0.2, 0.4 + 0.08 * curiosity, 0.06 + 0.08 * stress_threshold]),
            np.array([0.62, 0.3, 0.08], dtype=np.float64),
            np.array([0.74, 0.06 + 0.08 * stress_threshold, 0.2 - 0.08 * stress_threshold]),
        ]
        return [np.log(value / value.sum()) for value in preferences]

    def _create_agent(self) -> Agent:
        policies = np.array(
            [
                np.array(
                    [[ACTIONS.index(step)] * 3 for step in trajectory],
                    dtype=np.int64,
                )
                for trajectory in POLICY_TRAJECTORIES.values()
            ],
            dtype=np.int64,
        )
        return Agent(
            A=self._A,
            B=self._B,
            C=self._C,
            D=self._D,
            A_dependencies=[[0, 1], [0], [1], [2]],
            B_dependencies=[[0], [1], [2]],
            control_fac_idx=[0, 1, 2],
            policies=policies,
            policy_len=3,
            categorical_obs=False,
            inference_algo="fpi",
        )

    def warmup(self, sensor: dict[str, Any]) -> None:
        self.step(sensor)
        self.step(
            sensor,
            adapted_matrices=(
                [np.asarray(matrix) for matrix in self._agent.A],
                [np.asarray(matrix) for matrix in self._agent.B],
            ),
        )
        self._beliefs = [prior.copy() for prior in self._D]
        self._last_action = 0
        self._attention = np.full(4, 0.25, dtype=np.float64)

    def step(
        self,
        sensor: dict[str, Any],
        aversive_strength: float = 0.0,
        adapted_matrices: tuple[list[np.ndarray], list[np.ndarray]] | None = None,
        circadian_alertness: float = 0.5,
        metabolic_load: float = 0.0,
    ) -> CognitionPayload:
        if not np.isfinite(aversive_strength) or not 0 <= aversive_strength <= 1:
            raise ValueError("Aversive strength must be between 0 and 1")
        if not np.isfinite(circadian_alertness) or not 0 <= circadian_alertness <= 1:
            raise ValueError("Circadian alertness must be between 0 and 1")
        if not np.isfinite(metabolic_load) or not 0 <= metabolic_load <= 1:
            raise ValueError("Metabolic load must be between 0 and 1")
        started = time.perf_counter()
        sensory_precision = compute_sensory_precision(sensor)
        precision_key = tuple(
            sensory_precision[key]
            for key in (
                "vision_obs",
                "audio_obs",
                "tactile_obs",
                "interoception_obs",
            )
        )
        if adapted_matrices is None:
            cache_key: tuple[Any, ...] = ("base", precision_key)
            likelihoods = self._precision_cache.get(cache_key)
            if likelihoods is None:
                likelihoods = _precision_weighted_likelihoods(
                    self._agent.A,
                    sensory_precision,
                )
                self._precision_cache[cache_key] = likelihoods
            transitions = self._agent.B
            active_a = self._A
            active_b = self._B
        else:
            raw_likelihoods, transitions = adapted_matrices
            active_a = [np.asarray(matrix)[0] for matrix in raw_likelihoods]
            active_b = [np.asarray(matrix)[0] for matrix in transitions]
            matrix_sig = tuple(matrix.tobytes() for matrix in active_a)
            if matrix_sig != self._adapted_cache_key:
                self._precision_cache = {
                    key: value
                    for key, value in self._precision_cache.items()
                    if key[0] == "base"
                }
                self._adapted_cache_key = matrix_sig
            cache_key = ("adapted", precision_key)
            likelihoods = self._precision_cache.get(cache_key)
            if likelihoods is None:
                likelihoods = _precision_weighted_likelihoods(
                    raw_likelihoods,
                    sensory_precision,
                )
                self._precision_cache[cache_key] = likelihoods
        observations = encode_observations(sensor)
        if sensor.get("self_generated_audio", False):
            observations["audio_obs"] = 0
        indices = list(observations.values())
        predicted_priors = [
            active_b[f][:, :, self._last_action] @ self._beliefs[f]
            for f in range(3)
        ]
        factor_attention = (
            max(self._attention[0], self._attention[1]),
            max(self._attention[0], self._attention[2]),
            self._attention[3],
        )
        focused_priors = [
            np.power(np.maximum(prior, 1e-12), 1 + factor_attention[f] * 0.1)
            for f, prior in enumerate(predicted_priors)
        ]
        empirical_prior = [
            (prior / prior.sum())[None, :].astype(np.float32)
            for prior in focused_priors
        ]
        joint_environment_probability = float(
            np.sum(
                active_a[0][indices[0]]
                * predicted_priors[0][:, None]
                * predicted_priors[1][None, :]
                * active_a[1][indices[1], :, None]
            )
        )
        tactile_probability = float(active_a[2][indices[2]] @ predicted_priors[1])
        interoception_probability = float(
            active_a[3][indices[3]] @ predicted_priors[2]
        )
        surprisal = -sum(
            np.log(max(probability, 1e-12))
            for probability in (
                joint_environment_probability,
                tactile_probability,
                interoception_probability,
            )
        )

        encoded = [jnp.asarray([observation], dtype=jnp.int32) for observation in indices]
        posterior, variational_free_energy_values, policy_posterior, negative_efe = (
            self._inference(
                encoded,
                empirical_prior,
                np.float32(aversive_strength),
                np.float32(circadian_alertness),
                np.float32(metabolic_load),
                likelihoods,
                transitions,
            )
        )
        beliefs = [np.asarray(value).reshape(-1) for value in posterior]
        policy_probabilities = np.asarray(policy_posterior).reshape(-1)
        expected_free_energies = -np.asarray(negative_efe).reshape(-1)
        variational_free_energy = float(
            np.asarray(variational_free_energy_values).reshape(-1)[0]
        )
        if not (
            np.isfinite(surprisal)
            and np.isfinite(variational_free_energy)
            and np.isfinite(expected_free_energies).all()
            and np.isfinite(policy_probabilities).all()
        ):
            raise FloatingPointError("Active inference produced a non-finite result")

        self._beliefs = beliefs
        selected_policy_idx = int(np.argmax(policy_probabilities))
        selected_policy = ACTIONS[selected_policy_idx]
        trajectory = POLICY_TRAJECTORIES[selected_policy]
        selected_action = trajectory[0]
        self._last_action = ACTIONS.index(selected_action)
        salience = self._salience(indices, predicted_priors, active_a)
        self._attention = np.array([salience[key] for key in observations], dtype=np.float64)
        world_state = sensor.get("vision", {}).get("world_state", {})
        objects = [item for item in world_state.get("objects", []) if isinstance(item, dict)]
        if world_state.get("unclassified_hand_item") or any(item.get("in_hand") for item in objects):
            salience["vision_obs"] = max(salience["vision_obs"], 0.72)
        attention_schema = self._attention_schema(salience, observations, sensor)
        target = self._motor_targets(
            sensor,
            selected_action,
            observations["audio_obs"],
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        return CognitionPayload(
            type="cognition",
            timestamp=datetime.now(timezone.utc).isoformat(),
            tick_hz=10,
            compute_ms=elapsed_ms,
            observations=observations,
            beliefs={
                "env_activity": beliefs[0].tolist(),
                "user_engagement": beliefs[1].tolist(),
                "internal_homeostasis": beliefs[2].tolist(),
            },
            surprisal=float(surprisal),
            variational_free_energy=variational_free_energy,
            expected_free_energy=float(expected_free_energies[selected_policy_idx]),
            policy_scores={
                action: float(expected_free_energies[index])
                for index, action in enumerate(ACTIONS)
            },
            action=selected_action,
            attention_schema=attention_schema,
            motor_targets=target,
            world_state=WorldStatePayload.model_validate(world_state),
            policy_trajectory=list(trajectory),
            sensory_precision=sensory_precision,
            affect={
                "circadian_alertness": circadian_alertness,
                "metabolic_load": metabolic_load,
            },
            self_generated_audio=bool(sensor.get("self_generated_audio", False)),
            self_generated_motion=bool(sensor.get("self_generated_motion", False)),
        )

    def _salience(
        self,
        observations: list[int],
        priors: list[np.ndarray],
        likelihoods: list[np.ndarray],
    ) -> dict[str, float]:
        factors = (0, 0, 1, 2)
        values: dict[str, float] = {}
        for index, (observation, factor) in enumerate(zip(observations, factors)):
            if index == 0:
                probability = float(
                    np.sum(
                        likelihoods[index][observation]
                        * priors[0][:, None]
                        * priors[1][None, :]
                    )
                )
            else:
                probability = float(likelihoods[index][observation] @ priors[factor])
            values[("vision_obs", "audio_obs", "tactile_obs", "interoception_obs")[index]] = (
                float(np.clip(-np.log(max(probability, 1e-12)) / 5, 0, 1))
            )
        return values

    def _attention_schema(
        self,
        salience: dict[str, float],
        observations: dict[str, int],
        sensor: dict[str, Any],
    ) -> AttentionSchema:
        focus_target = max(salience, key=salience.get)
        focus_intensity = salience[focus_target]
        vision = sensor["vision"]
        world_state = vision.get("world_state", {})
        objects = [item for item in world_state.get("objects", []) if isinstance(item, dict)]
        held_object = next((item for item in objects if item.get("in_hand")), None)
        non_person = next((item for item in objects if item.get("label") != "person"), None)
        if focus_target == "vision_obs":
            if held_object is not None:
                cause = f"held_object:{held_object.get('label', 'item')}"
            elif world_state.get("unclassified_hand_item"):
                cause = "unrecognized_hand_item"
            elif non_person is not None:
                cause = f"detected_object:{non_person.get('label', 'item')}"
            else:
                cause = "centered_face" if observations[focus_target] == 2 else "motion_or_approach"
        elif focus_target == "audio_obs":
            cause = "sound_energy" if observations[focus_target] > 0 else "low_audio_energy"
        elif focus_target == "tactile_obs":
            cause = "trackpad_activity" if observations[focus_target] > 0 else "no_trackpad_activity"
        else:
            cause = "system_load" if observations[focus_target] == 1 else "low_activity"

        if vision["face_count"] > 0:
            inferred_intent = "social_presence"
            confidence = 0.65 if vision["face_center_x"] is not None else 0.55
        elif observations["tactile_obs"] > 0:
            inferred_intent = "direct_interaction"
            confidence = 0.62
        else:
            inferred_intent = "unobserved"
            confidence = 0.4
        if confidence < 0.55:
            inferred_intent = "neutral_ambiguous"
        state = self._beliefs
        object_curiosity = (
            0.85 if world_state.get("unclassified_hand_item") or held_object is not None
            else 0.55 if non_person is not None
            else 0.15
        )
        return AttentionSchema(
            focus_target=focus_target,
            salience_scores=salience,
            focus_intensity=focus_intensity,
            cause_of_focus=cause,
            internal_drives={
                "curiosity": float(state[0][1] + state[0][2]),
                "homeostasis": float(state[2][1]),
                "stimulation": float(state[2][2]),
                "object_curiosity": object_curiosity,
            },
            user_state={
                "voice_emotion": "neutral_ambiguous",
                "inferred_intent": inferred_intent,
                "confidence": confidence,
            },
        )

    def _motor_targets(
        self,
        sensor: dict[str, Any],
        action: str,
        audio_observation: int,
    ) -> MotorTargets:
        vision = sensor["vision"]
        world_state = vision.get("world_state", {})
        objects = [item for item in world_state.get("objects", []) if isinstance(item, dict)]
        focus_object = next(
            (item for item in objects if item.get("in_hand") or item.get("label") != "person"),
            None,
        )
        if focus_object is not None and action != "enter_soothe_posture":
            gaze_x = float(focus_object.get("center_x", 0.5))
            gaze_y = float(focus_object.get("center_y", 0.5))
        else:
            gaze_x = float(vision["face_center_x"]) if vision["face_center_x"] is not None else 0.5
            gaze_y = float(vision["face_center_y"]) if vision["face_center_y"] is not None else 0.5
        return MotorTargets(
            gaze_x=float(np.clip(gaze_x * 2 - 1, -1, 1)),
            gaze_y=float(np.clip(gaze_y * 2 - 1, -1, 1)),
            head_yaw=float(np.clip((gaze_x - 0.5) * 0.9, -0.45, 0.45)),
            head_pitch=float(np.clip((gaze_y - 0.5) * 0.6, -0.3, 0.3)),
            posture=(
                "soothe"
                if self._beliefs[2][1] > 0.55 or action == "enter_soothe_posture"
                else "attentive"
                if audio_observation >= 2
                else "curious"
                if action == "emit_curious_chirp"
                else "attentive"
            ),
        )

