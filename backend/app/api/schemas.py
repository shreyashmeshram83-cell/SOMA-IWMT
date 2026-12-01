from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class UserState(BaseModel):
    voice_emotion: str
    inferred_intent: str
    confidence: float = Field(ge=0, le=1)


class AttentionSchema(BaseModel):
    focus_target: str
    salience_scores: dict[str, float]
    focus_intensity: float = Field(ge=0, le=1)
    cause_of_focus: str
    internal_drives: dict[str, float]
    user_state: UserState


class MotorTargets(BaseModel):
    gaze_x: float = Field(ge=-1, le=1)
    gaze_y: float = Field(ge=-1, le=1)
    head_yaw: float = Field(ge=-0.45, le=0.45)
    head_pitch: float = Field(ge=-0.3, le=0.3)
    posture: Literal["soothe", "curious", "attentive"]


class CognitionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["cognition"] = "cognition"
    timestamp: str
    tick_hz: int = Field(gt=0)
    compute_ms: float = Field(ge=0)
    observations: dict[str, int]
    beliefs: dict[str, list[float]]
    surprisal: float
    variational_free_energy: float
    expected_free_energy: float
    global_workspace_ignition: bool = False
    memory_recall_similarity: float = Field(default=0, ge=0, le=1)
    aversive_recall_active: bool = False
    memory_lookup_ms: float = Field(default=0, ge=0)
    policy_scores: dict[str, float]
    action: Literal[
        "hold_idle",
        "orient_gaze_to_motion",
        "emit_curious_chirp",
        "enter_soothe_posture",
        "throttle_low_power",
    ]
    attention_schema: AttentionSchema
    motor_targets: MotorTargets


class MemoryHistoryPoint(BaseModel):
    timestamp: str
    surprisal: float
    variational_free_energy: float
    expected_free_energy: float
    ignition: bool
    focus_target: str
    action: str
    recall_similarity: float
    lookup_ms: float


class MemoryHistoryResponse(BaseModel):
    profile_id: int
    points: list[MemoryHistoryPoint]
    aversive_episode_count: int
    dropped_samples: int
    last_lookup_ms: float
    last_recall_similarity: float
    worker_error: str | None


class StateExplanationResponse(BaseModel):
    question: str
    answer: str


class ProfileSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["profile"] = "profile"
    profile_id: int = Field(ge=1)
    refresh: bool = False


class TrackpadEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["trackpad"] = "trackpad"
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    pressure: float = Field(default=0, ge=0, le=1)


class CameraState(BaseModel):
    name: str
    detail: str
    status: Literal["ready", "limited", "offline"]
    rate: str


class VisionState(BaseModel):
    face_count: int
    hand_count: int
    face_center_x: float | None
    face_center_y: float | None
    motion_magnitude: float
    processing_rate: float
    mediapipe_available: bool
    detail: str


class SensorStatePayload(BaseModel):
    name: str
    detail: str
    status: Literal["ready", "limited", "offline"]
    rate: str


class TelemetryPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cpu_percent: float
    cpu_temperature_c: float | None
    cpu_thermal_stress_proxy: float | None = None
    battery_percent: float | None
    battery_charging: bool | None
    ram_percent: float
    audio_rms: float
    audio_spectrum: list[float]
    audio_rate_hz: float
    microphone: SensorStatePayload
    vision: VisionState
    trackpad_x: float
    trackpad_y: float
    trackpad_velocity: float
    trackpad_pressure: float
    cameras: list[CameraState]
