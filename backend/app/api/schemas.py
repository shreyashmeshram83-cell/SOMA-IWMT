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


class ThoughtEvent(BaseModel):
    timestamp: str
    text: str
    trigger: Literal[
        "free_energy",
        "engagement_drop",
        "recall",
        "dream",
        "dream_synthesis",
        "dream_wake",
        "knowledge",
    ]
    cooled_down: bool = True


class WorldStatePayload(BaseModel):
    face_present: bool = False
    mouth_state: str = "closed"
    mouth_corner_state: str = "neutral"
    eyebrow_state: str = "relaxed"
    head_direction: str = "looking away"
    head_yaw: float = 0
    head_pitch: float = 0
    hand_gesture: str = "none"
    hand_position: str = "unknown"
    lighting: str = "unknown"
    mean_luminance: float = 0
    objects: list[dict[str, object]] = Field(default_factory=list)
    object_detail: str = "No room-object data"
    updated_at: float = 0
    unclassified_hand_item: bool = False


class ProactiveQuestionEvent(BaseModel):
    type: Literal["PROACTIVE_QUESTION"] = "PROACTIVE_QUESTION"
    timestamp: str
    question: str
    reason: Literal[
        "unrecognized_hand_item",
        "novel_object",
        "sad_expression",
        "memory_recall",
        "surprise_spike",
    ]
    topic: str | None = None
    emotion: str = "curious"
    interjection: str = "huh"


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
    sensory_precision: dict[str, float] = Field(default_factory=dict)
    affect: dict[str, float] = Field(default_factory=dict)
    self_generated_audio: bool = False
    self_generated_motion: bool = False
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
    world_state: WorldStatePayload = Field(default_factory=WorldStatePayload)
    policy_trajectory: list[str] = Field(default_factory=list)
    thought_event: ThoughtEvent | None = None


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
    evidence: list[str] = Field(default_factory=list)
    intent: str | None = None
    nars_statement: str | None = None
    knowledge_title: str | None = None
    emotion: str | None = None
    interjection: str | None = None


class WikipediaLookupResponse(BaseModel):
    title: str
    summary: str
    url: str


class SelfOutputEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["self_output"]
    channel: Literal["audio", "avatar_motion"]
    duration_ms: int = Field(ge=50, le=15000)


class ThoughtLogEntry(BaseModel):
    id: int
    timestamp: str
    trigger: str
    text: str
    f_value: float | None = None
    recall_similarity: float | None = None
    action: str | None = None


class ThoughtLogResponse(BaseModel):
    profile_id: int
    thoughts: list[ThoughtLogEntry]


class LearningCorrectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile_id: int = Field(ge=1)
    question: str = Field(min_length=1, max_length=240)
    answer: str = Field(min_length=1, max_length=1000)
    correction: str = Field(min_length=1, max_length=1000)
    source_label: str | None = Field(default=None, max_length=80)
    corrected_label: str | None = Field(default=None, max_length=80)


class LearningCorrectionResponse(BaseModel):
    accepted: bool
    message: str
    learned_object_label: str | None = None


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
    world_state: dict[str, object] = Field(default_factory=dict)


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
