from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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
