from __future__ import annotations

import threading
import time
from typing import Any


class SensorState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values: dict[str, Any] = {
            "audio_rms": 0.0,
            "audio_spectrum": [0.0] * 32,
            "audio_rate_hz": 0.0,
            "audio_available": False,
            "audio_detail": "Microphone unavailable",
            "trackpad_x": 0.5,
            "trackpad_y": 0.5,
            "trackpad_velocity": 0.0,
            "trackpad_pressure": 0.0,
            "trackpad_updated_at": time.monotonic(),
            "cpu_percent": 0.0,
            "cpu_temperature_c": None,
            "cpu_thermal_stress_proxy": None,
            "battery_percent": None,
            "battery_charging": None,
            "ram_percent": 0.0,
            "interoception_updated_at": 0.0,
            "camera_available": False,
            "camera_detail": "Laptop webcam unavailable",
            "camera_rate": 0.0,
            "vision": {
                "face_count": 0,
                "hand_count": 0,
                "face_center_x": None,
                "face_center_y": None,
                "motion_magnitude": 0.0,
                "processing_rate": 0.0,
                "mediapipe_available": False,
                "detail": "Vision worker not started",
                "world_state": {
                    "face_present": False,
                    "mouth_state": "closed",
                    "mouth_corner_state": "neutral",
                    "eyebrow_state": "relaxed",
                    "head_direction": "looking away",
                    "head_yaw": 0.0,
                    "head_pitch": 0.0,
                    "hand_gesture": "none",
                    "hand_position": "unknown",
                    "lighting": "unknown",
                    "mean_luminance": 0.0,
                    "objects": [],
                    "object_detail": "Object detector unavailable",
                    "updated_at": 0.0,
                    "unclassified_hand_item": False,
                },
            },
        }

    def update(self, **values: Any) -> None:
        with self._lock:
            self._values.update(values)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            result = dict(self._values)
            result["vision"] = dict(self._values["vision"])
            result["audio_spectrum"] = list(self._values["audio_spectrum"])
            return result
