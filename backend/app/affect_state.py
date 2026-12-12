from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any


AFFECT_HALF_LIFE_SECONDS = 7.5 * 60


@dataclass(frozen=True)
class AffectSnapshot:
    valence: float
    arousal: float
    circadian_alertness: float
    metabolic_load: float

    @property
    def caution_bias(self) -> float:
        return min(1.0, max(0.0, (-self.valence) * 0.35 + self.arousal * 0.12))


class AffectiveState:
    def __init__(self) -> None:
        self._valence = 0.0
        self._arousal = 0.2
        self._last_updated = time.monotonic()

    def update(
        self,
        sensor: dict[str, Any],
        free_energy: float,
        recall_similarity: float,
        timestamp: float | None = None,
    ) -> AffectSnapshot:
        now = time.monotonic() if timestamp is None else timestamp
        elapsed = max(0.0, now - self._last_updated)
        self._last_updated = now
        decay = math.exp(-math.log(2) * elapsed / AFFECT_HALF_LIFE_SECONDS)
        cpu_load = min(1.0, max(0.0, float(sensor.get("cpu_percent", 0)) / 100))
        thermal = sensor.get("cpu_thermal_stress_proxy")
        thermal_load = 0.0 if thermal is None else min(1.0, max(0.0, float(thermal)))
        battery = sensor.get("battery_percent")
        battery_load = 0.0 if battery is None else max(0.0, (25.0 - float(battery)) / 25.0)
        metabolic_load = min(1.0, max(cpu_load, thermal_load, battery_load))
        local_hour = time.localtime().tm_hour + time.localtime().tm_min / 60
        circadian_alertness = 0.5 + 0.5 * math.cos(
            2 * math.pi * (local_hour - 14) / 24
        )
        free_energy_load = min(1.0, max(0.0, (free_energy - 1.0) / 4.0))
        aversive_load = min(1.0, max(0.0, (recall_similarity - 0.45) / 0.55))
        target_valence = min(
            1.0,
            max(-1.0, 0.55 - 1.05 * free_energy_load - 0.65 * aversive_load
                - 0.35 * metabolic_load + 0.12 * (circadian_alertness - 0.5)),
        )
        target_arousal = min(
            1.0,
            max(0.0, 0.12 + 0.68 * free_energy_load
                + 0.25 * aversive_load + 0.18 * metabolic_load),
        )
        self._valence = decay * self._valence + (1 - decay) * target_valence
        self._arousal = decay * self._arousal + (1 - decay) * target_arousal
        return AffectSnapshot(
            valence=self._valence,
            arousal=self._arousal,
            circadian_alertness=circadian_alertness,
            metabolic_load=metabolic_load,
        )

    def reset(self) -> None:
        self._valence = 0.0
        self._arousal = 0.2
        self._last_updated = time.monotonic()
