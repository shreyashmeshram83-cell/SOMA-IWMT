from __future__ import annotations

import logging
from collections.abc import Callable
import threading
import time
from typing import Any

import psutil


logger = logging.getLogger(__name__)
InteroceptionCallback = Callable[[dict[str, float | bool | None]], None]


def read_interoception() -> dict[str, float | bool | None]:
    try:
        battery = psutil.sensors_battery()
    except (AttributeError, OSError, psutil.Error):
        battery = None

    try:
        sensors: dict[str, list[Any]] = psutil.sensors_temperatures()
    except (AttributeError, NotImplementedError, OSError, psutil.Error):
        sensors = {}

    cpu_temperature_values: list[float] = []
    all_temperature_values: list[float] = []
    cpu_labels = ("cpu", "core", "package", "k10temp", "zenpower", "intel", "acpitz")
    for label, entries in sensors.items():
        values = [
            float(entry.current)
            for entry in entries
            if entry.current is not None
        ]
        all_temperature_values.extend(values)
        if any(cpu_label in label.lower() for cpu_label in cpu_labels):
            cpu_temperature_values.extend(values)

    preferred_temperatures = cpu_temperature_values
    if not preferred_temperatures and len(sensors) == 1:
        preferred_temperatures = all_temperature_values
    cpu_temperature = max(preferred_temperatures) if preferred_temperatures else None
    cpu_percent = float(psutil.cpu_percent(interval=None))

    return {
        "cpu_percent": cpu_percent,
        "cpu_temperature_c": float(cpu_temperature) if cpu_temperature is not None else None,
        "cpu_thermal_stress_proxy": (
            None
            if cpu_temperature is not None
            else min(max(cpu_percent / 100, 0.0), 1.0)
        ),
        "battery_percent": float(battery.percent) if battery is not None else None,
        "battery_charging": bool(battery.power_plugged) if battery is not None else None,
        "ram_percent": float(psutil.virtual_memory().percent),
    }


class InteroceptionWorker:
    def __init__(
        self,
        on_sample: InteroceptionCallback,
        interval_seconds: float = 1.0,
    ) -> None:
        self.on_sample = on_sample
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: str | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._sample_loop,
            name="soma-interoception",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _sample_loop(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self.on_sample(read_interoception())
            except (psutil.Error, OSError) as error:
                logger.exception("Interoception sampling failed")
                self.last_error = str(error)
            remaining = self.interval_seconds - (time.monotonic() - started)
            self._stop.wait(max(0, remaining))
