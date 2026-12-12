from __future__ import annotations

import time


class SelfOutputFilter:
    def __init__(self) -> None:
        self._audio_until = 0.0
        self._motion_until = 0.0

    def mark_output(
        self,
        channel: str,
        duration_ms: int,
        now: float | None = None,
    ) -> None:
        started = time.monotonic() if now is None else now
        max_duration = 15_000 if channel == "audio" else 1_000
        until = started + min(max_duration, max(50, duration_ms)) / 1000
        if channel == "audio":
            self._audio_until = max(self._audio_until, until)
        elif channel == "avatar_motion":
            self._motion_until = max(self._motion_until, until)

    def audio_is_self_generated(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        return current < self._audio_until

    def motion_is_self_generated(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        return current < self._motion_until
