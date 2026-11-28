from __future__ import annotations

import threading
from collections import deque
from typing import Generic, TypeVar


T = TypeVar("T")


class DropOldestBuffer(Generic[T]):
    def __init__(self, maxsize: int = 1) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be at least one")
        self._values: deque[T] = deque(maxlen=maxsize)
        self._lock = threading.Lock()

    def put(self, value: T) -> None:
        with self._lock:
            self._values.append(value)

    def get_latest(self) -> T | None:
        with self._lock:
            return self._values[-1] if self._values else None

    def snapshot(self) -> list[T]:
        with self._lock:
            return list(self._values)

    def clear(self) -> None:
        with self._lock:
            self._values.clear()
