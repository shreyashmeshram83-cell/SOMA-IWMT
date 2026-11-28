from __future__ import annotations

import threading
import time
from collections.abc import Callable

import numpy as np


AudioUpdate = Callable[[float, list[float], float], None]
StatusUpdate = Callable[[bool, str], None]


def compute_audio_features(samples: np.ndarray) -> tuple[float, list[float]]:
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return 0.0, [0.0] * 32

    rms = float(np.sqrt(np.mean(np.square(mono))))
    windowed = mono * np.hanning(mono.size)
    magnitudes = np.abs(np.fft.rfft(windowed))
    bands = [
        float(np.max(band)) if band.size else 0.0
        for band in np.array_split(magnitudes, 32)
    ]
    peak = max(bands, default=0.0)
    normalized = [value / peak for value in bands] if peak > 0 else [0.0] * 32
    return rms, normalized


class AudioFFTWorker:
    def __init__(
        self,
        on_audio: AudioUpdate,
        on_status: StatusUpdate,
        sample_rate: int = 16_000,
    ) -> None:
        self.on_audio = on_audio
        self.on_status = on_status
        self.sample_rate = sample_rate
        self.block_size = sample_rate // 50
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.available = False
        self.last_error: str | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="soma-audio-fft",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _capture_loop(self) -> None:
        try:
            import sounddevice as sd
        except ImportError as error:
            self.last_error = str(error)
            self.on_status(False, f"SoundDevice unavailable: {error}")
            return

        while not self._stop.is_set():
            stream = None
            try:
                stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    blocksize=self.block_size,
                    dtype="float32",
                )
                stream.start()
                self.available = True
                self.on_status(True, "Microphone active")

                while not self._stop.is_set():
                    samples, _overflowed = stream.read(self.block_size)
                    rms, normalized = compute_audio_features(samples)
                    configured_rate = self.sample_rate / self.block_size
                    self.on_audio(rms, normalized, configured_rate)
            except Exception as error:
                self.last_error = str(error)
                self.available = False
                if not self._stop.is_set():
                    self.on_status(False, f"Microphone unavailable: {error}; retrying")
            finally:
                if stream is not None:
                    try:
                        stream.stop()
                    finally:
                        stream.close()
            if self._stop.is_set():
                self.available = False
                self.on_status(False, "Microphone stopped")
                return
            self._stop.wait(3)
