from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import inspect
import io
import logging
import os
from pathlib import Path
import threading
import uuid
import wave
from typing import Any

import numpy as np


logger = logging.getLogger(__name__)

_VOICE_LOCK = threading.Lock()
_VOICE_INSTANCE: Any = None
_VOICE_MODEL_PATH: Path | None = None
_VOICE_LOAD_ATTEMPTED = False
_TTS_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="soma-piper-tts")

EMOTION_SPEECH_PREFIX = {
    "startled": "Woahh!",
    "curious": "Huh,",
    "warm": "Ohh,",
    "fatigued": "Hmm...",
    "playful": "Oh!",
    "calm": "",
}


@dataclass(frozen=True)
class VoiceSynthesisResult:
    utterance_id: str
    text: str
    spoken_text: str
    emotion: str
    interjection: str
    length_scale: float
    sample_rate: int
    duration_ms: int
    wav_bytes: bytes
    engine: str


def arousal_to_length_scale(arousal: float) -> float:
    clamped = max(0.0, min(1.0, float(arousal)))
    # Higher arousal -> faster speech (smaller length_scale)
    return round(max(0.75, min(1.35, 1.18 - 0.38 * clamped)), 3)


def find_piper_model_path() -> Path | None:
    env_path = os.environ.get("SOMA_PIPER_MODEL", "").strip()
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate

    models_dir = Path(__file__).resolve().parents[2] / "models"
    search_dirs = (
        models_dir,
        models_dir / "piper",
        Path.cwd() / "models",
        Path.cwd() / "models" / "piper",
    )
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for candidate in sorted(directory.glob("*.onnx")):
            if candidate.with_suffix(".onnx.json").is_file():
                return candidate
    return None


def get_piper_voice(force_reload: bool = False) -> Any | None:
    global _VOICE_INSTANCE, _VOICE_MODEL_PATH, _VOICE_LOAD_ATTEMPTED
    with _VOICE_LOCK:
        if _VOICE_INSTANCE is not None and not force_reload:
            return _VOICE_INSTANCE
        if _VOICE_LOAD_ATTEMPTED and not force_reload:
            return None
        _VOICE_LOAD_ATTEMPTED = True
        model_path = find_piper_model_path()
        if model_path is None:
            logger.info("No Piper .onnx voice model found in backend/models; using procedural prosody fallback")
            return None
        try:
            try:
                from piper_tts.voice import PiperVoice
            except ImportError:
                from piper.voice import PiperVoice

            config_path = model_path.with_suffix(".onnx.json")
            if config_path.is_file():
                _VOICE_INSTANCE = PiperVoice.load(str(model_path), config_path=str(config_path))
            else:
                _VOICE_INSTANCE = PiperVoice.load(str(model_path))
            _VOICE_MODEL_PATH = model_path
            logger.info("Loaded PiperVoice singleton from %s", model_path)
            return _VOICE_INSTANCE
        except Exception as error:
            logger.warning("Failed to load PiperVoice (%s); using procedural fallback", error)
            _VOICE_INSTANCE = None
            return None


def format_expressive_text(text: str, emotion: str, interjection: str) -> str:
    clean = " ".join(text.split()).strip()
    if not clean:
        return ""
    lowered = clean.casefold()
    cue = interjection.strip() or EMOTION_SPEECH_PREFIX.get(emotion, "")
    if not cue:
        return clean
    cue_word = cue.strip(" !.,?").casefold()
    if lowered.startswith(cue_word):
        return clean
    return f"{cue} {clean}"


def _synthesize_with_piper(voice: Any, spoken_text: str, length_scale: float) -> tuple[bytes, int]:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        if hasattr(voice, "synthesize_wav"):
            try:
                from piper_tts.config import SynthesisConfig
            except ImportError:
                from piper.config import SynthesisConfig

            syn_config = SynthesisConfig(length_scale=length_scale)
            voice.synthesize_wav(spoken_text, wav_file, syn_config=syn_config)
        else:
            sig = inspect.signature(voice.synthesize)
            if "syn_config" in sig.parameters:
                try:
                    from piper_tts.config import SynthesisConfig
                except ImportError:
                    from piper.config import SynthesisConfig

                syn_config = SynthesisConfig(length_scale=length_scale)
                voice.synthesize(spoken_text, wav_file, syn_config=syn_config)
            elif "length_scale" in sig.parameters:
                voice.synthesize(spoken_text, wav_file, length_scale=length_scale)
            else:
                voice.synthesize(spoken_text, wav_file)
    wav_bytes = buffer.getvalue()
    with wave.open(io.BytesIO(wav_bytes), "rb") as reader:
        sample_rate = reader.getframerate()
    return wav_bytes, sample_rate


def _synthesize_procedural_prosody_wav(
    spoken_text: str,
    emotion: str,
    interjection: str,
    length_scale: float,
) -> tuple[bytes, int]:
    """Generate an expressive offline formant WAV envelope synced to emotion & length_scale."""
    sample_rate = 16_000
    word_count = max(1, min(18, len(spoken_text.split())))
    base_seconds = min(3.2, max(0.32, word_count * 0.12 * length_scale))
    n_samples = int(sample_rate * base_seconds)
    t = np.linspace(0.0, base_seconds, n_samples, endpoint=False, dtype=np.float32)

    if emotion == "startled" or interjection == "woahh":
        f0 = 310.0 + 180.0 * np.exp(-t * 4.5) * np.sin(2.0 * np.pi * 3.5 * t)
        formant1, formant2 = 680.0, 1450.0
    elif emotion == "curious" or interjection == "huh":
        f0 = 240.0 + 135.0 * (t / max(base_seconds, 1e-4))
        formant1, formant2 = 540.0, 1620.0
    elif emotion == "warm" or interjection in {"ohh", "oh"}:
        f0 = 225.0 + 45.0 * np.sin(2.0 * np.pi * 2.2 * t)
        formant1, formant2 = 500.0, 1180.0
    elif emotion == "fatigued" or interjection == "hmm":
        f0 = 195.0 - 45.0 * (t / max(base_seconds, 1e-4))
        formant1, formant2 = 420.0, 980.0
    else:
        f0 = 230.0 + 28.0 * np.sin(2.0 * np.pi * 3.0 * t)
        formant1, formant2 = 520.0, 1320.0

    syllable_hz = max(3.0, min(7.0, 4.6 / max(length_scale, 0.5)))
    syllable_env = 0.35 + 0.65 * np.maximum(0.0, np.sin(2.0 * np.pi * syllable_hz * t))
    fade = np.minimum(1.0, t / 0.03) * np.minimum(1.0, (base_seconds - t) / 0.05)

    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    carrier = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2.0 * np.pi * formant1 * t)
        + 0.15 * np.sin(2.0 * np.pi * formant2 * t)
    )
    pcm = np.clip(carrier * syllable_env * fade * 0.24, -1.0, 1.0)
    pcm_i16 = (pcm * 32767.0).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_i16.tobytes())
    return buffer.getvalue(), sample_rate


def wav_duration_ms(wav_bytes: bytes) -> int:
    with wave.open(io.BytesIO(wav_bytes), "rb") as reader:
        frames = reader.getnframes()
        rate = max(1, reader.getframerate())
    return max(50, int(round((frames / rate) * 1000)))


def synthesize_voice_wav(
    text: str,
    arousal: float = 0.25,
    emotion: str = "calm",
    interjection: str = "",
) -> VoiceSynthesisResult:
    length_scale = arousal_to_length_scale(arousal)
    spoken_text = format_expressive_text(text, emotion, interjection)
    voice = get_piper_voice()
    engine = "piper"
    if voice is not None:
        try:
            wav_bytes, sample_rate = _synthesize_with_piper(voice, spoken_text, length_scale)
        except Exception as error:
            logger.warning("Piper synthesis failed (%s); falling back to procedural prosody", error)
            wav_bytes, sample_rate = _synthesize_procedural_prosody_wav(
                spoken_text,
                emotion,
                interjection,
                length_scale,
            )
            engine = "procedural_prosody"
    else:
        wav_bytes, sample_rate = _synthesize_procedural_prosody_wav(
            spoken_text,
            emotion,
            interjection,
            length_scale,
        )
        engine = "procedural_prosody"

    return VoiceSynthesisResult(
        utterance_id=str(uuid.uuid4()),
        text=text,
        spoken_text=spoken_text,
        emotion=emotion,
        interjection=interjection,
        length_scale=length_scale,
        sample_rate=sample_rate,
        duration_ms=wav_duration_ms(wav_bytes),
        wav_bytes=wav_bytes,
        engine=engine,
    )


async def synthesize_voice_async(
    text: str,
    arousal: float = 0.25,
    emotion: str = "calm",
    interjection: str = "",
) -> VoiceSynthesisResult:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _TTS_EXECUTOR,
        synthesize_voice_wav,
        text,
        arousal,
        emotion,
        interjection,
    )


def build_voice_audio_chunks(
    result: VoiceSynthesisResult,
    chunk_bytes: int = 24_576,
) -> list[dict[str, Any]]:
    raw = result.wav_bytes
    step = max(3, chunk_bytes - (chunk_bytes % 3))
    slices = [raw[i : i + step] for i in range(0, len(raw), step)] or [b""]
    total = len(slices)
    return [
        {
            "type": "VOICE_AUDIO",
            "utterance_id": result.utterance_id,
            "chunk_index": idx,
            "total_chunks": total,
            "audio_base64": base64.b64encode(part).decode("ascii"),
            "mime_type": "audio/wav",
            "sample_rate": result.sample_rate,
            "duration_ms": result.duration_ms,
            "text": result.text,
            "spoken_text": result.spoken_text,
            "emotion": result.emotion,
            "interjection": result.interjection,
            "length_scale": result.length_scale,
            "engine": result.engine,
        }
        for idx, part in enumerate(slices)
    ]
