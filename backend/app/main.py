from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager, closing
from typing import AsyncIterator

import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from app.cognition import ActiveInferenceModel
from app.api.auth import router as auth_router
from app.api.priors import router as priors_router
from app.database import connect, initialize
from app.memory import (
    IGNITION_COOLDOWN_SECONDS,
    IGNITION_FREE_ENERGY_THRESHOLD,
    EpisodicMemoryWorker,
    MemoryTick,
    count_aversive_episodes,
    read_history,
)
from app.api.schemas import (
    CameraState,
    CognitionPayload,
    MemoryHistoryResponse,
    ProfileSelection,
    StateExplanationResponse,
    TelemetryPayload,
    TrackpadEvent,
    VisionState,
)
from app.sensors.audio_fft import AudioFFTWorker
from app.sensors.interoception import InteroceptionWorker
from app.sensors.ring_buffer import DropOldestBuffer
from app.sensors.state import SensorState
from app.sensors.webcam import VisionUpdate, WebcamWorker


logger = logging.getLogger(__name__)
sensor_state = SensorState()
frame_buffer: DropOldestBuffer[np.ndarray] = DropOldestBuffer(maxsize=1)


def on_audio(rms: float, spectrum: list[float], rate_hz: float) -> None:
    sensor_state.update(
        audio_rms=rms,
        audio_spectrum=spectrum,
        audio_rate_hz=rate_hz,
    )


def on_audio_status(available: bool, detail: str) -> None:
    sensor_state.update(audio_available=available, audio_detail=detail)


def on_camera_status(available: bool, detail: str, rate: float) -> None:
    sensor_state.update(
        camera_available=available,
        camera_detail=detail,
        camera_rate=rate,
    )


def on_vision(update: VisionUpdate) -> None:
    sensor_state.update(vision=update)


def on_interoception(update: dict[str, float | bool | None]) -> None:
    sensor_state.update(**update, interoception_updated_at=time.monotonic())


webcam_worker = WebcamWorker(frame_buffer, on_camera_status, on_vision)
audio_worker = AudioFFTWorker(on_audio, on_audio_status)
interoception_worker = InteroceptionWorker(on_interoception)
memory_worker = EpisodicMemoryWorker()


class CognitionRuntime:
    def __init__(self) -> None:
        self._model: ActiveInferenceModel | None = None
        self._latest: CognitionPayload | None = None
        self._task: asyncio.Task[None] | None = None
        self._error: str | None = None
        self._profile_id = 1
        self._previous_f_high = False
        self._last_ignition_at = 0.0

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        if self._model is None:
            with closing(connect()) as connection:
                priors = connection.execute(
                    "SELECT curiosity, stress_threshold FROM personality_priors WHERE profile_id = 1"
                ).fetchone()
            if priors is None:
                raise RuntimeError("Default profile priors are unavailable")
            self._model = await asyncio.to_thread(ActiveInferenceModel, *priors)
            memory_worker.configure_profile(1, self._model._A, self._model._B)
            await asyncio.to_thread(self._model.warmup, sensor_state.snapshot())
            self._profile_id = 1
        self._error = None
        self._task = asyncio.create_task(self._run(), name="cognition-loop")

    async def use_profile(self, profile_id: int, refresh: bool = False) -> None:
        if profile_id == self._profile_id and not refresh:
            return
        with closing(connect()) as connection:
            priors = connection.execute(
                "SELECT curiosity, stress_threshold FROM personality_priors WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
        if priors is None:
            raise ValueError(f"No priors found for profile {profile_id}")
        model = await asyncio.to_thread(ActiveInferenceModel, *priors)
        memory_worker.configure_profile(profile_id, model._A, model._B)
        await asyncio.to_thread(model.warmup, sensor_state.snapshot())
        self._model = model
        self._profile_id = profile_id
        self._latest = None
        self._error = None
        self._previous_f_high = False
        self._last_ignition_at = 0.0

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None

    async def _run(self) -> None:
        assert self._model is not None
        loop = asyncio.get_running_loop()
        while True:
            started = loop.time()
            try:
                sensor = sensor_state.snapshot()
                if time.monotonic() - sensor["trackpad_updated_at"] > 0.1:
                    sensor["trackpad_velocity"] = 0.0
                recall = memory_worker.recall_for(self._profile_id)
                adapted_matrices = memory_worker.adapted_matrices(self._profile_id)
                payload = await asyncio.to_thread(
                    self._model.step,
                    sensor,
                    recall.bias_strength,
                    adapted_matrices,
                )
                elapsed = loop.time() - started
                f_is_high = (
                    payload.variational_free_energy > IGNITION_FREE_ENERGY_THRESHOLD
                )
                now = time.monotonic()
                ignition = (
                    f_is_high
                    and not self._previous_f_high
                    and now - self._last_ignition_at >= IGNITION_COOLDOWN_SECONDS
                )
                self._previous_f_high = f_is_high
                if ignition:
                    self._last_ignition_at = now
                memory_worker.submit(
                    MemoryTick(
                        profile_id=self._profile_id,
                        timestamp=payload.timestamp,
                        surprisal=payload.surprisal,
                        variational_free_energy=payload.variational_free_energy,
                        expected_free_energy=payload.expected_free_energy,
                        observations=dict(payload.observations),
                        beliefs={
                            name: tuple(values)
                            for name, values in payload.beliefs.items()
                        },
                        focus_target=payload.attention_schema.focus_target,
                        action=payload.action,
                        ignition=ignition,
                    )
                )
                self._latest = payload.model_copy(update={
                    "tick_hz": max(1, int(min(10, round(1 / max(elapsed, 0.1))))),
                    "global_workspace_ignition": ignition,
                    "memory_recall_similarity": recall.similarity,
                    "aversive_recall_active": recall.bias_strength > 0,
                    "memory_lookup_ms": recall.lookup_ms,
                })
                self._error = None
            except (FloatingPointError, ValueError, RuntimeError) as error:
                logger.exception("Cognition update failed")
                self._error = str(error)
            await asyncio.sleep(max(0, 0.1 - (loop.time() - started)))


cognition_runtime = CognitionRuntime()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    initialize()
    await memory_worker.start()
    webcam_worker.start()
    audio_worker.start()
    interoception_worker.start()
    try:
        await cognition_runtime.start()
        yield
    finally:
        await cognition_runtime.stop()
        await memory_worker.stop()
        webcam_worker.stop()
        audio_worker.stop()
        interoception_worker.stop()


app = FastAPI(title="SOMA-IWMT", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(auth_router)
app.include_router(priors_router)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/memory/history", response_model=MemoryHistoryResponse)
def memory_history(
    profile_id: int = Query(default=1, ge=1),
    limit: int = Query(default=180, ge=1, le=300),
) -> MemoryHistoryResponse:
    recall = memory_worker.recall_for(profile_id)
    return MemoryHistoryResponse(
        profile_id=profile_id,
        points=read_history(profile_id, limit),
        aversive_episode_count=count_aversive_episodes(profile_id),
        dropped_samples=memory_worker.dropped_samples,
        last_lookup_ms=recall.lookup_ms,
        last_recall_similarity=recall.similarity,
        worker_error=memory_worker.last_error,
    )


@app.get("/api/memory/explain", response_model=StateExplanationResponse)
def explain_state(
    question: str = Query(min_length=1, max_length=240),
    profile_id: int = Query(default=1, ge=1),
) -> StateExplanationResponse:
    payload = cognition_runtime._latest
    if payload is None:
        answer = "The cognitive state is not available yet."
    else:
        normalized = question.casefold()
        focus = payload.attention_schema.focus_target.replace("_", " ")
        cause = payload.attention_schema.cause_of_focus.replace("_", " ")
        action = payload.action.replace("_", " ")
        best_policy = min(payload.policy_scores, key=payload.policy_scores.get)
        recall = memory_worker.recall_for(profile_id)
        if any(term in normalized for term in ("memory", "recall", "episode", "scary", "aversive")):
            answer = (
                f"There are {count_aversive_episodes(profile_id)} aversive episode(s) stored for this profile. "
                f"The latest recall similarity is {recall.similarity:.3f}; "
                f"{'a temporary caution bias is active' if recall.bias_strength > 0 else 'no caution bias is active'}."
            )
        elif any(term in normalized for term in ("policy", "action", "why")):
            answer = (
                f"The selected action is {action}. The lowest expected-free-energy policy is "
                f"{best_policy.replace('_', ' ')} ({payload.policy_scores[best_policy]:.3f}); "
                f"focus is on {focus} because of {cause}."
            )
        else:
            answer = (
                f"Current focus is {focus} ({payload.attention_schema.focus_intensity:.2f} salience), "
                f"driven by {cause}. The selected action is {action}; "
                f"F={payload.variational_free_energy:.3f}, G={payload.expected_free_energy:.3f}, "
                f"surprisal={payload.surprisal:.3f}."
            )
    return StateExplanationResponse(question=question, answer=answer)


@app.get("/api/telemetry/metrics", response_model=TelemetryPayload)
def telemetry_metrics() -> TelemetryPayload:
    sensor = sensor_state.snapshot()
    vision = sensor["vision"]
    trackpad_velocity = sensor["trackpad_velocity"]
    if time.monotonic() - sensor["trackpad_updated_at"] > 0.1:
        trackpad_velocity = 0.0

    camera_status = "offline"
    if sensor["camera_available"]:
        camera_status = (
            "ready" if vision["mediapipe_available"] else "limited"
        )
    camera = CameraState(
        name="Laptop Webcam",
        detail=vision["detail"] if sensor["camera_available"] else sensor["camera_detail"],
        status=camera_status,
        rate=f'{sensor["camera_rate"]:.0f} FPS',
    )
    microphone = {
        "name": "Laptop Microphone",
        "detail": sensor["audio_detail"],
        "status": "ready" if sensor["audio_available"] else "offline",
        "rate": f'{sensor["audio_rate_hz"]:.0f} Hz' if sensor["audio_available"] else "Unavailable",
    }

    return TelemetryPayload(
        cpu_percent=sensor["cpu_percent"],
        cpu_temperature_c=sensor["cpu_temperature_c"],
        cpu_thermal_stress_proxy=sensor["cpu_thermal_stress_proxy"],
        battery_percent=sensor["battery_percent"],
        battery_charging=sensor["battery_charging"],
        ram_percent=sensor["ram_percent"],
        audio_rms=sensor["audio_rms"],
        audio_spectrum=sensor["audio_spectrum"],
        audio_rate_hz=sensor["audio_rate_hz"],
        microphone=microphone,
        vision=VisionState(**vision),
        trackpad_x=sensor["trackpad_x"],
        trackpad_y=sensor["trackpad_y"],
        trackpad_velocity=trackpad_velocity,
        trackpad_pressure=sensor["trackpad_pressure"],
        cameras=[camera],
    )


@app.get("/api/camera/stream")
def camera_stream() -> StreamingResponse:
    if not webcam_worker.available:
        raise HTTPException(status_code=503, detail="Laptop webcam is unavailable")
    return StreamingResponse(
        webcam_worker.mjpeg_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.websocket("/ws/telemetry")
async def telemetry_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    current_state = sensor_state.snapshot()
    previous_position = (current_state["trackpad_x"], current_state["trackpad_y"])
    previous_time = time.monotonic()

    try:
        while True:
            try:
                message = await asyncio.wait_for(websocket.receive_text(), timeout=0.02)
            except asyncio.TimeoutError:
                message = None

            if message is not None:
                try:
                    event = TrackpadEvent.model_validate_json(message)
                except ValidationError as error:
                    await websocket.send_json({
                        "type": "error",
                        "detail": "Invalid trackpad event",
                        "fields": [item["loc"] for item in error.errors()],
                    })
                else:
                    now = time.monotonic()
                    distance = (
                        (event.x - previous_position[0]) ** 2
                        + (event.y - previous_position[1]) ** 2
                    ) ** 0.5
                    elapsed = max(now - previous_time, 0.001)
                    velocity = distance / elapsed
                    sensor_state.update(
                        trackpad_x=event.x,
                        trackpad_y=event.y,
                        trackpad_velocity=velocity,
                        trackpad_pressure=event.pressure,
                        trackpad_updated_at=now,
                    )
                    previous_position = (event.x, event.y)
                    previous_time = now

            await websocket.send_json(telemetry_metrics().model_dump())
    except WebSocketDisconnect:
        return


@app.websocket("/stream/cognition")
async def cognition_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    sent_timestamp: str | None = None
    try:
        while True:
            try:
                message = await asyncio.wait_for(websocket.receive_text(), timeout=0.1)
            except asyncio.TimeoutError:
                message = None
            if message is not None:
                try:
                    selection = ProfileSelection.model_validate_json(message)
                    await cognition_runtime.use_profile(
                        selection.profile_id,
                        refresh=selection.refresh,
                    )
                except ValidationError as error:
                    await websocket.send_json({
                        "type": "error",
                        "detail": "Invalid cognition stream message",
                        "fields": [item["loc"] for item in error.errors()],
                    })
                except ValueError as error:
                    await websocket.send_json({
                        "type": "error",
                        "detail": str(error),
                    })
            if cognition_runtime._error is not None:
                await websocket.send_json({
                    "type": "error",
                    "detail": cognition_runtime._error,
                })
                await websocket.close(code=1011)
                return
            payload = cognition_runtime._latest
            if payload is not None and payload.timestamp != sent_timestamp:
                await websocket.send_json(payload.model_dump())
                sent_timestamp = payload.timestamp
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        return
