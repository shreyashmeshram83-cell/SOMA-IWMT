from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from app.api.auth import router as auth_router
from app.api.priors import router as priors_router
from app.database import initialize
from app.api.schemas import CameraState, TelemetryPayload, TrackpadEvent, VisionState
from app.sensors.audio_fft import AudioFFTWorker
from app.sensors.interoception import InteroceptionWorker
from app.sensors.ring_buffer import DropOldestBuffer
from app.sensors.state import SensorState
from app.sensors.webcam import VisionUpdate, WebcamWorker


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


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    initialize()
    webcam_worker.start()
    audio_worker.start()
    interoception_worker.start()
    try:
        yield
    finally:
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
