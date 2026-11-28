from collections.abc import Iterator
from types import SimpleNamespace
import sys

import pytest
import numpy as np
from fastapi.testclient import TestClient

from app import database
from app.main import app, audio_worker, interoception_worker, webcam_worker
from app.sensors.audio_fft import AudioFFTWorker, compute_audio_features
from app.sensors.ring_buffer import DropOldestBuffer
from app.sensors.state import SensorState
from app.sensors.webcam import WebcamWorker


@pytest.fixture
def client(tmp_path, monkeypatch) -> Iterator[TestClient]:
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "soma.db")
    monkeypatch.setattr(webcam_worker, "start", lambda: None)
    monkeypatch.setattr(webcam_worker, "stop", lambda: None)
    monkeypatch.setattr(audio_worker, "start", lambda: None)
    monkeypatch.setattr(audio_worker, "stop", lambda: None)
    monkeypatch.setattr(interoception_worker, "start", lambda: None)
    monkeypatch.setattr(interoception_worker, "stop", lambda: None)
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_metrics_schema_and_offline_sensors(client: TestClient) -> None:
    response = client.get("/api/telemetry/metrics")
    assert response.status_code == 200
    payload = response.json()
    assert "cpu_percent" in payload
    assert "ram_percent" in payload
    assert payload["microphone"]["status"] == "offline"
    assert payload["cameras"][0]["status"] == "offline"
    assert len(payload["audio_spectrum"]) == 32


def test_priors_round_trip(client: TestClient) -> None:
    profile = client.post("/auth/login", json={"name": "Research"})
    assert profile.status_code == 200
    profile_id = profile.json()["profile_id"]

    response = client.post(
        f"/api/priors?profile_id={profile_id}",
        json={"curiosity": 0.64, "stress_threshold": 0.72},
    )
    assert response.status_code == 200
    assert response.json() == {"curiosity": 0.64, "stress_threshold": 0.72}

    response = client.get(f"/api/priors?profile_id={profile_id}")
    assert response.status_code == 200
    assert response.json() == {"curiosity": 0.64, "stress_threshold": 0.72}


def test_login_reuses_profile_case_insensitively(client: TestClient) -> None:
    first = client.post("/auth/login", json={"name": "Default"}).json()
    second = client.post("/auth/login", json={"name": "default"}).json()
    assert first["profile_id"] == second["profile_id"]


def test_unknown_profile_priors_return_not_found(client: TestClient) -> None:
    response = client.get("/api/priors?profile_id=999")
    assert response.status_code == 404


def test_camera_route_degrades_when_unavailable(client: TestClient) -> None:
    response = client.get("/api/camera/stream")
    assert response.status_code == 503


def test_trackpad_websocket_updates_sensor_state(client: TestClient) -> None:
    with client.websocket_connect("/ws/telemetry") as socket:
        socket.receive_json()
        socket.send_json({"type": "trackpad", "x": 0.2, "y": 0.8, "pressure": 0.4})
        payload = socket.receive_json()
        assert payload["trackpad_x"] == pytest.approx(0.2)
        assert payload["trackpad_y"] == pytest.approx(0.8)
        assert payload["trackpad_pressure"] == pytest.approx(0.4)


def test_trackpad_websocket_reports_invalid_event(client: TestClient) -> None:
    with client.websocket_connect("/ws/telemetry") as socket:
        socket.receive_json()
        socket.send_json({"type": "trackpad", "x": 5, "y": -1})
        response = socket.receive_json()
        assert response["type"] == "error"
        assert response["detail"] == "Invalid trackpad event"


def test_drop_oldest_ring_buffer_keeps_latest() -> None:
    buffer: DropOldestBuffer[int] = DropOldestBuffer(maxsize=1)
    buffer.put(1)
    buffer.put(2)
    assert buffer.get_latest() == 2
    assert buffer.snapshot() == [2]


def test_ring_buffer_rejects_non_positive_size() -> None:
    with pytest.raises(ValueError, match="maxsize"):
        DropOldestBuffer(maxsize=0)


def test_audio_fft_features_are_finite_and_normalized() -> None:
    samples = np.sin(2 * np.pi * 1000 * np.arange(320) / 16_000).astype(np.float32)
    rms, spectrum = compute_audio_features(samples)
    assert 0 < rms < 1
    assert len(spectrum) == 32
    assert all(0 <= value <= 1 for value in spectrum)
    assert max(spectrum) == pytest.approx(1)


def test_empty_audio_window_is_safe() -> None:
    rms, spectrum = compute_audio_features(np.array([], dtype=np.float32))
    assert rms == 0
    assert spectrum == [0] * 32


def test_audio_worker_reads_50hz_samples_and_reports_rate(monkeypatch) -> None:
    sample = np.ones((320, 1), dtype=np.float32) * 0.1
    statuses: list[tuple[bool, str]] = []
    audio_samples: list[tuple[float, list[float], float]] = []
    worker: AudioFFTWorker

    class FakeStream:
        def start(self) -> None:
            return None

        def read(self, _block_size: int) -> tuple[np.ndarray, bool]:
            return sample, False

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(InputStream=lambda **_kwargs: FakeStream()),
    )

    def on_audio(rms: float, spectrum: list[float], rate: float) -> None:
        audio_samples.append((rms, spectrum, rate))
        worker._stop.set()

    worker = AudioFFTWorker(on_audio, lambda active, detail: statuses.append((active, detail)))
    worker._capture_loop()

    assert audio_samples
    assert audio_samples[0][0] == pytest.approx(0.1)
    assert audio_samples[0][2] == pytest.approx(50)
    assert statuses[0] == (True, "Microphone active")


def test_mediapipe_legacy_solutions_api_is_available() -> None:
    import mediapipe as mp

    assert mp.solutions.face_mesh.FaceMesh
    assert mp.solutions.hands.Hands


def test_webcam_worker_reports_missing_device(monkeypatch) -> None:
    class ClosedCamera:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            return None

    statuses: list[tuple[bool, str, float]] = []
    worker = WebcamWorker(
        DropOldestBuffer(maxsize=1),
        lambda available, detail, rate: (
            statuses.append((available, detail, rate)),
            worker._stop.set(),
        ),
        lambda _update: None,
    )
    monkeypatch.setattr("app.sensors.webcam.cv2.VideoCapture", lambda *_args: ClosedCamera())
    worker._capture_loop()
    assert statuses
    assert statuses[0][0] is False
    assert "unavailable" in statuses[0][1].lower()
