from collections.abc import Iterator
from types import SimpleNamespace
import sys

import pytest
import numpy as np
from fastapi.testclient import TestClient

from app import database
from app.main import (
    app,
    audio_worker,
    interoception_worker,
    webcam_worker,
)
from app.sensors.audio_fft import AudioFFTWorker, compute_audio_features
from app.sensors import interoception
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


def test_cognition_websocket_streams_separate_free_energy_measures(client: TestClient) -> None:
    with client.websocket_connect("/stream/cognition") as socket:
        socket.send_json({"type": "profile", "profile_id": 1})
        payload = socket.receive_json()

    assert payload["type"] == "cognition"
    assert set(payload["policy_scores"]) == {
        "hold_idle",
        "orient_gaze_to_motion",
        "emit_curious_chirp",
        "enter_soothe_posture",
        "throttle_low_power",
    }
    assert all(
        np.isfinite(payload[field])
        for field in ("surprisal", "variational_free_energy", "expected_free_energy")
    )
    assert "global_workspace_ignition" in payload
    assert "memory_recall_similarity" in payload


def test_memory_history_and_deterministic_explanation_endpoints(client: TestClient) -> None:
    history = client.get("/api/memory/history?profile_id=1&limit=20")
    assert history.status_code == 200
    assert history.json()["profile_id"] == 1
    assert history.json()["aversive_episode_count"] >= 0

    with client.websocket_connect("/stream/cognition") as socket:
        socket.receive_json()
    explanation = client.get("/api/memory/explain?question=What+is+the+current+focus%3F")
    assert explanation.status_code == 200
    assert "answer" in explanation.json()
    assert explanation.json()["evidence"]


def test_wikipedia_search_route_stores_local_hypervector_memory(
    client: TestClient,
    monkeypatch,
) -> None:
    def fake_search(query: str) -> dict[str, str]:
        assert query == "waveguide"
        return {
            "title": "Waveguide",
            "summary": "A structure that guides waves.",
            "url": "https://en.wikipedia.org/?curid=42",
        }

    monkeypatch.setattr("app.main.search_wikipedia", fake_search)

    result = client.get(
        "/api/knowledge/search?query=waveguide&profile_id=1"
    )
    memories = client.get("/api/memory/knowledge?profile_id=1")

    assert result.status_code == 200
    assert result.json()["title"] == "Waveguide"
    assert memories.status_code == 200
    assert memories.json()["memories"][0]["query"] == "waveguide"
    assert memories.json()["memories"][0]["summary"] == "A structure that guides waves."


def test_thought_log_and_learning_correction_endpoints(client: TestClient) -> None:
    thoughts = client.get("/api/thoughts?profile_id=1&limit=20")
    assert thoughts.status_code == 200
    assert set(thoughts.json()) == {"profile_id", "thoughts"}
    assert len(thoughts.json()["thoughts"]) <= 20

    correction = client.post(
        "/api/learning/correction",
        json={
            "profile_id": 1,
            "question": "What object is in the image?",
            "answer": "I see a person.",
            "correction": "It is a laptop.",
            "source_label": "person",
            "corrected_label": "laptop",
        },
    )
    assert correction.status_code == 200
    assert correction.json()["accepted"] is True
    assert correction.json()["learned_object_label"] == "laptop"


def test_metrics_schema_and_offline_sensors(client: TestClient) -> None:
    response = client.get("/api/telemetry/metrics")
    assert response.status_code == 200
    payload = response.json()
    assert "cpu_percent" in payload
    assert "cpu_thermal_stress_proxy" in payload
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
        for _ in range(10):
            payload = socket.receive_json()
            if payload["trackpad_x"] == pytest.approx(0.2):
                break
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


def test_webcam_alternates_face_and_hand_inference_on_small_frames(monkeypatch) -> None:
    face_calls: list[tuple[int, ...]] = []
    hand_calls: list[tuple[int, ...]] = []

    class FakeFaceMesh:
        def process(self, image: np.ndarray) -> SimpleNamespace:
            face_calls.append(image.shape)
            landmarks = [SimpleNamespace(x=0.4, y=0.6)]
            return SimpleNamespace(
                multi_face_landmarks=[SimpleNamespace(landmark=landmarks)]
            )

        def close(self) -> None:
            return None

    class FakeHands:
        def process(self, image: np.ndarray) -> SimpleNamespace:
            hand_calls.append(image.shape)
            return SimpleNamespace(multi_hand_landmarks=[object()])

        def close(self) -> None:
            return None

    face_mesh = FakeFaceMesh()
    hands = FakeHands()
    monkeypatch.setitem(
        sys.modules,
        "mediapipe",
        SimpleNamespace(
            solutions=SimpleNamespace(
                face_mesh=SimpleNamespace(FaceMesh=lambda **_kwargs: face_mesh),
                hands=SimpleNamespace(Hands=lambda **_kwargs: hands),
            )
        ),
    )

    frames = [
        np.zeros((480, 640, 3), dtype=np.uint8),
        np.ones((480, 640, 3), dtype=np.uint8),
    ]

    frame_buffer: DropOldestBuffer[np.ndarray] = DropOldestBuffer(maxsize=1)
    frame_index = 0

    def get_next_frame() -> np.ndarray:
        nonlocal frame_index
        frame = frames[frame_index]
        frame_index += 1
        return frame

    monkeypatch.setattr(frame_buffer, "get_latest", get_next_frame)

    updates: list[dict[str, float | int | bool | str | None]] = []
    worker: WebcamWorker

    def on_vision(update: dict[str, float | int | bool | str | None]) -> None:
        updates.append(update)
        if len(updates) == 2:
            worker._stop.set()

    worker = WebcamWorker(frame_buffer, lambda *_args: None, on_vision)
    worker._vision_loop()

    assert face_calls == [(240, 320, 3)]
    assert hand_calls == [(240, 320, 3)]
    assert updates[1]["face_count"] == 1
    assert updates[1]["hand_count"] == 1


def test_interoception_uses_cpu_load_proxy_when_temperature_is_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(interoception.psutil, "sensors_battery", lambda: None)
    monkeypatch.setattr(
        interoception.psutil,
        "sensors_temperatures",
        lambda: {},
        raising=False,
    )
    monkeypatch.setattr(interoception.psutil, "cpu_percent", lambda interval=None: 73.5)
    monkeypatch.setattr(
        interoception.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=45.0),
    )

    sample = interoception.read_interoception()

    assert sample["cpu_temperature_c"] is None
    assert sample["cpu_thermal_stress_proxy"] == pytest.approx(0.735)


def test_interoception_prefers_measured_temperature_over_cpu_proxy(monkeypatch) -> None:
    monkeypatch.setattr(interoception.psutil, "sensors_battery", lambda: None)
    monkeypatch.setattr(
        interoception.psutil,
        "sensors_temperatures",
        lambda: {"coretemp": [SimpleNamespace(current=61.5)]},
        raising=False,
    )
    monkeypatch.setattr(interoception.psutil, "cpu_percent", lambda interval=None: 73.5)
    monkeypatch.setattr(
        interoception.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=45.0),
    )

    sample = interoception.read_interoception()

    assert sample["cpu_temperature_c"] == pytest.approx(61.5)
    assert sample["cpu_thermal_stress_proxy"] is None
