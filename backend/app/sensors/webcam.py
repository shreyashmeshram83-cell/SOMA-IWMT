from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import cv2
import numpy as np

from app.sensors.ring_buffer import DropOldestBuffer


VisionUpdate = dict[str, float | int | bool | str | None]
VISION_FRAME_SIZE = (320, 240)
CAMERA_STREAM_INTERVAL_SECONDS = 1 / 30


class WebcamWorker:
    def __init__(
        self,
        frame_buffer: DropOldestBuffer[np.ndarray],
        on_status: Callable[[bool, str, float], None],
        on_vision: Callable[[VisionUpdate], None],
    ) -> None:
        self.frame_buffer = frame_buffer
        self.on_status = on_status
        self.on_vision = on_vision
        self._stop = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._vision_thread: threading.Thread | None = None
        self.available = False
        self.detail = "Laptop webcam unavailable"
        self.rate = 0.0
        self.last_error: str | None = None

    def start(self) -> None:
        self._stop.clear()
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name="soma-webcam-capture",
            daemon=True,
        )
        self._vision_thread = threading.Thread(
            target=self._vision_loop,
            name="soma-vision-processing",
            daemon=True,
        )
        self._capture_thread.start()
        self._vision_thread.start()

    def stop(self) -> None:
        self._stop.set()
        for thread in (self._capture_thread, self._vision_thread):
            if thread is not None:
                thread.join(timeout=2)

    def _set_status(self, available: bool, detail: str) -> None:
        self.available = available
        self.detail = detail
        self.on_status(available, detail, self.rate)

    def _capture_loop(self) -> None:
        while not self._stop.is_set():
            try:
                camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            except cv2.error as error:
                self.last_error = str(error)
                self._set_status(False, f"Could not open laptop webcam: {error}; retrying")
                self._stop.wait(3)
                continue
            if not camera.isOpened():
                camera.release()
                try:
                    camera = cv2.VideoCapture(0)
                except cv2.error as error:
                    self.last_error = str(error)
                    self._set_status(False, f"Could not open laptop webcam: {error}; retrying")
                    self._stop.wait(3)
                    continue
            if not camera.isOpened():
                camera.release()
                self._set_status(False, "Laptop webcam unavailable or permission denied; retrying")
                self._stop.wait(3)
                continue

            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 30)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._set_status(True, "Laptop webcam active")
            frame_count = 0
            measurement_started = time.monotonic()
            interrupted = False

            try:
                while not self._stop.is_set():
                    ok, frame = camera.read()
                    if not ok:
                        self._set_status(False, "Webcam frame capture interrupted; retrying")
                        interrupted = True
                        break

                    if frame.shape[1] != 640 or frame.shape[0] != 480:
                        frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
                    self.frame_buffer.put(frame)
                    frame_count += 1

                    elapsed = time.monotonic() - measurement_started
                    if elapsed >= 1:
                        self.rate = frame_count / elapsed
                        measurement_started = time.monotonic()
                        frame_count = 0
                        self.on_status(True, self.detail, self.rate)
            except Exception as error:
                self.last_error = str(error)
                self._set_status(False, f"Webcam worker error: {error}; retrying")
                interrupted = True
            finally:
                camera.release()

            if self._stop.is_set():
                self._set_status(False, "Laptop webcam stopped")
                return
            if interrupted:
                self._stop.wait(3)

    def _vision_loop(self) -> None:
        try:
            import mediapipe as mp

            face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=2,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        except Exception as error:
            self.on_vision({
                "face_count": 0,
                "hand_count": 0,
                "face_center_x": None,
                "face_center_y": None,
                "motion_magnitude": 0.0,
                "processing_rate": 0.0,
                "mediapipe_available": False,
                "detail": f"MediaPipe unavailable: {error}",
            })
            return

        previous_gray: np.ndarray | None = None
        last_frame: np.ndarray | None = None
        faces: list[Any] = []
        hands_found: list[Any] = []
        center_x: float | None = None
        center_y: float | None = None
        inference_frame = 0
        processed = 0
        interval_started = time.monotonic()
        try:
            while not self._stop.is_set():
                frame = self.frame_buffer.get_latest()
                if frame is None or frame is last_frame:
                    self._stop.wait(0.01)
                    continue
                last_frame = frame

                small = cv2.resize(frame, VISION_FRAME_SIZE, interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                if inference_frame % 2 == 0:
                    faces_result = face_mesh.process(rgb)
                    faces = faces_result.multi_face_landmarks or []
                    center_x = None
                    center_y = None
                    if faces:
                        points = faces[0].landmark
                        center_x = sum(point.x for point in points) / len(points)
                        center_y = sum(point.y for point in points) / len(points)
                else:
                    hands_result = hands.process(rgb)
                    hands_found = hands_result.multi_hand_landmarks or []
                inference_frame += 1

                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                motion = 0.0
                if previous_gray is not None:
                    flow = cv2.calcOpticalFlowFarneback(
                        previous_gray,
                        gray,
                        None,
                        0.5,
                        2,
                        15,
                        2,
                        5,
                        1.1,
                        0,
                    )
                    motion = float(np.mean(np.linalg.norm(flow, axis=2)))
                previous_gray = gray
                processed += 1
                elapsed = time.monotonic() - interval_started
                rate = processed / elapsed if elapsed > 0 else 0.0
                if elapsed >= 1:
                    processed = 0
                    interval_started = time.monotonic()

                self.on_vision({
                    "face_count": len(faces),
                    "hand_count": len(hands_found),
                    "face_center_x": center_x,
                    "face_center_y": center_y,
                    "motion_magnitude": motion,
                    "processing_rate": rate,
                    "mediapipe_available": True,
                    "detail": "Face and hand landmarks active",
                })
        except Exception as error:
            self.last_error = str(error)
            self.on_vision({
                "face_count": 0,
                "hand_count": 0,
                "face_center_x": None,
                "face_center_y": None,
                "motion_magnitude": 0.0,
                "processing_rate": 0.0,
                "mediapipe_available": False,
                "detail": f"Vision processing error: {error}",
            })
        finally:
            face_mesh.close()
            hands.close()

    def mjpeg_frames(self) -> Iterator[bytes]:
        last_frame: np.ndarray | None = None
        last_sent = 0.0
        while not self._stop.is_set():
            if not self.available:
                break
            frame = self.frame_buffer.get_latest()
            now = time.monotonic()
            if (
                frame is None
                or frame is last_frame
                or now - last_sent < CAMERA_STREAM_INTERVAL_SECONDS
            ):
                time.sleep(0.002)
                continue

            last_frame = frame
            ok, encoded = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 75],
            )
            if ok:
                last_sent = time.monotonic()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + encoded.tobytes()
                    + b"\r\n"
                )
