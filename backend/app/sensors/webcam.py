from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import cv2
import numpy as np
from pathlib import Path

from app.sensors.ring_buffer import DropOldestBuffer
from app.sensors import scene_observer
from app.sensors.scene_observer import (
    DetectedObject,
    _hand_bounds,
    detect_objects,
    extract_world_state,
)
from app.sensors.vision import (
    RollingObjectVoteBuffer,
    create_upgraded_object_detector,
    extract_hand_crop_256,
    match_visual_prototype,
)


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
        self._focus_lock = threading.Lock()
        self._focus_boxes: list[tuple[float, float, float, float, str]] = []
        self._latest_hand_crop: np.ndarray | None = None
        self._active_profile_id = 1
        self._learned_labels: dict[str, str] = {}

    def set_profile_id(self, profile_id: int) -> None:
        with self._focus_lock:
            self._active_profile_id = profile_id

    def set_learned_labels(self, labels: dict[str, str]) -> None:
        with self._focus_lock:
            self._learned_labels = dict(labels)

    def latest_hand_crop(self) -> np.ndarray | None:
        with self._focus_lock:
            return None if self._latest_hand_crop is None else self._latest_hand_crop.copy()

    def focus_boxes(self) -> list[tuple[float, float, float, float, str]]:
        with self._focus_lock:
            return list(self._focus_boxes)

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
                refine_landmarks=True,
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
        object_frame = 0
        detected_objects: list[DetectedObject] = []
        vote_buffer = RollingObjectVoteBuffer(maxlen=6, min_votes=3, decay_seconds=1.5)
        world_state: dict[str, object] = {
            "face_present": False,
            "mouth_state": "closed",
            "mouth_corner_state": "neutral",
            "eyebrow_state": "relaxed",
            "head_direction": "looking away",
            "head_yaw": 0.0,
            "head_pitch": 0.0,
            "hand_gesture": "none",
            "hand_position": "unknown",
            "lighting": "unknown",
            "mean_luminance": 0.0,
            "objects": [],
            "object_detail": "Object detector unavailable",
            "updated_at": time.monotonic(),
            "unclassified_hand_item": False,
        }
        object_detector, object_detector_detail = create_upgraded_object_detector()
        if object_detector is None and scene_observer.OBJECT_DETECTOR_ERROR:
            object_detector_detail = (
                f"Object detector unavailable: {scene_observer.OBJECT_DETECTOR_ERROR}"
            )
        processed = 0
        interval_started = time.monotonic()
        last_frame_at = time.monotonic()
        stale_reset = False
        try:
            while not self._stop.is_set():
                frame = self.frame_buffer.get_latest()
                if frame is None or frame is last_frame:
                    if not stale_reset and time.monotonic() - last_frame_at >= 2.0:
                        faces = []
                        hands_found = []
                        center_x = None
                        center_y = None
                        detected_objects = []
                        self.on_vision({
                            "face_count": 0,
                            "hand_count": 0,
                            "face_center_x": None,
                            "face_center_y": None,
                            "motion_magnitude": 0.0,
                            "processing_rate": 0.0,
                            "mediapipe_available": True,
                            "detail": "Waiting for camera frames",
                            "world_state": {
                                "face_present": False,
                                "mouth_state": "closed",
                                "mouth_corner_state": "neutral",
                                "eyebrow_state": "relaxed",
                                "head_direction": "looking away",
                                "head_yaw": 0.0,
                                "head_pitch": 0.0,
                                "hand_gesture": "none",
                                "hand_position": "unknown",
                                "lighting": "unknown",
                                "mean_luminance": 0.0,
                                "objects": [],
                                "object_detail": "Camera frame paused",
                                "updated_at": time.monotonic(),
                            },
                        })
                        stale_reset = True
                    self._stop.wait(0.01)
                    continue
                last_frame = frame
                last_frame_at = time.monotonic()
                stale_reset = False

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

                hand_position_xy: tuple[float, float] | None = None
                hand_landmarks = None
                if hands_found and hasattr(hands_found[0], "landmark"):
                    hand_landmarks = hands_found[0]
                    wrist = hand_landmarks.landmark[0]
                    hand_position_xy = (float(wrist.x), float(wrist.y))

                hand_crop_256 = extract_hand_crop_256(frame, hand_landmarks)
                with self._focus_lock:
                    self._latest_hand_crop = hand_crop_256
                    active_profile_id = self._active_profile_id
                    learned_labels = dict(self._learned_labels)

                if object_frame % 3 == 0:
                    fresh: list[DetectedObject] = []
                    if hand_crop_256 is not None:
                        try:
                            proto = match_visual_prototype(active_profile_id, hand_crop_256)
                        except Exception:
                            proto = None
                        if proto is not None:
                            proto_label, proto_sim = proto
                            h_bounds = _hand_bounds(hand_landmarks)
                            hx1, hy1, hx2, hy2 = h_bounds if h_bounds else (0.35, 0.35, 0.65, 0.65)
                            fresh.append(DetectedObject(
                                label=proto_label,
                                confidence=proto_sim,
                                position="in your hand",
                                center_x=(hx1 + hx2) / 2,
                                center_y=(hy1 + hy2) / 2,
                                in_hand=True,
                                x1=hx1,
                                y1=hy1,
                                x2=hx2,
                                y2=hy2,
                            ))
                    if object_detector is not None:
                        fresh.extend(
                            detect_objects(
                                object_detector,
                                small,
                                hand_position_xy,
                                hand_landmarks=hand_landmarks,
                                include_hand_crop=hand_landmarks is not None,
                                include_full_frame=True,
                            )
                        )
                    detected_objects = vote_buffer.update(fresh, now=time.monotonic())
                object_frame += 1

                focus_boxes: list[tuple[float, float, float, float, str]] = []
                for face in faces:
                    f_points = getattr(face, "landmark", ())
                    if f_points:
                        fxs = [float(p.x) for p in f_points if np.isfinite(p.x)]
                        fys = [float(p.y) for p in f_points if np.isfinite(p.y)]
                        if fxs and fys:
                            focus_boxes.append((
                                max(0.0, min(fxs) - 0.02),
                                max(0.0, min(fys) - 0.03),
                                min(1.0, max(fxs) + 0.02),
                                min(1.0, max(fys) + 0.02),
                                "FOCUS: FACE",
                            ))
                for hand in hands_found:
                    hb = _hand_bounds(hand)
                    if hb is not None:
                        focus_boxes.append((hb[0], hb[1], hb[2], hb[3], "FOCUS: HAND"))
                for item in detected_objects:
                    if item.x2 > item.x1 and item.y2 > item.y1:
                        display_label = learned_labels.get(item.label.casefold(), item.label)
                        prefix = "HELD" if item.in_hand else "FOCUS"
                        focus_boxes.append((
                            item.x1,
                            item.y1,
                            item.x2,
                            item.y2,
                            f"{prefix}: {display_label} {item.confidence:.2f}",
                        ))
                with self._focus_lock:
                    self._focus_boxes = focus_boxes

                world_state = extract_world_state(
                    small,
                    faces,
                    hands_found,
                    detected_objects,
                    time.monotonic(),
                    object_detail=(
                        scene_observer.OBJECT_DETECTOR_ERROR
                        or object_detector_detail
                    ),
                )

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
                    "detail": f"Face and hand landmarks active; {object_detector_detail}",
                    "world_state": world_state,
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
            annotated = frame.copy()
            boxes = self.focus_boxes()
            if boxes:
                h, w = annotated.shape[:2]
                yellow = (0, 225, 255)
                for bx1, by1, bx2, by2, label in boxes:
                    px1 = max(0, min(w - 1, int(bx1 * w)))
                    py1 = max(0, min(h - 1, int(by1 * h)))
                    px2 = max(0, min(w - 1, int(bx2 * w)))
                    py2 = max(0, min(h - 1, int(by2 * h)))
                    if px2 <= px1 or py2 <= py1:
                        continue
                    cv2.rectangle(annotated, (px1, py1), (px2, py2), yellow, 1)
                    text_y = max(14, py1 - 6)
                    cv2.putText(
                        annotated,
                        label,
                        (px1, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        yellow,
                        1,
                        cv2.LINE_AA,
                    )
            ok, encoded = cv2.imencode(
                ".jpg",
                annotated,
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
