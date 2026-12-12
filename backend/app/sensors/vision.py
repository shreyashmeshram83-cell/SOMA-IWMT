from __future__ import annotations

from collections import Counter, deque
from contextlib import closing
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from app.database import connect
from app.memory import (
    HYPERVECTOR_DIMENSIONS,
    PACKED_HYPERVECTOR_BYTES,
    cosine_similarity_packed,
)
from app.sensors.scene_observer import (
    OBJECT_DETECTOR_LABELS,
    DetectedObject,
    _deduplicate_detections,
    _hand_bounds,
    _hand_crop_region,
    create_object_detector,
    detect_objects,
    extract_world_state,
)


COCO_80_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

VISUAL_PROTOTYPE_THRESHOLD = 0.80
_PROJECTION_LOCK = threading.Lock()
_PROJECTION_CACHE: dict[int, np.ndarray] = {}
_MOBILENET_LOCK = threading.Lock()
_MOBILENET_SESSION: Any = None
_MOBILENET_CHECKED = False


def _projection_matrix(feature_dim: int) -> np.ndarray:
    with _PROJECTION_LOCK:
        matrix = _PROJECTION_CACHE.get(feature_dim)
        if matrix is None:
            rng = np.random.default_rng(4096_001 + feature_dim)
            matrix = rng.standard_normal((HYPERVECTOR_DIMENSIONS, feature_dim), dtype=np.float32)
            _PROJECTION_CACHE[feature_dim] = matrix
        return matrix


class YoloOnnxDetector:
    """Runs YOLO11s/YOLOv8s ONNX at 640x640 via onnxruntime with dual-threshold NMS."""

    def __init__(self, model_path: str | Path, input_size: int = 640) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.input_size = input_size
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def detect_bgr(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.45,
    ) -> list[tuple[str, float, float, float, float, float]]:
        if frame.size == 0:
            return []
        resized = cv2.resize(
            frame,
            (self.input_size, self.input_size),
            interpolation=cv2.INTER_LINEAR,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        outputs = self.session.run(None, {self.input_name: blob})
        pred = np.asarray(outputs[0])
        if pred.ndim == 3:
            pred = pred[0]
        if pred.ndim != 2:
            return []

        # Standard YOLOv8/11 ONNX shape is (84, 8400) -> transpose to (8400, 84)
        if pred.shape[0] in (84, 85) and pred.shape[1] > pred.shape[0]:
            pred = pred.T

        boxes_xywh: list[list[float]] = []
        scores: list[float] = []
        class_ids: list[int] = []

        if pred.shape[1] == 6:
            # Post-NMS export: [x1, y1, x2, y2, score, class_id]
            results: list[tuple[str, float, float, float, float, float]] = []
            for x1, y1, x2, y2, score, cls_idx in pred:
                if float(score) < conf_threshold:
                    continue
                idx = int(cls_idx)
                if 0 <= idx < len(COCO_80_CLASSES):
                    label = COCO_80_CLASSES[idx]
                    if label in OBJECT_DETECTOR_LABELS:
                        results.append((
                            label,
                            float(score),
                            float(np.clip(x1 / self.input_size, 0.0, 1.0)),
                            float(np.clip(y1 / self.input_size, 0.0, 1.0)),
                            float(np.clip(x2 / self.input_size, 0.0, 1.0)),
                            float(np.clip(y2 / self.input_size, 0.0, 1.0)),
                        ))
            return results

        if pred.shape[1] < 84:
            return []

        coords = pred[:, :4]
        class_scores = pred[:, 4:84]
        best_classes = np.argmax(class_scores, axis=1)
        best_scores = class_scores[np.arange(len(pred)), best_classes]
        keep = best_scores >= conf_threshold
        for (cx, cy, w, h), score, cls_idx in zip(
            coords[keep],
            best_scores[keep],
            best_classes[keep],
            strict=True,
        ):
            x1 = float(cx - w / 2)
            y1 = float(cy - h / 2)
            boxes_xywh.append([x1, y1, float(w), float(h)])
            scores.append(float(score))
            class_ids.append(int(cls_idx))

        if not boxes_xywh:
            return []
        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_threshold, iou_threshold)
        results = []
        for idx_raw in np.asarray(indices).reshape(-1):
            idx = int(idx_raw)
            cls_id = class_ids[idx]
            if not (0 <= cls_id < len(COCO_80_CLASSES)):
                continue
            label = COCO_80_CLASSES[cls_id]
            if label not in OBJECT_DETECTOR_LABELS:
                continue
            x1, y1, w, h = boxes_xywh[idx]
            results.append((
                label,
                scores[idx],
                float(np.clip(x1 / self.input_size, 0.0, 1.0)),
                float(np.clip(y1 / self.input_size, 0.0, 1.0)),
                float(np.clip((x1 + w) / self.input_size, 0.0, 1.0)),
                float(np.clip((y1 + h) / self.input_size, 0.0, 1.0)),
            ))
        return results


def create_upgraded_object_detector(models_dir: Path | None = None) -> tuple[object | None, str]:
    search_dirs = (
        [models_dir]
        if models_dir is not None
        else [
            Path(__file__).resolve().parents[2] / "models",
            Path.cwd() / "models",
            Path.cwd().parent / "models",
        ]
    )
    for directory in search_dirs:
        for name in ("yolo11s.onnx", "yolov8s.onnx"):
            candidate = directory / name
            if candidate.is_file():
                try:
                    return YoloOnnxDetector(candidate, input_size=640), f"{name} (640x640) active"
                except Exception:
                    continue
    for directory in search_dirs:
        tflite = directory / "efficientdet_lite0.tflite"
        if tflite.is_file():
            detector = create_object_detector(str(tflite))
            if detector is not None:
                return detector, "EfficientDet Lite0 (dual-pass) active"
    return None, "Object detector unavailable"


class RollingObjectVoteBuffer:
    """6-frame rolling vote buffer locking held objects at >=3/6 votes with 1.5s decay hold."""

    def __init__(
        self,
        maxlen: int = 6,
        min_votes: int = 3,
        decay_seconds: float = 1.5,
    ) -> None:
        self.maxlen = maxlen
        self.min_votes = min_votes
        self.decay_seconds = decay_seconds
        self._hand_frames: deque[list[DetectedObject]] = deque(maxlen=maxlen)
        self._locked_held: tuple[float, DetectedObject] | None = None
        self._background_cache: dict[str, tuple[float, DetectedObject]] = {}

    def update(
        self,
        detections: list[DetectedObject],
        now: float | None = None,
    ) -> list[DetectedObject]:
        current = time.monotonic() if now is None else now
        hand_items = [item for item in detections if item.in_hand]
        bg_items = [item for item in detections if not item.in_hand]

        self._hand_frames.append(hand_items)

        # Count votes across last 6 frames for held items
        counts: Counter[str] = Counter()
        latest_by_label: dict[str, DetectedObject] = {}
        for frame_items in self._hand_frames:
            seen_in_frame: set[str] = set()
            for item in frame_items:
                key = item.label.casefold()
                if key not in seen_in_frame:
                    counts[key] += 1
                    seen_in_frame.add(key)
                latest_by_label[key] = item

        locked_held: DetectedObject | None = None
        if counts:
            top_label, top_votes = counts.most_common(1)[0]
            if top_votes >= self.min_votes:
                locked_held = latest_by_label[top_label]
                self._locked_held = (current, locked_held)
        if locked_held is None and self._locked_held is not None:
            locked_at, prev_item = self._locked_held
            if current - locked_at <= self.decay_seconds:
                locked_held = prev_item
            else:
                self._locked_held = None

        for item in bg_items:
            self._background_cache[item.label.casefold()] = (current, item)
        self._background_cache = {
            key: (ts, obj)
            for key, (ts, obj) in self._background_cache.items()
            if current - ts <= self.decay_seconds
        }

        merged: list[DetectedObject] = []
        if locked_held is not None:
            merged.append(locked_held)
        elif hand_items:
            merged.extend(hand_items)
        merged.extend(obj for _, obj in self._background_cache.values())
        return _deduplicate_detections(merged)[:5]


def extract_hand_crop_256(
    frame: np.ndarray,
    hand_landmarks: object | None,
) -> np.ndarray | None:
    if frame.size == 0 or hand_landmarks is None:
        return None
    bounds = _hand_bounds(hand_landmarks)
    if bounds is None:
        return None
    height, width = frame.shape[:2]
    region = _hand_crop_region(bounds, width, height)
    if region is None:
        return None
    x1, y1, x2, y2 = region
    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return None
    return cv2.resize(patch, (256, 256), interpolation=cv2.INTER_LINEAR)


def _get_mobilenet_session() -> Any | None:
    global _MOBILENET_SESSION, _MOBILENET_CHECKED
    with _MOBILENET_LOCK:
        if _MOBILENET_CHECKED:
            return _MOBILENET_SESSION
        _MOBILENET_CHECKED = True
        models_dir = Path(__file__).resolve().parents[2] / "models"
        for name in ("mobilenetv3_small.onnx", "mobilenet_v3_small.onnx"):
            candidate = models_dir / name
            if candidate.is_file():
                try:
                    import onnxruntime as ort

                    _MOBILENET_SESSION = ort.InferenceSession(
                        str(candidate),
                        providers=["CPUExecutionProvider"],
                    )
                    return _MOBILENET_SESSION
                except Exception:
                    return None
        return None


def extract_visual_embedding(crop_256: np.ndarray) -> np.ndarray:
    session = _get_mobilenet_session()
    if session is not None:
        try:
            resized = cv2.resize(crop_256, (224, 224), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            normed = np.transpose((rgb - mean) / std, (2, 0, 1))[None, ...]
            input_name = session.get_inputs()[0].name
            vec = np.asarray(session.run(None, {input_name: normed})[0], dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 1e-8 else vec
        except Exception:
            pass

    # Lightweight deterministic spatial Lab color + Sobel edge embedding (192-D)
    patch = cv2.resize(crop_256, (64, 64), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)

    features: list[np.ndarray] = []
    for row in range(2):
        for col in range(2):
            sub_lab = lab[row * 32 : (row + 1) * 32, col * 32 : (col + 1) * 32]
            sub_mag = mag[row * 32 : (row + 1) * 32, col * 32 : (col + 1) * 32]
            l_hist = cv2.calcHist([sub_lab], [0], None, [12], [0, 256]).reshape(-1)
            a_hist = cv2.calcHist([sub_lab], [1], None, [12], [0, 256]).reshape(-1)
            b_hist = cv2.calcHist([sub_lab], [2], None, [12], [0, 256]).reshape(-1)
            e_hist, _ = np.histogram(sub_mag, bins=12, range=(0.0, 2.0))
            features.extend((l_hist, a_hist, b_hist, e_hist.astype(np.float32)))

    vec = np.concatenate(features).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def bind_visual_hypervector(embedding: np.ndarray) -> bytes:
    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    proj = _projection_matrix(vec.size)
    projected = proj @ vec
    return np.packbits(projected >= 0.0, bitorder="little").tobytes()


def store_visual_prototype(
    profile_id: int,
    label: str,
    crop_256: np.ndarray,
) -> bytes:
    clean_label = " ".join(label.split()).strip(" .?!,:;")
    embedding = extract_visual_embedding(crop_256)
    hv = bind_visual_hypervector(embedding)
    with closing(connect()) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO visual_object_prototypes(profile_id, label, hypervector)
                VALUES (?, ?, ?)
                """,
                (profile_id, clean_label, hv),
            )
    return hv


def match_visual_prototype(
    profile_id: int,
    crop_256: np.ndarray,
    threshold: float = VISUAL_PROTOTYPE_THRESHOLD,
) -> tuple[str, float] | None:
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT label, hypervector
            FROM visual_object_prototypes
            WHERE profile_id=?
            ORDER BY id DESC
            LIMIT 200
            """,
            (profile_id,),
        ).fetchall()
    if not rows:
        return None
    query_hv = bind_visual_hypervector(extract_visual_embedding(crop_256))
    valid_rows = [
        (str(label), bytes(hv))
        for label, hv in rows
        if hv is not None and len(hv) == PACKED_HYPERVECTOR_BYTES
    ]
    if not valid_rows:
        return None
    candidates = np.frombuffer(
        b"".join(hv for _, hv in valid_rows),
        dtype=np.uint8,
    ).reshape(-1, PACKED_HYPERVECTOR_BYTES)
    sims = cosine_similarity_packed(query_hv, candidates)
    best_idx = int(np.argmax(sims))
    best_sim = float(sims[best_idx])
    if best_sim > threshold:
        return valid_rows[best_idx][0], best_sim
    return None
