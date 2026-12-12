from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Iterable

import cv2
import numpy as np


OBJECT_DETECTOR_ERROR: str | None = None
OBJECT_DETECTOR_LABELS = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter",
    "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
    "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
}


@dataclass(frozen=True)
class DetectedObject:
    label: str
    confidence: float
    position: str
    center_x: float
    center_y: float
    in_hand: bool = False
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 0.0
    y2: float = 0.0


@dataclass(frozen=True)
class WorldState:
    face_present: bool
    mouth_state: str
    mouth_corner_state: str
    eyebrow_state: str
    head_direction: str
    head_yaw: float
    head_pitch: float
    hand_gesture: str
    hand_position: str
    lighting: str
    mean_luminance: float
    objects: tuple[DetectedObject, ...]
    object_detail: str
    updated_at: float
    unclassified_hand_item: bool = False


def create_object_detector(model_path: str) -> object | None:
    global OBJECT_DETECTOR_ERROR
    OBJECT_DETECTOR_ERROR = None
    try:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        model_bytes = Path(model_path).read_bytes()
        base = python.BaseOptions(model_asset_buffer=model_bytes)
        options = vision.ObjectDetectorOptions(
            base_options=base,
            running_mode=vision.RunningMode.IMAGE,
            max_results=10,
            score_threshold=0.25,
        )
        return vision.ObjectDetector.create_from_options(options)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        OBJECT_DETECTOR_ERROR = str(error)
        return None


def detect_objects(
    detector: object | None,
    frame: np.ndarray,
    hand_position: tuple[float, float] | None,
    hand_landmarks: object | None = None,
    include_hand_crop: bool = False,
    include_full_frame: bool = True,
) -> list[DetectedObject]:
    global OBJECT_DETECTOR_ERROR
    if detector is None:
        return []
    try:
        import mediapipe as mp

        height, width = frame.shape[:2]
        hand_bounds = _hand_bounds(hand_landmarks)
        detections: list[DetectedObject] = []
        if include_full_frame or hand_bounds is None:
            detections.extend(
                _detect_in_region(
                    detector,
                    mp,
                    frame,
                    (0, 0, width, height),
                    (width, height),
                    hand_bounds,
                    hand_position,
                    min_confidence=0.45,
                )
            )
        if include_hand_crop and hand_bounds is not None:
            crop_region = _hand_crop_region(hand_bounds, width, height)
            if crop_region is not None:
                x1, y1, x2, y2 = crop_region
                crop = (
                    cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LINEAR)
                    if hasattr(detector, "detect_bgr")
                    else frame[y1:y2, x1:x2]
                )
                detections.extend(
                    _detect_in_region(
                        detector,
                        mp,
                        crop,
                        crop_region,
                        (width, height),
                        hand_bounds,
                        hand_position,
                        min_confidence=0.28,
                    )
                )
        OBJECT_DETECTOR_ERROR = None
        return _deduplicate_detections(detections)[:5]
    except (
        AttributeError,
        cv2.error,
        ImportError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        OBJECT_DETECTOR_ERROR = f"Object detector inference failed: {error}"
        return []


def _hand_bounds(hand_landmarks: object | None) -> tuple[float, float, float, float] | None:
    points = getattr(hand_landmarks, "landmark", ())
    if not points:
        return None
    coordinates = [
        (float(point.x), float(point.y))
        for point in points
        if np.isfinite(point.x) and np.isfinite(point.y)
    ]
    if not coordinates:
        return None
    xs, ys = zip(*coordinates)
    return min(xs), min(ys), max(xs), max(ys)


def _hand_crop_region(
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    if width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = bounds
    center_x = (x1 + x2) * width / 2
    center_y = (y1 + y2) * height / 2
    side = int(max((x2 - x1) * width, (y2 - y1) * height, min(width, height) * 0.45))
    side = min(side, width, height)
    left = int(np.clip(center_x - side / 2, 0, width - side))
    top = int(np.clip(center_y - side / 2, 0, height - side))
    return left, top, left + side, top + side


def _detect_in_region(
    detector: object,
    mediapipe: object,
    frame: np.ndarray,
    region: tuple[int, int, int, int],
    frame_size: tuple[int, int],
    hand_bounds: tuple[float, float, float, float] | None,
    hand_position: tuple[float, float] | None,
    min_confidence: float = 0.30,
) -> list[DetectedObject]:
    x1, y1, x2, y2 = region
    if hasattr(detector, "detect_bgr"):
        raw = detector.detect_bgr(frame, conf_threshold=min_confidence)
        frame_width, frame_height = frame_size
        region_width = x2 - x1
        region_height = y2 - y1
        detections: list[DetectedObject] = []
        for label, score, rx1, ry1, rx2, ry2 in raw:
            if label not in OBJECT_DETECTOR_LABELS:
                continue
            box_x1 = (x1 + rx1 * region_width) / frame_width
            box_y1 = (y1 + ry1 * region_height) / frame_height
            box_x2 = (x1 + rx2 * region_width) / frame_width
            box_y2 = (y1 + ry2 * region_height) / frame_height
            center_x = (box_x1 + box_x2) / 2
            center_y = (box_y1 + box_y2) / 2
            in_hand = _overlaps_hand((box_x1, box_y1, box_x2, box_y2), hand_bounds)
            if in_hand:
                position = "in your hand"
            elif hand_position is not None and (
                (center_x - hand_position[0]) ** 2 + (center_y - hand_position[1]) ** 2
            ) ** 0.5 < 0.22:
                position = "near your hand"
            else:
                position = (
                    "on the left" if center_x < 0.33 else
                    "on the right" if center_x > 0.67 else
                    "in the background"
                )
            detections.append(DetectedObject(
                label=label,
                confidence=float(score),
                position=position,
                center_x=float(center_x),
                center_y=float(center_y),
                in_hand=in_hand,
                x1=float(np.clip(box_x1, 0.0, 1.0)),
                y1=float(np.clip(box_y1, 0.0, 1.0)),
                x2=float(np.clip(box_x2, 0.0, 1.0)),
                y2=float(np.clip(box_y2, 0.0, 1.0)),
            ))
        return detections

    image = mediapipe.Image(
        image_format=mediapipe.ImageFormat.SRGB,
        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
    )
    result = detector.detect(image)
    frame_width, frame_height = frame_size
    region_width = x2 - x1
    region_height = y2 - y1
    detections = []
    for detection in result.detections:
        if not detection.categories:
            continue
        category = detection.categories[0]
        if float(category.score) < min_confidence:
            continue
        label = str(category.category_name).casefold()
        if label not in OBJECT_DETECTOR_LABELS:
            continue
        box = detection.bounding_box
        box_x1 = (x1 + box.origin_x * region_width / max(frame.shape[1], 1)) / frame_width
        box_y1 = (y1 + box.origin_y * region_height / max(frame.shape[0], 1)) / frame_height
        box_x2 = (x1 + (box.origin_x + box.width) * region_width / max(frame.shape[1], 1)) / frame_width
        box_y2 = (y1 + (box.origin_y + box.height) * region_height / max(frame.shape[0], 1)) / frame_height
        center_x = (box_x1 + box_x2) / 2
        center_y = (box_y1 + box_y2) / 2
        in_hand = _overlaps_hand((box_x1, box_y1, box_x2, box_y2), hand_bounds)
        if in_hand:
            position = "in your hand"
        elif hand_position is not None and (
            (center_x - hand_position[0]) ** 2 + (center_y - hand_position[1]) ** 2
        ) ** 0.5 < 0.22:
            position = "near your hand"
        else:
            position = (
                "on the left" if center_x < 0.33 else
                "on the right" if center_x > 0.67 else
                "in the background"
            )
        detections.append(DetectedObject(
            label=label,
            confidence=float(category.score),
            position=position,
            center_x=float(center_x),
            center_y=float(center_y),
            in_hand=in_hand,
            x1=float(np.clip(box_x1, 0.0, 1.0)),
            y1=float(np.clip(box_y1, 0.0, 1.0)),
            x2=float(np.clip(box_x2, 0.0, 1.0)),
            y2=float(np.clip(box_y2, 0.0, 1.0)),
        ))
    return detections


def _overlaps_hand(
    object_bounds: tuple[float, float, float, float],
    hand_bounds: tuple[float, float, float, float] | None,
) -> bool:
    if hand_bounds is None:
        return False
    ox1, oy1, ox2, oy2 = object_bounds
    hx1, hy1, hx2, hy2 = hand_bounds
    intersection = max(0.0, min(ox2, hx2) - max(ox1, hx1)) * max(
        0.0, min(oy2, hy2) - max(oy1, hy1)
    )
    object_area = max(0.0, ox2 - ox1) * max(0.0, oy2 - oy1)
    return object_area > 0 and intersection / object_area >= 0.12


def _deduplicate_detections(detections: list[DetectedObject]) -> list[DetectedObject]:
    unique: list[DetectedObject] = []
    for candidate in sorted(detections, key=lambda item: item.confidence, reverse=True):
        duplicate_index = next(
            (
                index
                for index, current in enumerate(unique)
                if current.label == candidate.label
                and abs(current.center_x - candidate.center_x) < 0.12
                and abs(current.center_y - candidate.center_y) < 0.12
            ),
            None,
        )
        if duplicate_index is None:
            unique.append(candidate)
        elif candidate.in_hand and not unique[duplicate_index].in_hand:
            unique[duplicate_index] = candidate
    return unique


def _distance(a: object, b: object) -> float:
    return float(((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5)


def _has_unclassified_hand_item(
    frame: np.ndarray,
    hand_landmarks: object | None,
    detected_objects: list[DetectedObject],
) -> bool:
    if hand_landmarks is None or any(item.in_hand for item in detected_objects):
        return False
    bounds = _hand_bounds(hand_landmarks)
    if bounds is None or frame.size == 0:
        return False
    height, width = frame.shape[:2]
    crop_region = _hand_crop_region(bounds, width, height)
    if crop_region is None:
        return False
    x1, y1, x2, y2 = crop_region
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    # High edge complexity + contrast around a non-open hand suggests an unrecognized held object
    edge_var = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
    return edge_var >= 220.0


def extract_world_state(
    frame: np.ndarray,
    faces: Iterable[object],
    hands: Iterable[object],
    detected_objects: list[DetectedObject],
    updated_at: float,
    previous_gesture: str = "none",
    object_detail: str | None = None,
) -> dict[str, object]:
    face_list = list(faces)
    hand_list = list(hands)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    luminance = float(np.mean(gray))
    lighting = "dim indoor light" if luminance < 70 else "well-lit room"

    mouth_state = "closed"
    mouth_corner_state = "neutral"
    eyebrow_state = "relaxed"
    head_direction = "looking away"
    head_yaw = 0.0
    head_pitch = 0.0

    if face_list:
        points = face_list[0].landmark
        if len(points) < 478:
            points = None
        else:
            pass
    if face_list and points is not None:
        left_mouth = points[61]
        right_mouth = points[291]
        upper_lip = points[13]
        lower_lip = points[14]
        lip_center_x = (upper_lip.x + lower_lip.x) / 2
        lip_center_y = (upper_lip.y + lower_lip.y) / 2

        mouth_width = _distance(left_mouth, right_mouth)
        mouth_open = _distance(upper_lip, lower_lip)
        mouth_ratio = mouth_open / max(mouth_width, 1e-6)
        if mouth_ratio > 0.20:
            mouth_state = "open"
        else:
            mouth_state = "closed"

        corner_lift = (
            lip_center_y - (left_mouth.y + right_mouth.y) / 2
        )
        if corner_lift > 0.012:
            mouth_corner_state = "raised"
        elif corner_lift < -0.012:
            mouth_corner_state = "lowered"
        else:
            mouth_corner_state = "neutral"

        left_brow = points[107]
        right_brow = points[336]
        left_eye = points[33]
        right_eye = points[263]
        brow_eye_gap = (
            (left_brow.y - left_eye.y) + (right_brow.y - right_eye.y)
        ) / 2
        brow_dx = abs(left_brow.x - right_brow.x)
        brow_spread = abs(left_eye.x - right_eye.x)
        if brow_eye_gap < 0.018:
            eyebrow_state = "lowered"
        elif brow_eye_gap > 0.055:
            eyebrow_state = "raised"
        else:
            eyebrow_state = "relaxed"
        if brow_dx / max(brow_spread, 1e-6) < 0.72:
            eyebrow_state = "furrowed"

        nose = points[1]
        eye_center_x = (left_eye.x + right_eye.x) / 2
        eye_center_y = (left_eye.y + right_eye.y) / 2
        head_yaw = float(np.clip((nose.x - eye_center_x) * 2.4, -1, 1))
        head_pitch = float(np.clip((nose.y - eye_center_y) * 2.4, -1, 1))
        if abs(head_yaw) < 0.18 and abs(head_pitch) < 0.18:
            head_direction = "looking directly at me"
        elif abs(head_pitch) > 0.35:
            head_direction = "tilted"
        else:
            head_direction = "looking away"

    gesture = "none"
    hand_position = "unknown"
    if hand_list:
        raw_landmarks = getattr(hand_list[0], "landmark", None)
        landmarks = raw_landmarks if raw_landmarks is not None and len(raw_landmarks) >= 21 else None
    else:
        landmarks = None
    if landmarks is not None:
        extended_fingers = 0
        for tip_index, pip_index in ((8, 6), (12, 10), (16, 14), (20, 18)):
            if landmarks[tip_index].y < landmarks[pip_index].y - 0.012:
                extended_fingers += 1
        thumb_extended = landmarks[4].x < landmarks[3].x - 0.018
        if thumb_extended:
            extended_fingers += 1
        if extended_fingers >= 4:
            gesture = "open_palm"
        elif extended_fingers == 0:
            gesture = "closed_fist"
        else:
            gesture = "none"

        wrist_x = landmarks[0].x
        wrist_y = landmarks[0].y
        if wrist_x < 0.33:
            horizontal = "left"
        elif wrist_x > 0.67:
            horizontal = "right"
        else:
            horizontal = "center"
        if wrist_y < 0.38:
            vertical = "upper"
        elif wrist_y > 0.68:
            vertical = "lower"
        else:
            vertical = "middle"
        hand_position = f"{vertical} {horizontal}"

    unclassified_hand_item = (
        gesture != "open_palm"
        and _has_unclassified_hand_item(frame, hand_list[0] if hand_list else None, detected_objects)
    )

    state = WorldState(
        face_present=bool(face_list),
        mouth_state=mouth_state,
        mouth_corner_state=mouth_corner_state,
        eyebrow_state=eyebrow_state,
        head_direction=head_direction,
        head_yaw=head_yaw,
        head_pitch=head_pitch,
        hand_gesture=gesture,
        hand_position=hand_position,
        lighting=lighting,
        mean_luminance=luminance,
        objects=tuple(detected_objects),
        object_detail=(
            ", ".join(
                f"{item.label} {item.position} ({item.confidence:.2f})"
                for item in detected_objects
            )
            if detected_objects
            else (
                "Possible unrecognized item near hand"
                if unclassified_hand_item
                else f"No confident room objects detected; {object_detail}"
                if object_detail
                else "No room objects detected"
            )
        ),
        updated_at=updated_at,
        unclassified_hand_item=unclassified_hand_item,
    )
    return asdict(state)
