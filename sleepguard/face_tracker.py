"""MediaPipe Face Mesh wrapper and consistent primary face tracking."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import cv2
import mediapipe as mp
import numpy as np

from sleepguard.lighting import AdaptiveLightingProcessor

# Outer face oval indices from MediaPipe Face Mesh for fast bounding boxes.
FACE_OVAL_INDICES: tuple[int, ...] = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)


@dataclass(frozen=True)
class NormalizedBBox:
    """Normalized [0, 1] bounding box for a detected face."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(1e-4, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(1e-4, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def diag(self) -> float:
        return math.hypot(self.width, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1))


@dataclass(frozen=True)
class FaceTrackingResult:
    """Output of FaceMeshProcessor for a single frame."""

    primary_landmarks: Sequence[Any] | None
    primary_bbox: NormalizedBBox | None
    secondary_bboxes: tuple[NormalizedBBox, ...]
    face_count: int
    lighting_mode: str


def compute_face_bbox(landmarks: Sequence[Any]) -> NormalizedBBox:
    """Compute a normalized bounding box using face oval landmarks."""
    xs: list[float] = []
    ys: list[float] = []
    n = len(landmarks)
    for idx in FACE_OVAL_INDICES:
        if idx < n:
            lm = landmarks[idx]
            xs.append(float(lm.x))
            ys.append(float(lm.y))

    if not xs:
        for lm in landmarks:
            xs.append(float(lm.x))
            ys.append(float(lm.y))

    return NormalizedBBox(
        x0=max(0.0, min(xs)),
        y0=max(0.0, min(ys)),
        x1=min(1.0, max(xs)),
        y1=min(1.0, max(ys)),
    )


class PrimaryFaceSelector:
    """Selects and locks onto the primary monitoring face across frames."""

    def __init__(self, track_memory_sec: float = 1.5) -> None:
        self.track_memory_sec = track_memory_sec
        self._last_bbox: NormalizedBBox | None = None
        self._last_seen_ts: float | None = None

    def reset(self) -> None:
        self._last_bbox = None
        self._last_seen_ts = None

    @staticmethod
    def _acquisition_score(bbox: NormalizedBBox) -> float:
        cx, cy = bbox.center
        center_dist = math.hypot(cx - 0.5, cy - 0.5)
        center_weight = max(0.25, 1.0 - 0.85 * center_dist)
        return bbox.area * center_weight

    def select(
        self,
        faces: Sequence[Sequence[Any]],
        timestamp: float,
    ) -> tuple[int | None, list[NormalizedBBox]]:
        """Return (primary_index, all_bboxes) for the detected faces."""
        if not faces:
            if (
                self._last_seen_ts is not None
                and (timestamp - self._last_seen_ts) > self.track_memory_sec
            ):
                self.reset()
            return None, []

        bboxes = [compute_face_bbox(face) for face in faces]

        has_active_track = (
            self._last_bbox is not None
            and self._last_seen_ts is not None
            and (timestamp - self._last_seen_ts) <= self.track_memory_sec
        )

        if not has_active_track:
            best_idx = max(range(len(bboxes)), key=lambda i: self._acquisition_score(bboxes[i]))
            self._last_bbox = bboxes[best_idx]
            self._last_seen_ts = timestamp
            return best_idx, bboxes

        prev = self._last_bbox
        assert prev is not None
        prev_cx, prev_cy = prev.center
        prev_diag = max(prev.diag, 0.05)
        prev_area = max(prev.area, 1e-4)

        best_idx = 0
        best_score = -1.0
        for i, bbox in enumerate(bboxes):
            cx, cy = bbox.center
            norm_dist = math.hypot(cx - prev_cx, cy - prev_cy) / prev_diag
            size_ratio = min(bbox.area, prev_area) / max(bbox.area, prev_area)
            # Strong continuity preference prevents passenger faces from stealing focus.
            proximity_score = max(0.0, 1.5 - norm_dist) * (0.4 + 0.6 * size_ratio)
            if norm_dist > 1.8:
                score = 0.1 * self._acquisition_score(bbox)
            else:
                score = proximity_score + 0.25 * self._acquisition_score(bbox)
            if score > best_score:
                best_score = score
                best_idx = i

        self._last_bbox = bboxes[best_idx]
        self._last_seen_ts = timestamp
        return best_idx, bboxes


class FaceMeshProcessor:
    """Runs single-instance MediaPipe Face Mesh on resized adaptive RGB frames."""

    def __init__(
        self,
        process_width: int = 480,
        max_num_faces: int = 2,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        lighting_processor: AdaptiveLightingProcessor | None = None,
        face_selector: PrimaryFaceSelector | None = None,
        face_mesh: Any | None = None,
    ) -> None:
        self.process_width = process_width
        self.lighting = lighting_processor or AdaptiveLightingProcessor()
        self.selector = face_selector or PrimaryFaceSelector()
        self._owns_mesh = face_mesh is None
        self._face_mesh = face_mesh or mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def _prepare_inference_frame(self, bgr_frame: np.ndarray) -> np.ndarray:
        h, w = bgr_frame.shape[:2]
        if w <= self.process_width:
            return bgr_frame
        scale = self.process_width / float(w)
        target_h = max(1, int(round(h * scale)))
        return cv2.resize(bgr_frame, (self.process_width, target_h), interpolation=cv2.INTER_LINEAR)

    def process(self, bgr_frame: np.ndarray, timestamp: float) -> FaceTrackingResult:
        """Process one BGR frame and select the primary tracked face."""
        proc_bgr = self._prepare_inference_frame(bgr_frame)
        rgb, lighting_mode = self.lighting.to_inference_rgb(proc_bgr)
        # Mark read-only so MediaPipe avoids unnecessary buffer copies.
        rgb.flags.writeable = False
        results = self._face_mesh.process(rgb)

        raw_faces = getattr(results, "multi_face_landmarks", None) or []
        landmark_lists = [
            face.landmark if hasattr(face, "landmark") else face
            for face in raw_faces
        ]

        primary_idx, bboxes = self.selector.select(landmark_lists, timestamp)
        if primary_idx is None:
            return FaceTrackingResult(
                primary_landmarks=None,
                primary_bbox=None,
                secondary_bboxes=(),
                face_count=0,
                lighting_mode=lighting_mode,
            )

        secondary = tuple(b for i, b in enumerate(bboxes) if i != primary_idx)
        return FaceTrackingResult(
            primary_landmarks=landmark_lists[primary_idx],
            primary_bbox=bboxes[primary_idx],
            secondary_bboxes=secondary,
            face_count=len(landmark_lists),
            lighting_mode=lighting_mode,
        )

    def close(self) -> None:
        if self._owns_mesh and self._face_mesh is not None:
            self._face_mesh.close()
            self._face_mesh = None

    def __enter__(self) -> "FaceMeshProcessor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
