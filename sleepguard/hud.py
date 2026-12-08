"""Lightweight OpenCV HUD and facial landmark overlay renderer."""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np

from sleepguard.face_tracker import FaceTrackingResult, NormalizedBBox
from sleepguard.metrics import (
    LEFT_EYE_INDICES,
    MOUTH_OVERLAY_INDICES,
    RIGHT_EYE_INDICES,
    AnalysisSnapshot,
)

STATUS_COLORS: dict[str, tuple[int, int, int]] = {
    "Normal": (80, 220, 100),
    "Sleepy": (0, 215, 255),
    "Fatigued": (60, 60, 245),
    "Holding": (0, 180, 255),
    "No Face": (180, 180, 180),
}


def _blend_panel(
    frame: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int] = (24, 24, 28),
    alpha: float = 0.72,
) -> None:
    """Alpha-blend a solid panel onto an ROI only, avoiding full-frame copies."""
    h, w = frame.shape[:2]
    rx0, ry0 = max(0, x0), max(0, y0)
    rx1, ry1 = min(w, x1), min(h, y1)
    if rx1 <= rx0 or ry1 <= ry0:
        return
    roi = frame[ry0:ry1, rx0:rx1]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _draw_bbox(
    frame: np.ndarray,
    bbox: NormalizedBBox,
    color: tuple[int, int, int],
    label: str | None = None,
    thickness: int = 2,
) -> None:
    h, w = frame.shape[:2]
    x0 = max(0, min(w - 1, int(bbox.x0 * w)))
    y0 = max(0, min(h - 1, int(bbox.y0 * h)))
    x1 = max(0, min(w - 1, int(bbox.x1 * w)))
    y1 = max(0, min(h - 1, int(bbox.y1 * h)))
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, thickness)
    if label:
        cv2.putText(
            frame,
            label,
            (x0, max(16, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def _draw_landmarks(
    frame: np.ndarray,
    landmarks: Sequence[Any],
    drowsy: bool,
    yawning: bool,
) -> None:
    h, w = frame.shape[:2]
    eye_color = (60, 70, 255) if drowsy else (80, 240, 120)
    for indices in (LEFT_EYE_INDICES, RIGHT_EYE_INDICES):
        pts = np.array(
            [[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in indices],
            dtype=np.int32,
        )
        cv2.polylines(frame, [pts], isClosed=True, color=eye_color, thickness=1, lineType=cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(frame, (int(px), int(py)), 2, eye_color, -1)

    mouth_color = (0, 140, 255) if yawning else (255, 190, 60)
    mouth_pts = np.array(
        [[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in MOUTH_OVERLAY_INDICES],
        dtype=np.int32,
    )
    cv2.polylines(frame, [mouth_pts], isClosed=True, color=mouth_color, thickness=1, lineType=cv2.LINE_AA)


class HUDRenderer:
    """Renders telemetry, alerts, and landmark overlays onto the display frame."""

    def render(
        self,
        frame: np.ndarray,
        snapshot: AnalysisSnapshot,
        tracking: FaceTrackingResult,
        fps: float,
        muted: bool,
        show_overlay: bool = True,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        status_color = STATUS_COLORS.get(snapshot.status, (220, 220, 220))

        if show_overlay:
            for sec_box in tracking.secondary_bboxes:
                _draw_bbox(frame, sec_box, (120, 120, 120), "Secondary", thickness=1)

            if tracking.primary_bbox is not None:
                box_color = (60, 60, 255) if snapshot.drowsy else status_color
                face_label = "Driver (Primary)" if tracking.face_count > 1 else None
                _draw_bbox(frame, tracking.primary_bbox, box_color, face_label, thickness=1)

            if tracking.primary_landmarks is not None:
                _draw_landmarks(
                    frame,
                    tracking.primary_landmarks,
                    drowsy=snapshot.drowsy,
                    yawning=snapshot.yawning,
                )

        # Dashboard card (top-left)
        panel_w = min(w - 20, 320)
        panel_h = 196
        _blend_panel(frame, 10, 10, 10 + panel_w, 10 + panel_h)
        cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), (70, 75, 85), 1)

        cv2.putText(
            frame,
            "SleepGuard AI",
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            snapshot.status.upper(),
            (20, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            status_color,
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"EAR: {snapshot.ear:.2f} (thr {snapshot.active_ear_threshold:.2f})",
            (20, 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"MAR: {snapshot.mar:.2f} | Closed: {snapshot.eye_closed_sec:.2f}s",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Blinks: {snapshot.total_blinks} ({snapshot.blinks_per_min:.0f}/m)  Yawns: {snapshot.total_yawns}",
            (20, 132),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 210, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"PERCLOS: {snapshot.perclos_pct:.1f}% | Light: {tracking.lighting_mode}",
            (20, 152),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 200, 215),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Fatigue Score: {snapshot.fatigue_score:.0f}/100",
            (20, 174),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 230, 255),
            1,
            cv2.LINE_AA,
        )

        # Fatigue progress bar
        bar_x0, bar_y0 = 20, 184
        bar_max_w = panel_w - 20
        cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_max_w, bar_y0 + 12), (55, 58, 65), -1)
        fill_w = int(bar_max_w * (max(0.0, min(100.0, snapshot.fatigue_score)) / 100.0))
        if fill_w > 0:
            cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + fill_w, bar_y0 + 12), status_color, -1)

        # Top-right FPS / Mute / Multi-face badge
        badge_x0 = max(10, w - 155)
        _blend_panel(frame, badge_x0, 10, w - 10, 62 if muted else 40)
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (badge_x0 + 10, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if muted:
            cv2.putText(
                frame,
                "ALARM MUTED",
                (badge_x0 + 10, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 185, 255),
                1,
                cv2.LINE_AA,
            )

        # Alert banners
        if snapshot.drowsy:
            _blend_panel(frame, max(10, w // 2 - 175), 14, min(w - 10, w // 2 + 175), 62, (20, 20, 160), 0.85)
            cv2.putText(
                frame,
                "DROWSINESS ALERT!",
                (max(20, w // 2 - 150), 47),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        elif snapshot.yawning:
            _blend_panel(frame, max(10, w // 2 - 155), 14, min(w - 10, w // 2 + 155), 56, (20, 85, 160), 0.82)
            cv2.putText(
                frame,
                "YAWNING DETECTED",
                (max(20, w // 2 - 132), 43),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if snapshot.calibrating:
            msg = f"Calibrating open eyes... {int(snapshot.calibration_progress * 100)}%"
            _blend_panel(frame, 10, h - 62, min(w - 10, 350), h - 34, (30, 80, 110), 0.85)
            cv2.putText(
                frame,
                msg,
                (20, h - 43),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Bottom shortcut bar
        _blend_panel(frame, 0, h - 28, w, h, (18, 20, 24), 0.72)
        cv2.putText(
            frame,
            "ESC: Exit | M: Mute | C: Calibrate | D: Overlay | R: Reset",
            (12, h - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (205, 210, 215),
            1,
            cv2.LINE_AA,
        )
        return frame
