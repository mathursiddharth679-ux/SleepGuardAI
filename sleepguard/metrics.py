"""Facial geometry metrics, temporal smoothing, and drowsiness state machine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import statistics
from typing import Any, Sequence

from sleepguard.config import SleepGuardConfig

# MediaPipe Face Mesh landmark indices (468 / 478 topology)
LEFT_EYE_INDICES: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_INDICES: tuple[int, ...] = (362, 385, 387, 263, 373, 380)

# Inner lip vertical pairs + inner mouth corners for scale-invariant MAR
MOUTH_VERTICAL_PAIRS: tuple[tuple[int, int], ...] = (
    (82, 87),
    (13, 14),
    (312, 317),
)
MOUTH_HORIZONTAL_PAIR: tuple[int, int] = (78, 308)
MOUTH_OVERLAY_INDICES: tuple[int, ...] = (78, 82, 13, 312, 308, 317, 14, 87)


def _landmark_dist(
    landmarks: Sequence[Any],
    idx_a: int,
    idx_b: int,
    width: float,
    height: float,
) -> float:
    lm_a = landmarks[idx_a]
    lm_b = landmarks[idx_b]
    return math.hypot((lm_a.x - lm_b.x) * width, (lm_a.y - lm_b.y) * height)


def compute_ear(
    landmarks: Sequence[Any],
    eye_indices: tuple[int, ...],
    width: float,
    height: float,
) -> float:
    """Compute subpixel Eye Aspect Ratio (EAR) for a 6-point eye contour."""
    vert_a = _landmark_dist(landmarks, eye_indices[1], eye_indices[5], width, height)
    vert_b = _landmark_dist(landmarks, eye_indices[2], eye_indices[4], width, height)
    horiz = _landmark_dist(landmarks, eye_indices[0], eye_indices[3], width, height)
    if horiz <= 1e-6:
        return 0.0
    return (vert_a + vert_b) / (2.0 * horiz)


def compute_mar(landmarks: Sequence[Any], width: float, height: float) -> float:
    """Compute scale-invariant Mouth Aspect Ratio (MAR) from inner lip landmarks."""
    horiz = _landmark_dist(
        landmarks,
        MOUTH_HORIZONTAL_PAIR[0],
        MOUTH_HORIZONTAL_PAIR[1],
        width,
        height,
    )
    if horiz <= 1e-6:
        return 0.0
    vert_sum = sum(
        _landmark_dist(landmarks, top, bot, width, height)
        for top, bot in MOUTH_VERTICAL_PAIRS
    )
    return vert_sum / (len(MOUTH_VERTICAL_PAIRS) * horiz)


class TimeAwareEMA:
    """FPS-independent exponential moving average filter."""

    def __init__(self, tau_sec: float) -> None:
        self.tau_sec = tau_sec
        self._value: float | None = None

    @property
    def value(self) -> float | None:
        return self._value

    def reset(self) -> None:
        self._value = None

    def update(self, sample: float, dt: float) -> float:
        if self._value is None or self.tau_sec <= 0.0 or dt <= 0.0:
            self._value = sample
            return sample
        alpha = 1.0 - math.exp(-dt / self.tau_sec)
        alpha = max(0.05, min(1.0, alpha))
        self._value = alpha * sample + (1.0 - alpha) * self._value
        return self._value


@dataclass(frozen=True)
class AnalysisSnapshot:
    """Immutable per-frame drowsiness analysis result for HUD, alarm, and tests."""

    face_detected: bool
    face_grace_active: bool
    left_ear: float
    right_ear: float
    ear: float
    raw_ear: float
    mar: float
    raw_mar: float
    eye_closed: bool
    eye_closed_sec: float
    drowsy: bool
    yawning: bool
    alarm_active: bool
    fatigue_score: float
    status: str
    total_blinks: int
    blinks_per_min: float
    total_yawns: int
    perclos_pct: float
    active_ear_threshold: float
    calibrating: bool
    calibration_progress: float


class DrowsinessAnalyzer:
    """Stateful analyzer combining EAR, blink/microsleep timing, MAR yawn logic, and fatigue."""

    def __init__(self, config: SleepGuardConfig) -> None:
        self.cfg = config
        self.active_ear_threshold = config.ear_threshold

        self._left_ear_ema = TimeAwareEMA(config.ear_smoothing_tau_sec)
        self._right_ear_ema = TimeAwareEMA(config.ear_smoothing_tau_sec)
        self._avg_ear_ema = TimeAwareEMA(config.ear_smoothing_tau_sec)
        self._mar_ema = TimeAwareEMA(config.mar_smoothing_tau_sec)

        self._last_ts: float | None = None
        self._last_face_ts: float | None = None

        # Eye closure state
        self._eyes_closed = False
        self._eye_closed_elapsed = 0.0
        self._drowsy = False
        self._drowsy_event_counted = False
        self._total_blinks = 0
        self._blink_timestamps: deque[float] = deque()
        self._perclos_samples: deque[tuple[float, float, bool]] = deque()

        # Mouth / yawn state
        self._mouth_open = False
        self._mouth_open_elapsed = 0.0
        self._mouth_peak_mar = 0.0
        self._yawn_raw_history: deque[tuple[float, float]] = deque(maxlen=360)
        self._yawning = False
        self._yawn_event_counted = False
        self._last_yawn_counted_ts = -1e9
        self._total_yawns = 0

        # Fatigue & calibration
        self._fatigue_score = 0.0
        self._calibrating = False
        self._cal_start_ts = 0.0
        self._cal_samples: list[float] = []

    def start_calibration(self, timestamp: float | None = None) -> None:
        """Begin open-eye baseline EAR calibration."""
        self._calibrating = True
        self._cal_start_ts = timestamp if timestamp is not None else (self._last_ts or 0.0)
        self._cal_samples.clear()

    def reset(self) -> None:
        """Reset transient detection state and fatigue score."""
        self.active_ear_threshold = self.cfg.ear_threshold
        self._reset_smoothers()
        self._eyes_closed = False
        self._eye_closed_elapsed = 0.0
        self._drowsy = False
        self._drowsy_event_counted = False
        self._total_blinks = 0
        self._blink_timestamps.clear()
        self._perclos_samples.clear()
        self._reset_mouth_state()
        self._total_yawns = 0
        self._fatigue_score = 0.0
        self._calibrating = False
        self._cal_samples.clear()
        self._last_face_ts = None

    def _reset_smoothers(self) -> None:
        self._left_ear_ema.reset()
        self._right_ear_ema.reset()
        self._avg_ear_ema.reset()
        self._mar_ema.reset()

    def _reset_mouth_state(self) -> None:
        self._mouth_open = False
        self._mouth_open_elapsed = 0.0
        self._mouth_peak_mar = 0.0
        self._yawn_raw_history.clear()
        self._yawning = False
        self._yawn_event_counted = False

    def _update_calibration(self, raw_ear: float, timestamp: float) -> float:
        if not self._calibrating:
            return 0.0
        if self._cal_start_ts == 0.0:
            self._cal_start_ts = timestamp

        elapsed = max(0.0, timestamp - self._cal_start_ts)
        # Ignore blink dips during baseline open-eye capture.
        if raw_ear >= 0.16:
            self._cal_samples.append(raw_ear)

        dur = self.cfg.calibration_duration_sec
        if elapsed < dur:
            return min(0.99, elapsed / dur)

        if len(self._cal_samples) >= 5:
            baseline = statistics.median(self._cal_samples)
            adapted = baseline * self.cfg.calibration_ear_ratio
            self.active_ear_threshold = max(0.17, min(0.28, adapted))

        self._calibrating = False
        self._cal_samples.clear()
        return 1.0

    def _is_talking_pattern(self, timestamp: float) -> bool:
        """Detect speech-like rapid mouth oscillations within the yawn window."""
        cutoff = timestamp - self.cfg.yawn_duration_sec
        while self._yawn_raw_history and self._yawn_raw_history[0][0] < cutoff:
            self._yawn_raw_history.popleft()

        if len(self._yawn_raw_history) < 6:
            return False

        samples = [val for _, val in self._yawn_raw_history]
        low_count = sum(1 for v in samples if v < self.cfg.talking_low_mar_cutoff)
        if (low_count / len(samples)) > self.cfg.talking_max_low_ratio:
            return True

        release = self.cfg.mar_release_threshold
        downward_crossings = 0
        for prev, curr in zip(samples, samples[1:]):
            if prev >= release > curr:
                downward_crossings += 1
        return downward_crossings > self.cfg.talking_max_oscillations

    def _compute_perclos(self, timestamp: float, dt: float, closed: bool) -> float:
        if dt > 0.0:
            self._perclos_samples.append((timestamp, dt, closed))
        cutoff = timestamp - self.cfg.perclos_window_sec
        while self._perclos_samples and self._perclos_samples[0][0] < cutoff:
            self._perclos_samples.popleft()

        total_dt = sum(item[1] for item in self._perclos_samples)
        if total_dt < 3.0:
            return 0.0
        closed_dt = sum(item[1] for item in self._perclos_samples if item[2])
        return 100.0 * (closed_dt / total_dt)

    def _compute_blink_rate(self, timestamp: float) -> float:
        cutoff = timestamp - 60.0
        while self._blink_timestamps and self._blink_timestamps[0] < cutoff:
            self._blink_timestamps.popleft()
        return float(len(self._blink_timestamps))

    def _status_from_fatigue(self) -> str:
        if self._fatigue_score < self.cfg.sleepy_score_threshold:
            return "Normal"
        if self._fatigue_score < self.cfg.fatigued_score_threshold:
            return "Sleepy"
        return "Fatigued"

    def update(
        self,
        landmarks: Sequence[Any] | None,
        width: float,
        height: float,
        timestamp: float,
    ) -> AnalysisSnapshot:
        """Update drowsiness state for a frame and return a full snapshot."""
        dt = 0.0 if self._last_ts is None else max(0.0, min(0.5, timestamp - self._last_ts))
        self._last_ts = timestamp

        if landmarks is None:
            return self._handle_missing_face(timestamp, dt)

        self._last_face_ts = timestamp

        raw_left = compute_ear(landmarks, LEFT_EYE_INDICES, width, height)
        raw_right = compute_ear(landmarks, RIGHT_EYE_INDICES, width, height)
        raw_avg = 0.5 * (raw_left + raw_right)
        raw_mar = compute_mar(landmarks, width, height)

        smooth_left = self._left_ear_ema.update(raw_left, dt)
        smooth_right = self._right_ear_ema.update(raw_right, dt)
        smooth_ear = self._avg_ear_ema.update(raw_avg, dt)
        smooth_mar = self._mar_ema.update(raw_mar, dt)

        cal_progress = self._update_calibration(raw_avg, timestamp)

        self._update_eye_state(smooth_left, smooth_right, smooth_ear, timestamp, dt)
        self._update_mouth_state(smooth_mar, raw_mar, timestamp, dt)

        perclos_pct = self._compute_perclos(timestamp, dt, self._eyes_closed)
        blinks_per_min = self._compute_blink_rate(timestamp)

        if not self._drowsy and not self._yawning:
            recovery = self.cfg.fatigue_recovery_per_sec * dt
            if perclos_pct > 25.0:
                recovery *= 0.35
            self._fatigue_score = max(0.0, self._fatigue_score - recovery)

        self._fatigue_score = max(0.0, min(100.0, self._fatigue_score))

        return AnalysisSnapshot(
            face_detected=True,
            face_grace_active=False,
            left_ear=smooth_left,
            right_ear=smooth_right,
            ear=smooth_ear,
            raw_ear=raw_avg,
            mar=smooth_mar,
            raw_mar=raw_mar,
            eye_closed=self._eyes_closed,
            eye_closed_sec=self._eye_closed_elapsed,
            drowsy=self._drowsy,
            yawning=self._yawning,
            alarm_active=self._drowsy,
            fatigue_score=self._fatigue_score,
            status=self._status_from_fatigue(),
            total_blinks=self._total_blinks,
            blinks_per_min=blinks_per_min,
            total_yawns=self._total_yawns,
            perclos_pct=perclos_pct,
            active_ear_threshold=self.active_ear_threshold,
            calibrating=self._calibrating,
            calibration_progress=cal_progress,
        )

    def _handle_missing_face(self, timestamp: float, dt: float) -> AnalysisSnapshot:
        in_grace = (
            self._last_face_ts is not None
            and (timestamp - self._last_face_ts) <= self.cfg.face_lost_grace_sec
        )

        if in_grace:
            return AnalysisSnapshot(
                face_detected=False,
                face_grace_active=True,
                left_ear=self._left_ear_ema.value or 0.0,
                right_ear=self._right_ear_ema.value or 0.0,
                ear=self._avg_ear_ema.value or 0.0,
                raw_ear=0.0,
                mar=self._mar_ema.value or 0.0,
                raw_mar=0.0,
                eye_closed=self._eyes_closed,
                eye_closed_sec=self._eye_closed_elapsed,
                drowsy=self._drowsy,
                yawning=self._yawning,
                alarm_active=self._drowsy,
                fatigue_score=self._fatigue_score,
                status="Holding" if self._drowsy else self._status_from_fatigue(),
                total_blinks=self._total_blinks,
                blinks_per_min=self._compute_blink_rate(timestamp),
                total_yawns=self._total_yawns,
                perclos_pct=self._compute_perclos(timestamp, 0.0, False),
                active_ear_threshold=self.active_ear_threshold,
                calibrating=self._calibrating,
                calibration_progress=0.0,
            )

        self._reset_smoothers()
        self._eyes_closed = False
        self._eye_closed_elapsed = 0.0
        self._drowsy = False
        self._drowsy_event_counted = False
        self._reset_mouth_state()
        self._fatigue_score = max(
            0.0,
            self._fatigue_score - (0.5 * self.cfg.fatigue_recovery_per_sec * dt),
        )

        return AnalysisSnapshot(
            face_detected=False,
            face_grace_active=False,
            left_ear=0.0,
            right_ear=0.0,
            ear=0.0,
            raw_ear=0.0,
            mar=0.0,
            raw_mar=0.0,
            eye_closed=False,
            eye_closed_sec=0.0,
            drowsy=False,
            yawning=False,
            alarm_active=False,
            fatigue_score=self._fatigue_score,
            status="No Face",
            total_blinks=self._total_blinks,
            blinks_per_min=self._compute_blink_rate(timestamp),
            total_yawns=self._total_yawns,
            perclos_pct=self._compute_perclos(timestamp, 0.0, False),
            active_ear_threshold=self.active_ear_threshold,
            calibrating=self._calibrating,
            calibration_progress=0.0,
        )

    def _update_eye_state(
        self,
        smooth_left: float,
        smooth_right: float,
        smooth_ear: float,
        timestamp: float,
        dt: float,
    ) -> None:
        close_thresh = self.active_ear_threshold
        open_thresh = close_thresh + self.cfg.ear_hysteresis
        max_eye = max(smooth_left, smooth_right)

        both_closed_ok = (not self.cfg.require_both_eyes_closed) or (
            max_eye < (close_thresh + self.cfg.wink_open_eye_margin)
        )

        if not self._eyes_closed:
            if smooth_ear < close_thresh and both_closed_ok:
                self._eyes_closed = True
                self._eye_closed_elapsed = dt
        else:
            still_both_ok = (not self.cfg.require_both_eyes_closed) or (
                max_eye < (open_thresh + self.cfg.wink_open_eye_margin)
            )
            if smooth_ear >= open_thresh or not still_both_ok:
                # Eyes reopened: classify normal blink vs drowsiness closure.
                if (
                    self.cfg.blink_min_duration_sec
                    <= self._eye_closed_elapsed
                    <= self.cfg.blink_max_duration_sec
                ):
                    self._total_blinks += 1
                    self._blink_timestamps.append(timestamp)

                self._eyes_closed = False
                self._eye_closed_elapsed = 0.0
                self._drowsy = False
                self._drowsy_event_counted = False
                return
            self._eye_closed_elapsed += dt

        if self._eyes_closed and self._eye_closed_elapsed >= self.cfg.eye_closed_duration_sec:
            self._drowsy = True
            if not self._drowsy_event_counted:
                self._fatigue_score = min(100.0, self._fatigue_score + self.cfg.drowsy_fatigue_points)
                self._drowsy_event_counted = True
            else:
                self._fatigue_score = min(
                    100.0,
                    self._fatigue_score + self.cfg.drowsy_sustain_points_per_sec * dt,
                )

    def _update_mouth_state(
        self,
        smooth_mar: float,
        raw_mar: float,
        timestamp: float,
        dt: float,
    ) -> None:
        if not self._mouth_open:
            if smooth_mar >= self.cfg.mar_threshold:
                self._mouth_open = True
                self._mouth_open_elapsed = dt
                self._mouth_peak_mar = smooth_mar
                self._yawn_raw_history.clear()
                self._yawn_raw_history.append((timestamp, raw_mar))
                self._yawning = False
                self._yawn_event_counted = False
            return

        if smooth_mar < self.cfg.mar_release_threshold:
            self._reset_mouth_state()
            return

        self._mouth_open_elapsed += dt
        self._mouth_peak_mar = max(self._mouth_peak_mar, smooth_mar)
        self._yawn_raw_history.append((timestamp, raw_mar))

        if (
            self._mouth_open_elapsed >= self.cfg.yawn_duration_sec
            and self._mouth_peak_mar >= self.cfg.mar_threshold
            and not self._is_talking_pattern(timestamp)
        ):
            self._yawning = True
            if (
                not self._yawn_event_counted
                and (timestamp - self._last_yawn_counted_ts) >= self.cfg.yawn_cooldown_sec
            ):
                self._total_yawns += 1
                self._fatigue_score = min(100.0, self._fatigue_score + self.cfg.yawn_fatigue_points)
                self._yawn_event_counted = True
                self._last_yawn_counted_ts = timestamp
