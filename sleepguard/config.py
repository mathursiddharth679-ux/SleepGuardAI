"""Configuration definitions and persistence helpers for SleepGuardAI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class SleepGuardConfig:
    """Runtime configuration for SleepGuardAI detection and UI.

    Baseline defaults preserve compatibility with the original thresholds
    (EAR 0.23, ~20 frames at 30 FPS -> 0.67 s) while adding time-based
    duration tracking, scale-invariant MAR, and performance controls.
    """

    # Camera & capture
    camera_source: int | str = 0
    capture_width: int = 640
    capture_height: int = 480
    capture_fps: int = 30
    mirror_frame: bool = True
    process_width: int = 480

    # MediaPipe Face Mesh
    max_num_faces: int = 2
    refine_landmarks: bool = True
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    face_lost_grace_sec: float = 0.75

    # Adaptive lighting
    enable_adaptive_lighting: bool = True
    low_light_luma_threshold: float = 85.0
    high_light_luma_threshold: float = 195.0
    low_contrast_std_threshold: float = 35.0
    clahe_clip_limit: float = 2.0

    # Eye detection (EAR)
    ear_threshold: float = 0.23
    ear_hysteresis: float = 0.015
    ear_smoothing_tau_sec: float = 0.055
    eye_closed_duration_sec: float = 0.67
    blink_min_duration_sec: float = 0.05
    blink_max_duration_sec: float = 0.45
    require_both_eyes_closed: bool = True
    wink_open_eye_margin: float = 0.06
    calibration_duration_sec: float = 2.5
    calibration_ear_ratio: float = 0.75

    # Yawn detection (MAR)
    mar_threshold: float = 0.50
    mar_release_threshold: float = 0.40
    mar_smoothing_tau_sec: float = 0.08
    yawn_duration_sec: float = 1.20
    yawn_cooldown_sec: float = 3.0
    talking_max_low_ratio: float = 0.15
    talking_low_mar_cutoff: float = 0.30
    talking_max_oscillations: int = 2

    # Fatigue scoring & PERCLOS
    perclos_window_sec: float = 30.0
    yawn_fatigue_points: float = 10.0
    drowsy_fatigue_points: float = 20.0
    drowsy_sustain_points_per_sec: float = 10.0
    fatigue_recovery_per_sec: float = 2.0
    sleepy_score_threshold: float = 20.0
    fatigued_score_threshold: float = 50.0

    # Alarm & audio
    alarm_file: str = "alarm.wav"
    alarm_volume: float = 0.9
    alarm_loop: bool = True
    muted: bool = False

    # UI & execution
    window_name: str = "SleepGuard AI"
    show_overlay: bool = True
    headless: bool = False

    def validate(self) -> None:
        """Validate configuration invariants."""
        if self.capture_width <= 0 or self.capture_height <= 0:
            raise ValueError("capture_width and capture_height must be positive")
        if self.process_width <= 0:
            raise ValueError("process_width must be positive")
        if self.max_num_faces < 1:
            raise ValueError("max_num_faces must be >= 1")
        if not (0.0 < self.ear_threshold < 0.6):
            raise ValueError("ear_threshold must be in (0.0, 0.6)")
        if self.ear_hysteresis < 0.0:
            raise ValueError("ear_hysteresis must be non-negative")
        if self.eye_closed_duration_sec <= 0.0:
            raise ValueError("eye_closed_duration_sec must be positive")
        if not (0.0 < self.mar_release_threshold <= self.mar_threshold < 2.0):
            raise ValueError("mar thresholds must satisfy 0 < release <= mar < 2.0")
        if self.yawn_duration_sec <= 0.0:
            raise ValueError("yawn_duration_sec must be positive")
        if not (0.0 <= self.alarm_volume <= 1.0):
            raise ValueError("alarm_volume must be in [0.0, 1.0]")

    @classmethod
    def from_json(cls, path: str | Path) -> "SleepGuardConfig":
        """Load configuration from a JSON file, ignoring unknown keys safely."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        cfg = cls(**filtered)
        cfg.validate()
        return cfg

    def to_json(self, path: str | Path) -> None:
        """Persist configuration to a formatted JSON file."""
        self.validate()
        Path(path).write_text(
            json.dumps(asdict(self), indent=2) + "\n",
            encoding="utf-8",
        )
