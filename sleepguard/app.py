"""Main application orchestrator for SleepGuardAI."""

from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np

from sleepguard.alarm import AlarmManager
from sleepguard.camera import ThreadedCamera
from sleepguard.config import SleepGuardConfig
from sleepguard.face_tracker import FaceMeshProcessor, FaceTrackingResult
from sleepguard.hud import HUDRenderer
from sleepguard.lighting import AdaptiveLightingProcessor
from sleepguard.metrics import AnalysisSnapshot, DrowsinessAnalyzer


@dataclass(frozen=True)
class FrameOutcome:
    """Result returned for each processed frame."""

    frame: np.ndarray
    tracking: FaceTrackingResult
    snapshot: AnalysisSnapshot
    fps: float


class SleepGuardApp:
    """Coordinates capture, face tracking, drowsiness analysis, alarm, and HUD."""

    def __init__(
        self,
        config: SleepGuardConfig | None = None,
        camera: ThreadedCamera | None = None,
        face_processor: FaceMeshProcessor | None = None,
        alarm_manager: AlarmManager | None = None,
        hud_renderer: HUDRenderer | None = None,
        calibrate_on_start: bool = False,
    ) -> None:
        self.cfg = config or SleepGuardConfig()
        self.cfg.validate()

        self.camera = camera or ThreadedCamera(
            source=self.cfg.camera_source,
            width=self.cfg.capture_width,
            height=self.cfg.capture_height,
            fps=self.cfg.capture_fps,
        )

        lighting = AdaptiveLightingProcessor(
            enabled=self.cfg.enable_adaptive_lighting,
            low_luma_threshold=self.cfg.low_light_luma_threshold,
            high_luma_threshold=self.cfg.high_light_luma_threshold,
            low_contrast_std=self.cfg.low_contrast_std_threshold,
            clahe_clip_limit=self.cfg.clahe_clip_limit,
        )

        self.face_processor = face_processor or FaceMeshProcessor(
            process_width=self.cfg.process_width,
            max_num_faces=self.cfg.max_num_faces,
            refine_landmarks=self.cfg.refine_landmarks,
            min_detection_confidence=self.cfg.min_detection_confidence,
            min_tracking_confidence=self.cfg.min_tracking_confidence,
            lighting_processor=lighting,
        )

        self.analyzer = DrowsinessAnalyzer(self.cfg)
        if calibrate_on_start:
            self.analyzer.start_calibration()

        self.alarm = alarm_manager or AlarmManager(
            alarm_file=self.cfg.alarm_file,
            volume=self.cfg.alarm_volume,
            loop=self.cfg.alarm_loop,
            muted=self.cfg.muted,
            enable_audio=not self.cfg.headless,
        )
        self.hud = hud_renderer or HUDRenderer()
        self.show_overlay = self.cfg.show_overlay

        self._last_proc_ts: float | None = None
        self._fps_ema: float = 0.0

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float | None = None,
        draw_hud: bool | None = None,
    ) -> FrameOutcome:
        """Process a single BGR frame through tracking, analysis, alarm, and HUD."""
        now = time.perf_counter() if timestamp is None else timestamp
        if self._last_proc_ts is not None:
            dt = now - self._last_proc_ts
            if dt > 0:
                inst = 1.0 / dt
                self._fps_ema = inst if self._fps_ema == 0.0 else 0.85 * self._fps_ema + 0.15 * inst
        self._last_proc_ts = now

        work_frame = cv2.flip(frame, 1) if self.cfg.mirror_frame else frame

        tracking = self.face_processor.process(work_frame, now)
        h, w = work_frame.shape[:2]
        snapshot = self.analyzer.update(tracking.primary_landmarks, float(w), float(h), now)

        self.alarm.set_alarm(snapshot.alarm_active)

        should_draw = (not self.cfg.headless) if draw_hud is None else draw_hud
        if should_draw:
            if work_frame is frame:
                work_frame = frame.copy()
            self.hud.render(
                work_frame,
                snapshot=snapshot,
                tracking=tracking,
                fps=self._fps_ema,
                muted=self.alarm.is_muted,
                show_overlay=self.show_overlay,
            )

        return FrameOutcome(
            frame=work_frame,
            tracking=tracking,
            snapshot=snapshot,
            fps=self._fps_ema,
        )

    def _handle_key(self, key: int, now: float) -> bool:
        """Handle keyboard shortcuts; return False when application should exit."""
        if key == 27:  # ESC
            return False
        if key in (ord("m"), ord("M")):
            self.alarm.toggle_mute()
        elif key in (ord("c"), ord("C")):
            self.analyzer.start_calibration(now)
        elif key in (ord("d"), ord("D")):
            self.show_overlay = not self.show_overlay
        elif key in (ord("r"), ord("R")):
            self.analyzer.reset()
            self.alarm.stop()
        return True

    def run(self, max_frames: int | None = None) -> None:
        """Start camera capture and run the real-time monitoring loop."""
        print("SleepGuard AI Started (press ESC to exit)", flush=True)
        last_frame_id = 0
        processed_count = 0

        try:
            self.camera.start()
            if not self.cfg.headless:
                cv2.namedWindow(self.cfg.window_name, cv2.WINDOW_NORMAL)

            while max_frames is None or processed_count < max_frames:
                captured = self.camera.read_fresh(last_frame_id=last_frame_id, timeout_sec=0.05)
                if captured is None:
                    if self.camera.stop_reason is not None:
                        print(f"Stopping: {self.camera.stop_reason}")
                        break
                    if not self.cfg.headless:
                        key = cv2.waitKey(1) & 0xFF
                        if not self._handle_key(key, time.perf_counter()):
                            break
                        if cv2.getWindowProperty(self.cfg.window_name, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    continue

                last_frame_id = captured.frame_id
                outcome = self.process_frame(captured.frame, timestamp=captured.timestamp)
                processed_count += 1

                if not self.cfg.headless:
                    cv2.imshow(self.cfg.window_name, outcome.frame)
                    key = cv2.waitKey(1) & 0xFF
                    if not self._handle_key(key, captured.timestamp):
                        break
                    if cv2.getWindowProperty(self.cfg.window_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
        except KeyboardInterrupt:
            print("Interrupted by user.")
        finally:
            self.close()

    def close(self) -> None:
        """Release camera, MediaPipe graph, audio mixer, and OpenCV windows."""
        self.alarm.shutdown()
        self.camera.release()
        self.face_processor.close()
        if not self.cfg.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
