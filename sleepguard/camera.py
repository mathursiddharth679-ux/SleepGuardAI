"""Non-blocking webcam capture with duplicate-frame avoidance."""

from __future__ import annotations

from dataclasses import dataclass
import sys
import threading
import time
from typing import Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class CapturedFrame:
    """Container for a captured camera frame and its capture metadata."""

    frame_id: int
    timestamp: float
    frame: np.ndarray


class ThreadedCamera:
    """Captures frames asynchronously and serves only fresh frames.

    For live camera indices (int), a daemon reader thread keeps only the single
    newest frame so processing latency never builds up a driver buffer backlog
    and main-loop waits use Condition.wait_for instead of spinning CPU or
    reprocessing duplicate frames.

    For video file paths (str), frames are read sequentially on demand so no
    frames are skipped faster than processing.
    """

    def __init__(
        self,
        source: int | str = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        max_consecutive_failures: int = 30,
        capture_factory: Callable[..., cv2.VideoCapture] | None = None,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.max_consecutive_failures = max_consecutive_failures
        self._capture_factory = capture_factory or cv2.VideoCapture
        self._is_live = isinstance(source, int)

        self._cap: cv2.VideoCapture | None = None
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._running = False
        self._stopped_reason: str | None = None

        self._frame_id = 0
        self._latest: CapturedFrame | None = None
        self._capture_fps = 0.0

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def capture_fps(self) -> float:
        return self._capture_fps

    @property
    def stop_reason(self) -> str | None:
        return self._stopped_reason

    def _open_capture(self) -> cv2.VideoCapture:
        if self._is_live and sys.platform.startswith("win") and self._capture_factory is cv2.VideoCapture:
            # DirectShow opens ~5x faster than Media Foundation on Windows.
            cap = self._capture_factory(self.source, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()

        cap = self._capture_factory(self.source)
        return cap

    def start(self) -> "ThreadedCamera":
        """Open the video source and start background capture for live cameras."""
        if self._running:
            return self

        cap = self._open_capture()
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open video source: {self.source!r}")

        if self._is_live:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
            cap.set(cv2.CAP_PROP_FPS, float(self.fps))

        self._cap = cap
        self._running = True
        self._stopped_reason = None

        if self._is_live:
            self._thread = threading.Thread(
                target=self._reader_loop,
                name="SleepGuardCameraReader",
                daemon=True,
            )
            self._thread.start()

        return self

    def _reader_loop(self) -> None:
        failures = 0
        last_ts = time.perf_counter()

        while self._running and self._cap is not None:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                failures += 1
                if failures >= self.max_consecutive_failures:
                    with self._cond:
                        self._stopped_reason = "Camera disconnected or stopped returning frames"
                        self._running = False
                        self._cond.notify_all()
                    break
                time.sleep(0.01)
                continue

            failures = 0
            now = time.perf_counter()
            dt = now - last_ts
            if dt > 0:
                inst_fps = 1.0 / dt
                self._capture_fps = (
                    inst_fps if self._capture_fps == 0.0 else 0.85 * self._capture_fps + 0.15 * inst_fps
                )
            last_ts = now

            with self._cond:
                self._frame_id += 1
                self._latest = CapturedFrame(
                    frame_id=self._frame_id,
                    timestamp=now,
                    frame=frame,
                )
                self._cond.notify_all()

    def read_fresh(self, last_frame_id: int = 0, timeout_sec: float = 0.05) -> CapturedFrame | None:
        """Return a frame strictly newer than last_frame_id, or None on timeout/stop."""
        if not self._running or self._cap is None:
            return None

        if not self._is_live:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                self._stopped_reason = "End of video stream"
                self._running = False
                return None
            now = time.perf_counter()
            self._frame_id += 1
            return CapturedFrame(frame_id=self._frame_id, timestamp=now, frame=frame)

        with self._cond:
            if self._frame_id <= last_frame_id and self._running:
                self._cond.wait(timeout=timeout_sec)

            if self._latest is None or self._latest.frame_id <= last_frame_id:
                return None

            return self._latest

    def release(self) -> None:
        """Stop capture thread and release VideoCapture resources."""
        with self._cond:
            self._running = False
            self._cond.notify_all()

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "ThreadedCamera":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
