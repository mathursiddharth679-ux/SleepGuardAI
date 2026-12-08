"""Comprehensive unit and integration tests for SleepGuardAI."""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from sleepguard.alarm import AlarmManager
from sleepguard.app import SleepGuardApp
from sleepguard.camera import ThreadedCamera
from sleepguard.config import SleepGuardConfig
from sleepguard.face_tracker import FaceMeshProcessor, PrimaryFaceSelector
from sleepguard.lighting import AdaptiveLightingProcessor
from sleepguard.metrics import (
    DrowsinessAnalyzer,
    LEFT_EYE_INDICES,
    MOUTH_HORIZONTAL_PAIR,
    MOUTH_VERTICAL_PAIRS,
    RIGHT_EYE_INDICES,
    compute_ear,
    compute_mar,
)
import sleepguard_ai


def _make_blank_landmarks(count: int = 478) -> list[SimpleNamespace]:
    return [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(count)]


def _set_face_oval(
    lms: list[SimpleNamespace],
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
) -> None:
    oval = (
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    )
    import math

    for k, idx in enumerate(oval):
        ang = (2.0 * math.pi * k) / len(oval)
        lms[idx].x = cx + half_w * math.cos(ang)
        lms[idx].y = cy + half_h * math.sin(ang)


def _set_eye(
    lms: list[SimpleNamespace],
    indices: tuple[int, ...],
    cx: float,
    cy: float,
    half_w: float,
    ear: float,
) -> None:
    # For EAR = (A + B) / (2 * C) where C = 2 * half_w, set A = B = ear * 2 * half_w.
    half_v = ear * half_w
    p0, p1, p2, p3, p4, p5 = indices
    lms[p0].x, lms[p0].y = cx - half_w, cy
    lms[p3].x, lms[p3].y = cx + half_w, cy
    lms[p1].x, lms[p1].y = cx - 0.35 * half_w, cy - half_v
    lms[p5].x, lms[p5].y = cx - 0.35 * half_w, cy + half_v
    lms[p2].x, lms[p2].y = cx + 0.35 * half_w, cy - half_v
    lms[p4].x, lms[p4].y = cx + 0.35 * half_w, cy + half_v


def _set_mouth(
    lms: list[SimpleNamespace],
    cx: float,
    cy: float,
    half_w: float,
    mar: float,
) -> None:
    half_v = mar * half_w
    left_c, right_c = MOUTH_HORIZONTAL_PAIR
    lms[left_c].x, lms[left_c].y = cx - half_w, cy
    lms[right_c].x, lms[right_c].y = cx + half_w, cy
    offsets = (-0.35, 0.0, 0.35)
    for (top, bot), off in zip(MOUTH_VERTICAL_PAIRS, offsets):
        px = cx + off * half_w
        lms[top].x, lms[top].y = px, cy - half_v
        lms[bot].x, lms[bot].y = px, cy + half_v


def _make_synthetic_face(
    cx: float = 0.5,
    cy: float = 0.5,
    scale: float = 1.0,
    left_ear: float = 0.32,
    right_ear: float = 0.32,
    mar: float = 0.08,
    aspect_w: float = 640.0,
    aspect_h: float = 480.0,
) -> list[SimpleNamespace]:
    lms = _make_blank_landmarks()
    _set_face_oval(lms, cx, cy, 0.14 * scale, 0.22 * scale)
    # Compensate vertical offsets so normalized coordinates match desired pixel EAR/MAR.
    inv_ratio = aspect_w / aspect_h
    eye_w = 0.03 * scale
    _set_eye(lms, LEFT_EYE_INDICES, cx - 0.055 * scale, cy - 0.04 * scale, eye_w, left_ear * inv_ratio)
    _set_eye(lms, RIGHT_EYE_INDICES, cx + 0.055 * scale, cy - 0.04 * scale, eye_w, right_ear * inv_ratio)
    _set_mouth(lms, cx, cy + 0.09 * scale, 0.045 * scale, mar * inv_ratio)
    return lms


class GeometryMetricsTests(unittest.TestCase):
    def test_ear_and_mar_accuracy_and_scale_invariance(self) -> None:
        face_1x = _make_synthetic_face(scale=1.0, left_ear=0.31, right_ear=0.29, mar=0.58)
        face_2x = _make_synthetic_face(scale=1.8, left_ear=0.31, right_ear=0.29, mar=0.58)

        l1 = compute_ear(face_1x, LEFT_EYE_INDICES, 640.0, 480.0)
        r1 = compute_ear(face_1x, RIGHT_EYE_INDICES, 640.0, 480.0)
        m1 = compute_mar(face_1x, 640.0, 480.0)

        l2 = compute_ear(face_2x, LEFT_EYE_INDICES, 640.0, 480.0)
        r2 = compute_ear(face_2x, RIGHT_EYE_INDICES, 640.0, 480.0)
        m2 = compute_mar(face_2x, 640.0, 480.0)

        self.assertAlmostEqual(l1, 0.31, places=4)
        self.assertAlmostEqual(r1, 0.29, places=4)
        self.assertAlmostEqual(m1, 0.58, places=4)
        self.assertAlmostEqual(l1, l2, places=4)
        self.assertAlmostEqual(r1, r2, places=4)
        self.assertAlmostEqual(m1, m2, places=4)


class EyeAndYawnAnalyzerTests(unittest.TestCase):
    def test_normal_blink_ignored_while_prolonged_closure_triggers_fps_independently(self) -> None:
        for fps in (15, 60):
            cfg = SleepGuardConfig(ear_threshold=0.23, eye_closed_duration_sec=0.67)
            analyzer = DrowsinessAnalyzer(cfg)
            dt = 1.0 / fps
            t = 0.0

            # Warm up open eyes
            for _ in range(fps):
                snap = analyzer.update(_make_synthetic_face(left_ear=0.33, right_ear=0.33), 640, 480, t)
                self.assertFalse(snap.drowsy)
                t += dt

            # Normal blink (~0.20s): should NOT trigger drowsiness, SHOULD count 1 blink
            blink_steps = max(2, round(0.20 * fps))
            for _ in range(blink_steps):
                snap = analyzer.update(_make_synthetic_face(left_ear=0.14, right_ear=0.14), 640, 480, t)
                self.assertFalse(snap.drowsy)
                t += dt
            snap = analyzer.update(_make_synthetic_face(left_ear=0.33, right_ear=0.33), 640, 480, t)
            # Re-open over a couple frames for EMA recovery
            for _ in range(max(2, round(0.15 * fps))):
                t += dt
                snap = analyzer.update(_make_synthetic_face(left_ear=0.33, right_ear=0.33), 640, 480, t)

            self.assertEqual(snap.total_blinks, 1, f"failed blink count at {fps} fps")
            self.assertFalse(snap.drowsy)

            # Prolonged closure (~0.90s): MUST trigger drowsiness & alarm at both 15 and 60 FPS
            drowsy_seen = False
            for _ in range(round(0.95 * fps)):
                t += dt
                snap = analyzer.update(_make_synthetic_face(left_ear=0.14, right_ear=0.14), 640, 480, t)
                if snap.drowsy:
                    drowsy_seen = True
            self.assertTrue(drowsy_seen, f"prolonged closure missed at {fps} fps")
            self.assertTrue(snap.alarm_active)
            self.assertGreaterEqual(snap.fatigue_score, 20.0)

            # Eyes reopen -> alarm stops immediately and fatigue decays gradually
            for _ in range(round(0.30 * fps)):
                t += dt
                snap = analyzer.update(_make_synthetic_face(left_ear=0.34, right_ear=0.34), 640, 480, t)
            self.assertFalse(snap.alarm_active)
            self.assertGreater(snap.fatigue_score, 15.0)

    def test_wink_does_not_trigger_drowsiness(self) -> None:
        cfg = SleepGuardConfig(require_both_eyes_closed=True)
        analyzer = DrowsinessAnalyzer(cfg)
        t = 0.0
        for _ in range(10):
            analyzer.update(_make_synthetic_face(left_ear=0.32, right_ear=0.32), 640, 480, t)
            t += 1 / 30.0
        for _ in range(40):
            snap = analyzer.update(_make_synthetic_face(left_ear=0.10, right_ear=0.33), 640, 480, t)
            t += 1 / 30.0
        self.assertFalse(snap.drowsy)
        self.assertFalse(snap.alarm_active)

    def test_talking_rejected_and_prolonged_yawn_detected(self) -> None:
        cfg = SleepGuardConfig(mar_threshold=0.50, mar_release_threshold=0.40, yawn_duration_sec=1.2)
        analyzer = DrowsinessAnalyzer(cfg)
        dt = 1 / 30.0
        t = 0.0

        # Simulate 3 seconds of animated talking oscillating between 0.14 and 0.56
        for i in range(90):
            mar = 0.56 if (i % 8) < 3 else 0.14
            snap = analyzer.update(_make_synthetic_face(mar=mar), 640, 480, t)
            self.assertFalse(snap.yawning, f"false yawn on talking frame {i}")
            t += dt
        self.assertEqual(snap.total_yawns, 0)

        # Simulate genuine sustained yawn (MAR = 0.65 for 1.5s)
        yawn_seen = False
        for _ in range(45):
            snap = analyzer.update(_make_synthetic_face(mar=0.65), 640, 480, t)
            if snap.yawning:
                yawn_seen = True
            t += dt

        self.assertTrue(yawn_seen)
        self.assertEqual(snap.total_yawns, 1)
        self.assertGreaterEqual(snap.fatigue_score, 8.0)

    def test_rapid_talking_transitioning_to_genuine_yawn(self) -> None:
        cfg = SleepGuardConfig(mar_threshold=0.50, mar_release_threshold=0.40, yawn_duration_sec=1.2)
        analyzer = DrowsinessAnalyzer(cfg)
        dt = 1 / 30.0
        t = 0.0

        # Rapid syllable oscillation hovering near release threshold (0.26 <-> 0.54)
        for i in range(60):
            mar = 0.54 if (i % 4) < 2 else 0.26
            snap = analyzer.update(_make_synthetic_face(mar=mar), 640, 480, t)
            self.assertFalse(snap.yawning, f"false yawn during rapid talking frame {i}")
            t += dt

        # Transition smoothly into a genuine sustained yawn
        yawn_seen = False
        for _ in range(45):
            snap = analyzer.update(_make_synthetic_face(mar=0.64), 640, 480, t)
            if snap.yawning:
                yawn_seen = True
            t += dt
        self.assertTrue(yawn_seen)
        self.assertEqual(snap.total_yawns, 1)

    def test_temporary_face_loss_grace_and_recovery(self) -> None:
        cfg = SleepGuardConfig(face_lost_grace_sec=0.5, eye_closed_duration_sec=0.4)
        analyzer = DrowsinessAnalyzer(cfg)
        dt = 0.05
        t = 0.0

        for _ in range(5):
            analyzer.update(_make_synthetic_face(left_ear=0.32, right_ear=0.32), 640, 480, t)
            t += dt
        for _ in range(10):
            snap = analyzer.update(_make_synthetic_face(left_ear=0.13, right_ear=0.13), 640, 480, t)
            t += dt
        self.assertTrue(snap.drowsy)

        # Brief dropout (0.2s < 0.5s grace): alarm stays held
        for _ in range(4):
            snap = analyzer.update(None, 640, 480, t)
            t += dt
        self.assertFalse(snap.face_detected)
        self.assertTrue(snap.face_grace_active)
        self.assertTrue(snap.alarm_active)

        # Prolonged dropout (> 0.5s grace): cleanly resets to No Face and silences alarm
        for _ in range(10):
            snap = analyzer.update(None, 640, 480, t)
            t += dt
        self.assertEqual(snap.status, "No Face")
        self.assertFalse(snap.face_grace_active)
        self.assertFalse(snap.alarm_active)

    def test_calibration_adapts_ear_threshold(self) -> None:
        cfg = SleepGuardConfig(ear_threshold=0.23, calibration_duration_sec=0.5, calibration_ear_ratio=0.75)
        analyzer = DrowsinessAnalyzer(cfg)
        analyzer.start_calibration(timestamp=0.0)
        t = 0.0
        for _ in range(20):
            snap = analyzer.update(_make_synthetic_face(left_ear=0.34, right_ear=0.34), 640, 480, t)
            t += 0.04
        self.assertFalse(snap.calibrating)
        self.assertAlmostEqual(snap.active_ear_threshold, 0.255, places=2)


class PrimaryFaceAndLightingTests(unittest.TestCase):
    def test_primary_face_selector_locks_onto_driver_when_passenger_appears(self) -> None:
        selector = PrimaryFaceSelector(track_memory_sec=1.5)
        driver = _make_synthetic_face(cx=0.45, cy=0.50, scale=1.0)
        passenger = _make_synthetic_face(cx=0.82, cy=0.52, scale=0.85)

        idx, bboxes = selector.select([driver], timestamp=0.0)
        self.assertEqual(idx, 0)
        self.assertEqual(len(bboxes), 1)

        # Passenger enters in slot 0 and grows slightly larger; driver is in slot 1!
        bigger_passenger = _make_synthetic_face(cx=0.82, cy=0.52, scale=1.15)
        driver_moved = _make_synthetic_face(cx=0.47, cy=0.51, scale=0.98)
        idx, _ = selector.select([bigger_passenger, driver_moved], timestamp=0.04)
        self.assertEqual(idx, 1)

    def test_adaptive_lighting_conditional_activation(self) -> None:
        proc = AdaptiveLightingProcessor(enabled=True)

        normal_img = np.full((240, 320, 3), 130, dtype=np.uint8)
        normal_img[:120] = 175
        normal_img[120:] = 90
        rgb_norm, mode_norm = proc.to_inference_rgb(normal_img)
        self.assertEqual(mode_norm, "Normal")
        self.assertEqual(rgb_norm.shape, normal_img.shape)

        dark_img = np.full((240, 320, 3), 20, dtype=np.uint8)
        dark_img[:120] = 40
        rgb_dark, mode_dark = proc.to_inference_rgb(dark_img)
        self.assertEqual(mode_dark, "Low-Light Boost")
        self.assertGreater(float(np.mean(rgb_dark)), float(np.mean(dark_img)) + 20.0)

        glare_img = np.full((240, 320, 3), 235, dtype=np.uint8)
        rgb_glare, mode_glare = proc.to_inference_rgb(glare_img)
        self.assertEqual(mode_glare, "Glare Balance")
        self.assertLess(float(np.mean(rgb_glare)), float(np.mean(glare_img)))

    def test_face_mesh_processor_resizes_and_sets_readonly_input(self) -> None:
        observed: list[tuple[tuple[int, ...], bool]] = []

        class _StubMesh:
            def process(self, rgb: np.ndarray) -> SimpleNamespace:
                observed.append((rgb.shape, bool(rgb.flags.writeable)))
                return SimpleNamespace(multi_face_landmarks=[])

            def close(self) -> None:
                pass

        processor = FaceMeshProcessor(process_width=320, face_mesh=_StubMesh())
        big_frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
        res = processor.process(big_frame, timestamp=1.0)
        processor.close()

        self.assertEqual(res.face_count, 0)
        self.assertEqual(observed[0][0], (180, 320, 3))
        self.assertFalse(observed[0][1])


class CameraAlarmAndAppIntegrationTests(unittest.TestCase):
    def test_threaded_camera_avoids_duplicate_frames_and_cleans_up(self) -> None:
        class _FakeCap:
            def __init__(self, *_args, **_kwargs) -> None:
                self._opened = True
                self._count = 0

            def isOpened(self) -> bool:
                return self._opened

            def set(self, *_args) -> bool:
                return True

            def read(self) -> tuple[bool, np.ndarray]:
                import time

                time.sleep(0.015)
                self._count += 1
                frame = np.full((480, 640, 3), self._count % 255, dtype=np.uint8)
                return True, frame

            def release(self) -> None:
                self._opened = False

        with ThreadedCamera(source=0, capture_factory=_FakeCap) as cam:
            first = cam.read_fresh(last_frame_id=0, timeout_sec=0.5)
            self.assertIsNotNone(first)
            assert first is not None
            # Immediately requesting with same frame_id and tiny timeout returns None (no duplicate)
            dup = cam.read_fresh(last_frame_id=first.frame_id, timeout_sec=0.001)
            self.assertIsNone(dup)
            second = cam.read_fresh(last_frame_id=first.frame_id, timeout_sec=0.5)
            self.assertIsNotNone(second)
            assert second is not None
            self.assertGreater(second.frame_id, first.frame_id)
        self.assertFalse(cam.is_opened)

    def test_alarm_manager_silent_and_muted_lifecycle(self) -> None:
        with AlarmManager(alarm_file="nonexistent_alarm.wav", enable_audio=False) as mgr:
            self.assertFalse(mgr.is_active)
            mgr.set_alarm(True)
            self.assertTrue(mgr.is_active)
            self.assertTrue(mgr.toggle_mute())
            self.assertFalse(mgr.is_active)
            mgr.set_alarm(True)
            self.assertFalse(mgr.is_active)  # stays silent while muted
            self.assertFalse(mgr.toggle_mute())
            mgr.set_alarm(True)
            self.assertTrue(mgr.is_active)
            mgr.stop()
            self.assertFalse(mgr.is_active)

    def test_config_roundtrip_and_cli_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "sg_config.json"
            rc = sleepguard_ai.main(["--ear-threshold", "0.21", "--save-config", str(cfg_path)])
            self.assertEqual(rc, 0)
            loaded = SleepGuardConfig.from_json(cfg_path)
            self.assertEqual(loaded.ear_threshold, 0.21)

    def test_end_to_end_headless_app_pipeline(self) -> None:
        frames_sequence = [
            _make_synthetic_face(left_ear=0.33, right_ear=0.33, mar=0.08)
            for _ in range(5)
        ] + [
            _make_synthetic_face(left_ear=0.12, right_ear=0.12, mar=0.08)
            for _ in range(15)
        ]

        class _SeqMesh:
            def __init__(self) -> None:
                self.idx = 0
                self.closed = False

            def process(self, _rgb: np.ndarray) -> SimpleNamespace:
                lm = frames_sequence[min(self.idx, len(frames_sequence) - 1)]
                self.idx += 1
                return SimpleNamespace(multi_face_landmarks=[SimpleNamespace(landmark=lm)])

            def close(self) -> None:
                self.closed = True

        cfg = SleepGuardConfig(headless=True, eye_closed_duration_sec=0.4)
        mesh = _SeqMesh()
        face_proc = FaceMeshProcessor(process_width=320, face_mesh=mesh)
        alarm = AlarmManager(enable_audio=False)
        app = SleepGuardApp(config=cfg, face_processor=face_proc, alarm_manager=alarm)

        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        t = 0.0
        last_outcome = None
        for _ in range(len(frames_sequence)):
            last_outcome = app.process_frame(frame, timestamp=t, draw_hud=True)
            t += 0.05

        self.assertIsNotNone(last_outcome)
        assert last_outcome is not None
        self.assertTrue(last_outcome.snapshot.drowsy)
        self.assertTrue(alarm.is_active)
        app.close()
        self.assertFalse(alarm.is_active)


if __name__ == "__main__":
    unittest.main()
