"""SleepGuardAI - Real-Time Driver Drowsiness Detection Entry Point."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from sleepguard.app import SleepGuardApp
from sleepguard.config import SleepGuardConfig


def _parse_source(raw: str) -> int | str:
    return int(raw) if raw.isdigit() else raw


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SleepGuardAI - Real-time driver drowsiness detection system",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON config file path",
    )
    parser.add_argument(
        "--save-config",
        type=Path,
        default=None,
        help="Save effective configuration to JSON file and exit",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default=None,
        help="Camera index (e.g. 0) or video file path",
    )
    parser.add_argument(
        "--ear-threshold",
        type=float,
        default=None,
        help="Eye Aspect Ratio threshold (baseline default: 0.23)",
    )
    parser.add_argument(
        "--eye-closed-sec",
        type=float,
        default=None,
        help="Prolonged eye closure alert duration in seconds (default: 0.67)",
    )
    parser.add_argument(
        "--mar-threshold",
        type=float,
        default=None,
        help="Mouth Aspect Ratio threshold for yawning (default: 0.50)",
    )
    parser.add_argument(
        "--yawn-sec",
        type=float,
        default=None,
        help="Sustained mouth opening duration in seconds for yawn detection (default: 1.20)",
    )
    parser.add_argument(
        "--process-width",
        type=int,
        default=None,
        help="Target frame width for MediaPipe inference (default: 480)",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=None,
        help="Maximum faces tracked for primary driver locking (default: 2)",
    )
    parser.add_argument(
        "--no-lighting-adapt",
        action="store_true",
        help="Disable adaptive low-light / glare normalization",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal frame mirroring",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run baseline open-eye EAR calibration at startup",
    )
    parser.add_argument(
        "--mute",
        action="store_true",
        help="Start with audio alarm muted",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without GUI window or audio mixer (useful for testing/logging)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = SleepGuardConfig.from_json(args.config) if args.config else SleepGuardConfig()

    if args.camera is not None:
        cfg.camera_source = _parse_source(args.camera)
    if args.ear_threshold is not None:
        cfg.ear_threshold = args.ear_threshold
    if args.eye_closed_sec is not None:
        cfg.eye_closed_duration_sec = args.eye_closed_sec
    if args.mar_threshold is not None:
        cfg.mar_threshold = args.mar_threshold
    if args.yawn_sec is not None:
        cfg.yawn_duration_sec = args.yawn_sec
    if args.process_width is not None:
        cfg.process_width = args.process_width
    if args.max_faces is not None:
        cfg.max_num_faces = args.max_faces
    if args.no_lighting_adapt:
        cfg.enable_adaptive_lighting = False
    if args.no_mirror:
        cfg.mirror_frame = False
    if args.mute:
        cfg.muted = True
    if args.headless:
        cfg.headless = True

    cfg.validate()

    if args.save_config is not None:
        cfg.to_json(args.save_config)
        print(f"Configuration saved to {args.save_config}")
        return 0

    app = SleepGuardApp(config=cfg, calibrate_on_start=args.calibrate)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
