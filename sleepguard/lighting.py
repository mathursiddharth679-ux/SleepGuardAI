"""Adaptive lighting preprocessing for robust MediaPipe inference."""

from __future__ import annotations

import cv2
import numpy as np


class AdaptiveLightingProcessor:
    """Produces an inference-ready RGB image, adapting only when lighting is poor.

    Well-lit, normal-contrast frames skip enhancement completely and take a
    single BGR->RGB conversion, keeping CPU overhead minimal.
    """

    def __init__(
        self,
        enabled: bool = True,
        low_luma_threshold: float = 85.0,
        high_luma_threshold: float = 195.0,
        low_contrast_std: float = 35.0,
        clahe_clip_limit: float = 2.0,
    ) -> None:
        self.enabled = enabled
        self.low_luma_threshold = low_luma_threshold
        self.high_luma_threshold = high_luma_threshold
        self.low_contrast_std = low_contrast_std
        self._clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))
        self._brighten_lut = self._build_gamma_lut(gamma=0.65)
        self._darken_lut = self._build_gamma_lut(gamma=1.35)

    @staticmethod
    def _build_gamma_lut(gamma: float) -> np.ndarray:
        inv = np.arange(256, dtype=np.float32) / 255.0
        table = np.clip((inv ** gamma) * 255.0, 0, 255).astype(np.uint8)
        return table

    def to_inference_rgb(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, str]:
        """Convert BGR frame to RGB with conditional luma/contrast normalization.

        Returns:
            (rgb_image, mode_label)
        """
        if not self.enabled:
            return cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB), "Bypassed"

        # Sample a strided thumbnail to estimate luma/contrast in microseconds.
        sample = bgr_frame[::4, ::4]
        luma_approx = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(luma_approx))
        std_luma = float(np.std(luma_approx))

        needs_brighten = mean_luma < self.low_luma_threshold
        needs_darken = mean_luma > self.high_luma_threshold
        needs_contrast = std_luma < self.low_contrast_std

        if not (needs_brighten or needs_darken or needs_contrast):
            return cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB), "Normal"

        ycrcb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2YCrCb)
        y_channel = ycrcb[:, :, 0]

        if needs_brighten:
            y_channel = cv2.LUT(y_channel, self._brighten_lut)
            y_channel = self._clahe.apply(y_channel)
            mode = "Low-Light Boost"
        elif needs_darken:
            y_channel = cv2.LUT(y_channel, self._darken_lut)
            y_channel = self._clahe.apply(y_channel)
            mode = "Glare Balance"
        else:
            y_channel = self._clahe.apply(y_channel)
            mode = "Contrast CLAHE"

        ycrcb[:, :, 0] = y_channel
        # Convert directly YCrCb -> RGB to avoid an extra YCrCb->BGR->RGB pass.
        rgb = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
        return rgb, mode
