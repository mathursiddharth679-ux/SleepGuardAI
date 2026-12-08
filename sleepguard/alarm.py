"""Thread-safe, preloaded Pygame alarm manager."""

from __future__ import annotations

from pathlib import Path
import threading
import warnings

import numpy as np
import pygame


class AlarmManager:
    """Manages non-blocking alarm playback without spawning per-event threads.

    Preloads alarm audio once into memory as a pygame.mixer.Sound so triggering
    or stopping an alert incurs zero disk I/O and no main-loop blocking.
    """

    def __init__(
        self,
        alarm_file: str | Path = "alarm.wav",
        volume: float = 0.9,
        loop: bool = True,
        muted: bool = False,
        enable_audio: bool = True,
    ) -> None:
        self.alarm_file = Path(alarm_file)
        self.volume = max(0.0, min(1.0, volume))
        self.loop = loop
        self._muted = muted
        self._enable_audio = enable_audio

        self._lock = threading.Lock()
        self._mixer_ready = False
        self._sound: pygame.mixer.Sound | None = None
        self._channel: pygame.mixer.Channel | None = None
        self._active = False
        self._last_error: str | None = None

        if self._enable_audio:
            self._init_mixer()

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def is_muted(self) -> bool:
        with self._lock:
            return self._muted

    @property
    def audio_available(self) -> bool:
        return self._mixer_ready and self._sound is not None

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _init_mixer(self) -> None:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=24000, size=-16, channels=2, buffer=512)
            self._mixer_ready = True
            self._load_sound()
        except Exception as exc:
            self._mixer_ready = False
            self._last_error = f"Audio unavailable: {exc}"
            warnings.warn(self._last_error, RuntimeWarning, stacklevel=2)

    def _resolve_alarm_path(self) -> Path | None:
        if self.alarm_file.is_file():
            return self.alarm_file
        if not self.alarm_file.is_absolute():
            project_candidate = Path(__file__).resolve().parent.parent / self.alarm_file
            if project_candidate.is_file():
                return project_candidate
        return None

    def _load_sound(self) -> None:
        resolved = self._resolve_alarm_path()
        if resolved is not None:
            self._sound = pygame.mixer.Sound(str(resolved))
        else:
            self._sound = self._synthesize_fallback_tone()

        if self._sound is not None:
            self._sound.set_volume(self.volume)

    @staticmethod
    def _synthesize_fallback_tone() -> pygame.mixer.Sound | None:
        """Create a short 880 Hz / 660 Hz alert beep when alarm.wav is missing."""
        try:
            init_info = pygame.mixer.get_init()
            sample_rate = init_info[0] if init_info else 24000
            channels = init_info[2] if init_info else 2
            duration = 0.45
            t = np.linspace(0.0, duration, int(sample_rate * duration), endpoint=False)
            half = len(t) // 2
            freq = np.empty_like(t)
            freq[:half] = 880.0
            freq[half:] = 660.0
            wave = (0.35 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype(np.int16)
            if channels == 2:
                wave = np.column_stack((wave, wave))
            return pygame.sndarray.make_sound(wave)
        except Exception:
            return None

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = muted
            if muted:
                if self._channel is not None:
                    self._channel.stop()
                self._active = False

    def toggle_mute(self) -> bool:
        with self._lock:
            self._muted = not self._muted
            if self._muted:
                if self._channel is not None:
                    self._channel.stop()
                self._active = False
            return self._muted

    def set_alarm(self, should_ring: bool) -> None:
        """Start or stop alarm playback cleanly according to should_ring."""
        with self._lock:
            if not should_ring or self._muted:
                if self._active or (self._channel is not None and self._channel.get_busy()):
                    if self._channel is not None:
                        self._channel.stop()
                    self._active = False
                return

            if self._active:
                # Re-trigger if single-shot playback finished while still drowsy.
                if self.loop and self._channel is not None and not self._channel.get_busy():
                    if self._sound is not None:
                        self._channel = self._sound.play(loops=-1)
                return

            self._active = True
            if self._mixer_ready and self._sound is not None:
                loops = -1 if self.loop else 0
                self._channel = self._sound.play(loops=loops)

    def stop(self) -> None:
        self.set_alarm(False)

    def shutdown(self) -> None:
        """Stop playback and safely release pygame.mixer resources."""
        with self._lock:
            if self._channel is not None:
                try:
                    self._channel.stop()
                except Exception:
                    pass
                self._channel = None
            self._sound = None
            self._active = False
            if self._mixer_ready:
                try:
                    pygame.mixer.quit()
                except Exception:
                    pass
                self._mixer_ready = False

    def __enter__(self) -> "AlarmManager":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.shutdown()
