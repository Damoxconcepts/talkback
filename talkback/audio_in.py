"""Microphone capture, plus the push-to-talk trigger."""

from __future__ import annotations

import ctypes
import ctypes.util
import queue
import sys
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import sounddevice as sd


def accessibility_granted() -> bool:
    """A global hotkey needs Accessibility permission for the host terminal."""
    try:
        path = ctypes.util.find_library("ApplicationServices")
        lib = ctypes.cdll.LoadLibrary(path)
        lib.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(lib.AXIsProcessTrusted())
    except Exception:
        return False


@dataclass
class CaptureState:
    elapsed_ms: float
    trailing_silence_ms: float
    peak_rms: float


class Recorder:
    """Opens the mic once and hands back int16 frames at the configured rate."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._q: queue.Queue[np.ndarray] = queue.Queue()

    def _callback(self, indata, frames, time_info, status):
        if status:
            print(f"  (audio: {status})", file=sys.stderr)
        self._q.put(indata.copy())

    def record(self, stop_when: Callable[[CaptureState], bool]) -> tuple[np.ndarray, float]:
        """Record until stop_when says otherwise.

        Returns the audio and the monotonic timestamp of the last voiced frame,
        which is the honest "end of speech" for the latency budget: stopping on
        a silence hangover should not be charged to the transcriber.
        """
        cfg = self.cfg
        while not self._q.empty():
            self._q.get_nowait()

        frames: list[np.ndarray] = []
        started = time.monotonic()
        last_voice = started
        peak = 0.0

        with sd.InputStream(
            samplerate=cfg.sample_rate,
            channels=cfg.channels,
            dtype="int16",
            blocksize=int(cfg.sample_rate * 0.02),  # 20ms frames
            callback=self._callback,
        ):
            while True:
                try:
                    block = self._q.get(timeout=0.1)
                except queue.Empty:
                    block = None

                now = time.monotonic()
                if block is not None:
                    frames.append(block)
                    rms = float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))
                    peak = max(peak, rms)
                    if rms >= cfg.silence_rms:
                        last_voice = now

                state = CaptureState(
                    elapsed_ms=(now - started) * 1000,
                    trailing_silence_ms=(now - last_voice) * 1000,
                    peak_rms=peak,
                )
                if state.elapsed_ms >= cfg.max_utterance_ms or stop_when(state):
                    break

        if not frames:
            return np.zeros(0, dtype=np.int16), last_voice

        audio = np.concatenate(frames, axis=0).reshape(-1)
        return audio, last_voice

    def record_until_silence(self) -> tuple[np.ndarray, float]:
        cfg = self.cfg

        def stop(st: CaptureState) -> bool:
            if st.elapsed_ms < cfg.min_utterance_ms:
                return False
            if st.peak_rms < cfg.silence_rms:
                # Never spoke at all: give up after 4s rather than hang.
                return st.elapsed_ms > 4000
            return st.trailing_silence_ms >= cfg.silence_hangover_ms

        return self.record(stop)

    def record_while_held(self, held: Callable[[], bool]) -> tuple[np.ndarray, float]:
        def stop(st: CaptureState) -> bool:
            return not held() and st.elapsed_ms >= self.cfg.min_utterance_ms

        audio, _ = self.record(stop)
        # The key release is the end of speech in push-to-talk, not the last
        # voiced frame, since you normally release slightly after you finish.
        return audio, time.monotonic()


def to_float32(audio: np.ndarray) -> np.ndarray:
    """int16 PCM to the float32 [-1, 1] that the transcriber expects."""
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    return (audio.astype(np.float32) / 32768.0).clip(-1.0, 1.0)


def duration_seconds(audio: np.ndarray, sample_rate: int) -> float:
    return audio.size / float(sample_rate)
