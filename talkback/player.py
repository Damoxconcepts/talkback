"""Playback with a cancel watchdog.

One long-lived output stream, fed by a worker that synthesises sentences in
the order they were queued. Cancelling kills the in-flight request, the
decoder and everything still buffered, so barge-in stops mid-word.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Callable

import sounddevice as sd

from . import tts


class Speaker:
    def __init__(self, cfg, on_first_audio: Callable[[], None] | None = None,
                 on_playback_start: Callable[[], None] | None = None):
        self.cfg = cfg
        self.on_first_audio = on_first_audio
        self.on_playback_start = on_playback_start

        self._text_q: "queue.Queue[str | None]" = queue.Queue()
        self._pcm_q: "queue.Queue[bytes | None]" = queue.Queue()
        self._residual = b""
        self._cancel = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._lock = threading.Lock()
        self._proc = None
        self._response = None
        self._saw_audio = False
        self._saw_playback = False
        self.cb_calls = 0        # times the audio device asked us for samples
        self.consumed = 0        # bytes actually handed to the speakers
        self.device_stalled = False
        self.use_fallback = not (cfg.elevenlabs_key and cfg.voice_id)
        self._say_proc = None

        self._stream = sd.RawOutputStream(
            samplerate=cfg.playback_rate,
            channels=1,
            dtype="int16",
            blocksize=1024,
            callback=self._callback,
        )
        self._stream.start()

        self._worker = threading.Thread(target=self._synth_loop, daemon=True)
        self._worker.start()

    # --- output stream ---------------------------------------------------

    def _callback(self, outdata, frames, time_info, status):
        self.cb_calls += 1
        want = frames * 2  # int16 mono
        buf = self._residual
        while len(buf) < want:
            try:
                chunk = self._pcm_q.get_nowait()
            except queue.Empty:
                break
            if chunk is None:
                break
            buf += chunk

        if buf and not self._saw_playback:
            self._saw_playback = True
            if self.on_playback_start:
                self.on_playback_start()

        send, self._residual = buf[:want], buf[want:]
        self.consumed += len(send)
        if len(send) < want:
            send = send + b"\x00" * (want - len(send))
        outdata[:] = send

    # --- synthesis worker -------------------------------------------------

    def _synth_loop(self):
        while True:
            text = self._text_q.get()
            if text is None:
                return
            if self._cancel.is_set():
                continue
            try:
                if self.use_fallback:
                    self._say(text)
                else:
                    self._synthesise(text)
            except Exception as exc:  # a failed sentence must not kill the loop
                print(f"  (voice: {exc})")
                if not self._cancel.is_set():
                    try:
                        self._say(text)
                    except Exception:
                        pass
            finally:
                if self._text_q.empty():
                    self._idle.set()

    def _synthesise(self, text: str):
        proc = tts.mp3_decoder(self.cfg.playback_rate)
        with self._lock:
            self._proc = proc

        def pump_out():
            while True:
                data = proc.stdout.read(4096)
                if not data or self._cancel.is_set():
                    break
                if not self._saw_audio:
                    self._saw_audio = True
                    if self.on_first_audio:
                        self.on_first_audio()
                self._pcm_q.put(data)

        reader = threading.Thread(target=pump_out, daemon=True)
        reader.start()

        try:
            for chunk in tts.stream_mp3(self.cfg, text):
                if self._cancel.is_set():
                    break
                proc.stdin.write(chunk)
            try:
                proc.stdin.close()
            except Exception:
                pass
            reader.join(timeout=20)
        finally:
            with self._lock:
                self._proc = None
            if proc.poll() is None:
                proc.kill()

    def _say(self, text: str):
        """macOS `say`, used when there is no ElevenLabs key or a request fails."""
        import subprocess

        if not self._saw_audio:
            self._saw_audio = True
            if self.on_first_audio:
                self.on_first_audio()
        if not self._saw_playback:
            self._saw_playback = True
            if self.on_playback_start:
                self.on_playback_start()
        proc = subprocess.Popen(["say", "-r", "190", text])
        with self._lock:
            self._say_proc = proc
        proc.wait()
        with self._lock:
            self._say_proc = None

    # --- public -----------------------------------------------------------

    def say(self, text: str):
        if not text.strip():
            return
        self._cancel.clear()
        self._idle.clear()
        self._text_q.put(text)

    def begin_turn(self):
        self._cancel.clear()
        self._saw_audio = False
        self._saw_playback = False
        self.cb_calls = 0        # times the audio device asked us for samples
        self.consumed = 0        # bytes actually handed to the speakers
        self.device_stalled = False

    def cancel(self):
        """Stop everything now. Used by barge-in and by Ctrl-C."""
        self._cancel.set()
        while not self._text_q.empty():
            try:
                self._text_q.get_nowait()
            except queue.Empty:
                break
        while not self._pcm_q.empty():
            try:
                self._pcm_q.get_nowait()
            except queue.Empty:
                break
        self._residual = b""
        with self._lock:
            if self._proc and self._proc.poll() is None:
                self._proc.kill()
            if self._say_proc and self._say_proc.poll() is None:
                self._say_proc.kill()
        self._idle.set()

    # If the device has not taken a single sample in this long while audio is
    # waiting, it is not going to. Better to say so than to hang the turn.
    STALL_AFTER = 2.5

    def wait(self, timeout: float = 120.0) -> bool:
        """Block until the queued sentences have actually been played."""
        deadline = time.monotonic() + timeout
        if not self._idle.wait(timeout=timeout):
            return False

        last_consumed = self.consumed
        last_progress = time.monotonic()

        while time.monotonic() < deadline:
            if self._cancel.is_set():
                return True

            if self.consumed != last_consumed:
                last_consumed = self.consumed
                last_progress = time.monotonic()

            if self._pcm_q.empty() and not self._residual:
                time.sleep(0.12)
                if self._pcm_q.empty() and not self._residual:
                    return True
            elif time.monotonic() - last_progress > self.STALL_AFTER:
                if not self.device_stalled:
                    self.device_stalled = True
                    print("  (audio output is not consuming samples — no sound will "
                          "be heard. Check output device and app audio permission.)")
                return False

            time.sleep(0.05)
        return False

    def close(self):
        self.cancel()
        self._text_q.put(None)
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass
