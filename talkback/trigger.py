"""How a turn starts: a held key, or the Return key."""

from __future__ import annotations

import sys
import threading
import time
from typing import Callable

from .audio_in import accessibility_granted

TALK_KEY_NAME = "right ⌥ (Option)"


class PushToTalk:
    """Right Option held means talk. Pressing it during a reply cuts the reply off."""

    def __init__(self, on_press_while_busy: Callable[[], None] | None = None):
        from pynput import keyboard

        self._keyboard = keyboard
        self._held = threading.Event()
        self._pressed = threading.Event()
        self.busy = False
        self.on_press_while_busy = on_press_while_busy

        self._listener = keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release, suppress=False
        )
        self._listener.start()

    def _is_talk_key(self, key) -> bool:
        return key == self._keyboard.Key.alt_r

    def _on_press(self, key):
        if not self._is_talk_key(key):
            return
        if self.busy and self.on_press_while_busy:
            self.on_press_while_busy()
        self._held.set()
        self._pressed.set()

    def _on_release(self, key):
        if self._is_talk_key(key):
            self._held.clear()

    def held(self) -> bool:
        return self._held.is_set()

    def wait_for_press(self) -> None:
        # A press that interrupted a reply is already the start of this turn,
        # so do not throw it away by clearing first.
        if self._held.is_set():
            return
        self._pressed.clear()
        while not self._pressed.wait(timeout=0.2):
            pass
        self._pressed.clear()

    def stop(self):
        try:
            self._listener.stop()
        except Exception:
            pass


class PressEnter:
    """Fallback when Accessibility is not granted. No permissions needed."""

    def __init__(self, on_press_while_busy=None):
        self.busy = False
        self.on_press_while_busy = on_press_while_busy

    def held(self) -> bool:
        return False

    def wait_for_press(self) -> None:
        try:
            input()
        except EOFError:
            raise KeyboardInterrupt

    def stop(self):
        pass


def build(force_enter: bool = False, on_press_while_busy=None):
    """Returns (trigger, mode) where mode is 'hold' or 'enter'."""
    if not force_enter and accessibility_granted():
        try:
            return PushToTalk(on_press_while_busy), "hold"
        except Exception as exc:
            print(f"  (hotkey unavailable: {exc})", file=sys.stderr)
    return PressEnter(on_press_while_busy), "enter"
