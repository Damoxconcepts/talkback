#!/usr/bin/env python3
"""Talkback CLI.

  python run.py            start talking
  python run.py --text     type instead of talk, still speaks back
  python run.py --enter    force enter-to-talk even if the hotkey works
  python run.py voices     list the ElevenLabs voices on this account
  python run.py warm       download and load the speech model
  python run.py report     measured latency against the design targets
  python run.py check      verify the setup without starting a session
  python run.py selftest   play a tone and a spoken line through the real player
"""

from __future__ import annotations

import argparse
import asyncio
import sys


def cmd_voices(cfg) -> int:
    from talkback import tts

    if not cfg.elevenlabs_key:
        print("No ELEVENLABS_API_KEY found in .env or the environment.")
        return 1
    voices = tts.list_voices(cfg)
    if not voices:
        print("No voices on this account.")
        return 1
    print(f"{'voice id':<26}{'name':<22}{'category'}")
    for voice in voices:
        print(f"{voice['voice_id']:<26}{voice.get('name', '?'):<22}{voice.get('category', '')}")
    print("\nPut the id you want in .env as TALKBACK_VOICE_ID=")
    return 0


def cmd_warm(cfg) -> int:
    from talkback.stt import Transcriber

    print(f"Loading {cfg.whisper_model}.")
    print("First run downloads the weights, which is about 1.6 GB.")
    took = Transcriber(cfg).warm()
    print(f"Ready in {took:.1f}s. Later starts reuse the cached weights.")
    return 0


def cmd_selftest(cfg) -> int:
    """Push real audio through the real player. Run this on your own machine:
    a background shell gets no audio session, so the device reports zero."""
    import subprocess
    import time

    from talkback import tts
    from talkback.player import Speaker

    print("\nPlaying a 2 second tone, then one spoken sentence.\n")

    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", "sine=frequency=440:duration=2", "-b:a", "32k", "/tmp/tb_selftest.mp3"],
        check=True,
    )
    tone = open("/tmp/tb_selftest.mp3", "rb").read()

    real_stream = tts.stream_mp3
    tts.stream_mp3 = lambda c, t: (tone[i:i + 1024] for i in range(0, len(tone), 1024))

    speaker = Speaker(cfg)
    t0 = time.monotonic()
    speaker.say("tone")
    drained = speaker.wait(timeout=15)
    print(f"  tone      callbacks={speaker.cb_calls}  played={speaker.consumed} bytes  "
          f"drained={drained}  {round((time.monotonic() - t0) * 1000)}ms")

    tts.stream_mp3 = real_stream
    heard_tone = speaker.cb_calls > 0 and speaker.consumed > 0

    if cfg.elevenlabs_key and cfg.voice_id:
        speaker.begin_turn()
        before = speaker.consumed
        t1 = time.monotonic()
        speaker.say("Talkback is working. This is the voice you will hear.")
        drained = speaker.wait(timeout=30)
        print(f"  voice     played={speaker.consumed - before} bytes  drained={drained}  "
              f"{round((time.monotonic() - t1) * 1000)}ms")
    else:
        print("  voice     skipped, no key or voice id")

    speaker.close()
    if not heard_tone:
        print("\n  The output device took no samples. If you ran this from a "
              "background\n  process that is expected; run it in your own Terminal.\n")
        return 1
    print("\n  Audio path is working.\n")
    return 0


def cmd_report(cfg) -> int:
    from talkback import metrics

    print(metrics.report(cfg.log_path))
    return 0


def cmd_check(cfg) -> int:
    import shutil

    from talkback.audio_in import accessibility_granted

    ok = True

    def line(label: str, good: bool, detail: str):
        nonlocal ok
        ok = ok and good
        print(f"  {'✓' if good else '✗'}  {label:<22}{detail}")

    print("\nTalkback setup\n")
    try:
        import sounddevice as sd

        inputs = [d for d in sd.query_devices() if d["max_input_channels"] > 0]
        line("microphone", bool(inputs), inputs[0]["name"] if inputs else "none found")
    except Exception as exc:
        line("microphone", False, str(exc))

    line("ffmpeg", bool(shutil.which("ffmpeg")), shutil.which("ffmpeg") or "not on PATH")
    line("elevenlabs key", bool(cfg.elevenlabs_key),
         "set" if cfg.elevenlabs_key else "missing, will fall back to macOS say")
    line("voice id", bool(cfg.voice_id), cfg.voice_id or "run: python run.py voices")

    trusted = accessibility_granted()
    print(f"  {'✓' if trusted else '·'}  {'hotkey':<22}"
          f"{'push-to-talk available' if trusted else 'no Accessibility, will use enter-to-talk'}")

    try:
        from claude_agent_sdk import ClaudeSDKClient  # noqa: F401

        line("claude agent sdk", True, "importable")
    except Exception as exc:
        line("claude agent sdk", False, str(exc))

    print(f"\n  session cwd          {cfg.session_cwd}")
    print(f"  workspace            {cfg.workspace}")
    print(f"  tools                {', '.join(cfg.allowed_tools)}")
    print("  guard                writes confirm, destructive refuses\n")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(add_help=True, description="Talkback")
    parser.add_argument("command", nargs="?", default="talk",
                        choices=["talk", "voices", "warm", "report", "check", "selftest"])
    parser.add_argument("--text", action="store_true",
                        help="type instead of talking; it still speaks back")
    parser.add_argument("--enter", action="store_true",
                        help="force enter-to-talk instead of the hotkey")
    parser.add_argument("--acoustic-barge-in", action="store_true",
                        help="let your voice interrupt playback (needs headphones)")
    args = parser.parse_args()

    from talkback.config import CONFIG

    if args.acoustic_barge_in:
        CONFIG.acoustic_barge_in = True

    if args.command == "voices":
        return cmd_voices(CONFIG)
    if args.command == "warm":
        return cmd_warm(CONFIG)
    if args.command == "report":
        return cmd_report(CONFIG)
    if args.command == "check":
        return cmd_check(CONFIG)
    if args.command == "selftest":
        return cmd_selftest(CONFIG)

    from talkback.app import Talkback

    app = Talkback(CONFIG, text_mode=args.text, force_enter=args.enter)
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
