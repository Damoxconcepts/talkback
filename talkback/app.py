"""The loop: listen, transcribe, think, speak."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

from . import audio_in, metrics, trigger as trigger_mod
from .audio_in import Recorder
from .brain import Brain
from .config import CONFIG
from .player import Speaker
from .stt import Transcriber
from .tts import SentenceChunker


DIM, BOLD, AMBER, TEAL, RESET = "\033[2m", "\033[1m", "\033[33m", "\033[36m", "\033[0m"


class Talkback:
    def __init__(self, cfg=CONFIG, text_mode: bool = False, force_enter: bool = False):
        self.cfg = cfg
        self.text_mode = text_mode
        self.force_enter = force_enter
        self.recorder = Recorder(cfg)
        self.transcriber = Transcriber(cfg)
        self.speaker = Speaker(
            cfg,
            on_first_audio=lambda: self._stamp("first_audio_byte"),
            on_playback_start=lambda: self._stamp("playback_start"),
        )
        self.brain = Brain(cfg, confirmer=self.confirm)
        self.turn = metrics.Turn()
        self.trigger = None
        self.mode = "text" if text_mode else None

    def _stamp(self, field: str):
        if not getattr(self.turn, field, 0):
            setattr(self.turn, field, time.monotonic())

    # --- the typed confirmation -------------------------------------------

    async def confirm(self, summary: str) -> bool:
        """Say the change out loud, then wait for it to be typed.

        Spoken alone is not enough: the microphone is exactly the channel that
        might have misheard the instruction in the first place.
        """
        self.speaker.cancel()          # stop mid-reply, this matters more
        self.speaker.begin_turn()
        self.speaker.say(f"This needs your confirmation. I want to {summary}. Type yes to allow it.")

        print(f"\n{AMBER}  ⏸  needs confirmation{RESET}")
        print(f"{BOLD}     {summary}{RESET}")
        await asyncio.to_thread(self.speaker.wait, 20)

        try:
            answer = await asyncio.to_thread(input, f"{AMBER}     type yes to allow ›{RESET} ")
        except (EOFError, KeyboardInterrupt):
            answer = ""

        allowed = answer.strip().lower() in {"yes", "y"}
        print(f"{DIM}     {'allowed' if allowed else 'declined'}{RESET}\n")
        if not allowed:
            self.speaker.begin_turn()
            self.speaker.say("Left it alone.")
        return allowed

    # --- setup ------------------------------------------------------------

    def banner(self):
        cfg = self.cfg
        voice = "ElevenLabs" if not self.speaker.use_fallback else "macOS say (no key/voice set)"
        print(f"\n{BOLD}Talkback{RESET} {DIM}stage 2 · can act · {cfg.session_cwd.name}/{RESET}")
        model = (cfg.parakeet_model if cfg.stt_engine == "parakeet" else cfg.whisper_model)
        print(f"{DIM}  ears   {model.split('/')[-1]}, on this Mac")
        print(f"  brain  {cfg.model}, tools: {', '.join(cfg.allowed_tools)}")
        print(f"  voice  {voice}{RESET}")
        for problem in cfg.missing():
            print(f"{AMBER}  note   {problem}{RESET}")

    async def warm(self):
        print(f"{DIM}  loading speech model…{RESET}", end="", flush=True)
        took = await asyncio.to_thread(self.transcriber.warm)
        print(f"\r{DIM}  speech model ready in {took:.1f}s{' ' * 12}{RESET}", flush=True)

    def how_to(self):
        if self.text_mode:
            print(f"\n{DIM}Type a message and press Return. Ctrl-C to quit.{RESET}")
            return
        if self.mode == "hold":
            print(f"\n{DIM}Hold {trigger_mod.TALK_KEY_NAME} and talk. "
                  f"Press it while it is speaking to cut it off. Ctrl-C to quit.{RESET}")
        else:
            print(f"\n{AMBER}Accessibility is not granted, so the hotkey is unavailable.{RESET}")
            print(f"{DIM}  Grant it to this terminal in System Settings → Privacy & Security "
                  f"→ Accessibility to hold {trigger_mod.TALK_KEY_NAME} instead.{RESET}")
            print(f"\n{DIM}Press Return, then speak. It stops on its own after a pause. "
                  f"Ctrl-C to quit.{RESET}")

    # --- one turn ---------------------------------------------------------

    async def listen(self) -> tuple[str, float]:
        """Returns (transcript, speech_end). Empty transcript means skip."""
        if self.text_mode:
            text = await asyncio.to_thread(input, f"\n{TEAL}you ›{RESET} ")
            return text.strip(), time.monotonic()

        await asyncio.to_thread(self.trigger.wait_for_press)

        if self.mode == "hold":
            print(f"\n{TEAL}● listening{RESET}{DIM} (release to send){RESET}", end="", flush=True)
            audio, speech_end = await asyncio.to_thread(
                self.recorder.record_while_held, self.trigger.held
            )
        else:
            print(f"{TEAL}● listening{RESET}{DIM} (pause to send){RESET}", end="", flush=True)
            audio, speech_end = await asyncio.to_thread(self.recorder.record_until_silence)

        seconds = audio_in.duration_seconds(audio, self.cfg.sample_rate)
        self.turn.audio_seconds = round(seconds, 2)
        print(f"\r{DIM}  heard {seconds:.1f}s, transcribing…{' ' * 24}{RESET}", end="", flush=True)

        if seconds < self.cfg.min_utterance_ms / 1000:
            print(f"\r{DIM}  too short, ignored.{' ' * 30}{RESET}")
            return "", speech_end

        text = await asyncio.to_thread(
            self.transcriber.transcribe, audio_in.to_float32(audio)
        )
        if not text:
            print(f"\r{DIM}  nothing heard.{' ' * 34}{RESET}")
        return text, speech_end

    async def respond(self, prompt: str):
        speaker, turn = self.speaker, self.turn
        speaker.begin_turn()
        if self.trigger:
            self.trigger.busy = True

        chunker = SentenceChunker()
        spoken = []
        print(f"{DIM}  thinking…{RESET}", end="", flush=True)
        printed_header = False

        async for event in self.brain.stream(prompt):
            if event.kind == "tool":
                turn.tool_calls.append(event.text)
                if not printed_header:
                    print(f"\r{DIM}  using {event.text}…{' ' * 20}{RESET}", end="", flush=True)
                continue

            if event.kind != "text" or not event.text:
                continue

            if not turn.first_token:
                turn.first_token = time.monotonic()
            if not printed_header:
                print(f"\r{BOLD}claude ›{RESET} ", end="", flush=True)
                printed_header = True
            print(event.text, end="", flush=True)
            turn.reply_chars += len(event.text)

            for sentence in chunker.feed(event.text):
                if not turn.first_chunk_sent:
                    turn.first_chunk_sent = time.monotonic()
                spoken.append(sentence)
                speaker.say(sentence)

        for sentence in chunker.flush():
            if not turn.first_chunk_sent:
                turn.first_chunk_sent = time.monotonic()
            spoken.append(sentence)
            speaker.say(sentence)

        denied = set(self.brain.denied)
        denied_names = {d.split(":")[0] for d in denied}
        turn.tool_calls = [
            f"{name} (blocked)" if name in denied_names else name
            for name in turn.tool_calls
        ]

        print()
        await asyncio.to_thread(speaker.wait)
        turn.reply_done = time.monotonic()
        if self.trigger:
            self.trigger.busy = False
        return " ".join(spoken)

    # --- loop -------------------------------------------------------------

    async def run(self):
        self.cfg.session_cwd.mkdir(parents=True, exist_ok=True)
        self.banner()

        if not self.text_mode:
            self.trigger, self.mode = trigger_mod.build(
                force_enter=self.force_enter, on_press_while_busy=self.speaker.cancel
            )
            await self.warm()

        print(f"{DIM}  waking the session…{RESET}", end="", flush=True)
        await self.brain.start()
        took = await self.brain.warm()
        print(f"\r{DIM}  session ready in {took:.1f}s{' ' * 20}{RESET}", flush=True)

        self.how_to()

        try:
            while True:
                self.turn = metrics.Turn()
                try:
                    prompt, speech_end = await self.listen()
                except KeyboardInterrupt:
                    raise
                if not prompt:
                    continue
                if prompt.lower() in {"quit", "exit", "stop talking"}:
                    break

                self.turn.speech_end = speech_end
                self.turn.stt_done = time.monotonic()
                self.turn.transcript = prompt
                if not self.text_mode:
                    print(f"\r{TEAL}you ›{RESET} {prompt}{' ' * 10}")

                try:
                    reply = await self.respond(prompt)
                except KeyboardInterrupt:
                    self.speaker.cancel()
                    print(f"\n{DIM}  stopped.{RESET}")
                    continue

                self.turn.record(self.cfg.log_path)
                print(f"{DIM}{self.turn.summary()}{RESET}")
                self._log_transcript(prompt, reply)
        except (KeyboardInterrupt, EOFError):
            print(f"\n{DIM}bye.{RESET}")
        finally:
            await self.close()

    def _log_transcript(self, prompt: str, reply: str):
        path = self.cfg.transcript_path
        path.parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%H:%M")
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f"\n**{stamp} you** {prompt}\n\n**claude** {reply}\n")

    async def close(self):
        self.speaker.close()
        if self.trigger:
            self.trigger.stop()
        await self.brain.close()
