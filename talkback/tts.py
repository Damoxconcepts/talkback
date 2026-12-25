"""Turning streamed reply text into speakable sentences, and into audio."""

from __future__ import annotations

import re
import subprocess
from typing import Iterator

import requests

API = "https://api.elevenlabs.io/v1"

# Speech starts on the first complete sentence, so the first one is allowed to
# be short. Later ones wait a bit longer to avoid one request per "Yes."
FIRST_CHUNK_MIN = 12
CHUNK_MIN = 28

_BOUNDARY = re.compile(r"(?<=[.!?])(?=\s)|(?<=[.!?])$|\n")
_ABBREV = re.compile(r"\b(?:e\.g|i\.e|etc|vs|approx|no|fig|mr|mrs|dr|st)\.$", re.I)
_DECIMAL = re.compile(r"\d\.$")


class SentenceChunker:
    """Accumulates streamed deltas and releases complete, speakable sentences."""

    def __init__(self) -> None:
        self._buf = ""
        self._emitted = 0

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        return self._drain()

    def flush(self) -> list[str]:
        out = self._drain(final=True)
        tail = speakable(self._buf)
        self._buf = ""
        if tail:
            out.append(tail)
            self._emitted += 1
        return out

    def _drain(self, final: bool = False) -> list[str]:
        ready: list[str] = []
        while True:
            match = None
            for m in _BOUNDARY.finditer(self._buf):
                head = self._buf[: m.end()]
                if _ABBREV.search(head.rstrip()) or _DECIMAL.search(head.rstrip()):
                    continue
                match = m
                break
            if match is None:
                break

            head, rest = self._buf[: match.end()], self._buf[match.end():]
            floor = FIRST_CHUNK_MIN if self._emitted == 0 and not ready else CHUNK_MIN
            if len(head.strip()) < floor and not final and rest.strip():
                # Too short to be worth its own request; keep accumulating.
                nxt = _BOUNDARY.search(rest)
                if nxt:
                    self._buf = head + rest
                    probe = head + rest[: nxt.end()]
                    if len(probe.strip()) < floor:
                        break
                    head, rest = probe, rest[nxt.end():]
                else:
                    break

            self._buf = rest
            text = speakable(head)
            if text:
                ready.append(text)
                self._emitted += 1
        return ready


_STRIP = [
    (re.compile(r"```.*?```", re.S), " "),              # fenced code
    (re.compile(r"`([^`]*)`"), r"\1"),                   # inline code
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), " "),          # images
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),       # links keep their text
    (re.compile(r"^\s*[#>]+\s*", re.M), ""),             # headings, quotes
    (re.compile(r"^\s*[-*+]\s+", re.M), ""),             # bullets
    (re.compile(r"\*\*([^*]+)\*\*"), r"\1"),
    (re.compile(r"[*_]{1,2}([^*_]+)[*_]{1,2}"), r"\1"),
    (re.compile(r"\|"), " "),                            # table pipes
    (re.compile(r"(?<![\w-])[-=]{3,}(?![\w-])"), " "),   # rules and table separators
]


def speakable(text: str) -> str:
    """Strip the page furniture that makes sense on screen and not out loud."""
    for pattern, repl in _STRIP:
        text = pattern.sub(repl, text)
    text = " ".join(text.split()).strip()
    # A fragment with nothing pronounceable in it is not worth a request.
    return text if re.search(r"[A-Za-z0-9]", text) else ""


def stream_mp3(cfg, text: str) -> Iterator[bytes]:
    """Yield mp3 chunks from ElevenLabs as they arrive."""
    url = f"{API}/text-to-speech/{cfg.voice_id}/stream"
    response = requests.post(
        url,
        params={"output_format": cfg.tts_format, "optimize_streaming_latency": "3"},
        headers={"xi-api-key": cfg.elevenlabs_key, "accept": "audio/mpeg"},
        json={
            "text": text,
            "model_id": cfg.tts_model,
            "voice_settings": {"stability": 0.4, "similarity_boost": 0.75, "speed": 1.05},
        },
        stream=True,
        timeout=(5, 30),
    )
    if response.status_code != 200:
        detail = response.text[:200].replace("\n", " ")
        raise RuntimeError(f"ElevenLabs {response.status_code}: {detail}")
    for chunk in response.iter_content(chunk_size=2048):
        if chunk:
            yield chunk


def mp3_decoder(rate: int) -> subprocess.Popen:
    """ffmpeg turning an mp3 stream into raw PCM we can hand to the speakers."""
    return subprocess.Popen(
        ["ffmpeg", "-loglevel", "quiet", "-f", "mp3", "-i", "pipe:0",
         "-f", "s16le", "-ac", "1", "-ar", str(rate), "pipe:1"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )


def list_voices(cfg) -> list[dict]:
    response = requests.get(
        f"{API}/voices", headers={"xi-api-key": cfg.elevenlabs_key}, timeout=20
    )
    response.raise_for_status()
    return response.json().get("voices", [])
