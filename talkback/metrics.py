"""Per-turn latency accounting.

The whole point of Stage 1: produce the measured version of the budget the
design assumed (250 / 400 / 1200 / 350 / 50 ms to first spoken word).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

# Design targets from the spec, in milliseconds, for the side-by-side print.
TARGETS = {
    "capture": 250,
    "transcribe": 400,
    "reason": 1200,
    "speak": 350,
    "play": 50,
}


@dataclass
class Turn:
    """Timestamps for one exchange. Every field is a monotonic seconds value."""

    speech_end: float = 0.0
    stt_done: float = 0.0
    first_token: float = 0.0
    first_chunk_sent: float = 0.0
    first_audio_byte: float = 0.0
    playback_start: float = 0.0
    reply_done: float = 0.0

    audio_seconds: float = 0.0
    transcript: str = ""
    reply_chars: int = 0
    tool_calls: list[str] = field(default_factory=list)

    def ms(self, a: float, b: float) -> int:
        if not a or not b or b < a:
            return 0
        return round((b - a) * 1000)

    @property
    def stages(self) -> dict[str, int]:
        return {
            "transcribe": self.ms(self.speech_end, self.stt_done),
            "reason": self.ms(self.stt_done, self.first_token),
            "speak": self.ms(self.first_chunk_sent, self.first_audio_byte),
            "play": self.ms(self.first_audio_byte, self.playback_start),
        }

    @property
    def to_first_word(self) -> int:
        return self.ms(self.speech_end, self.playback_start)

    def summary(self) -> str:
        s = self.stages
        bits = " ".join(f"{k} {v}ms" for k, v in s.items() if v)
        tools = f"  tools: {', '.join(self.tool_calls)}" if self.tool_calls else ""
        if self.to_first_word:
            tail = f"  →  first word at {self.to_first_word}ms"
        else:
            tail = "  →  never played"
        return f"  ⏱  {bits}{tail}{tools}"

    def record(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        row = asdict(self)
        row["stages_ms"] = self.stages
        row["to_first_word_ms"] = self.to_first_word
        row["targets_ms"] = TARGETS
        row["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")


def report(path: Path) -> str:
    """Measured medians against the design targets, for `run.py report`."""
    if not path.exists():
        return "No turns recorded yet."

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r.get("to_first_word_ms")]
    if not rows:
        return "No completed turns recorded yet."

    def median(values: list[int]) -> int:
        values = sorted(v for v in values if v)
        if not values:
            return 0
        mid = len(values) // 2
        return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) // 2

    out = [f"{len(rows)} turns recorded", "", f"{'stage':<12}{'target':>9}{'measured':>10}{'delta':>9}"]
    total_t = total_m = 0
    for stage, target in TARGETS.items():
        if stage == "capture":
            continue
        measured = median([r["stages_ms"].get(stage, 0) for r in rows])
        total_t += target
        total_m += measured
        delta = measured - target
        out.append(f"{stage:<12}{target:>8}ms{measured:>9}ms{delta:>+8}ms")

    first = median([r["to_first_word_ms"] for r in rows])
    out += ["", f"{'to first word':<12}{total_t:>8}ms{first:>9}ms{first - total_t:>+8}ms"]
    return "\n".join(out)
