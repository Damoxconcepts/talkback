"""Settings, and the bias vocabulary.

Everything tunable lives here. Values come from the environment first, so a
.env file or a shell export can change any of them without touching code.

Rebuilt from the call sites after the original was lost to a `**/config.py`
ignore rule, so it is the contract the rest of the package actually uses.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_env() -> None:
    """Read .env without a dependency. Real environment variables win."""
    for candidate in (ROOT / ".env", Path.home() / ".talkback.env"):
        if not candidate.exists():
            continue
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_env()


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _int(name: str, default: int) -> int:
    try:
        return int(_env(name) or default)
    except ValueError:
        return default


def _path(name: str, default: Path) -> Path:
    raw = _env(name)
    return Path(raw).expanduser().resolve() if raw else default


# Terms the transcriber is biased toward. Speech models guess at proper nouns
# they have never seen, and the wrong guess is worse than a pause: "Civani"
# comes back as "Sivany" and every downstream match fails. Put the words you
# actually say here, comma separated, in TALKBACK_VOCABULARY.
DEFAULT_VOCABULARY = (
    "Claude", "Talkback", "Paystack", "Cloudflare", "WordPress",
    "naira", "repo", "commit", "snippet", "pixel",
)


@dataclass
class Config:
    # --- capture ---------------------------------------------------------
    sample_rate: int = 16_000          # what both speech models expect
    channels: int = 1
    silence_rms: float = 400.0         # int16 RMS below this counts as silence
    silence_hangover_ms: int = 900     # quiet for this long means you finished
    min_utterance_ms: int = 300        # shorter than this is a stray keypress
    max_utterance_ms: int = 30_000     # hard stop, so a stuck key cannot hang

    # --- transcription ---------------------------------------------------
    stt_engine: str = "parakeet"       # "parakeet" or "whisper"
    parakeet_model: str = "mlx-community/parakeet-tdt-0.6b-v2"
    whisper_model: str = "mlx-community/whisper-large-v3-turbo"
    language: str = "en"
    beam_size: int = 2                 # greedy is 20ms faster and less accurate
    boost_weight: float = 3.0
    vocabulary: tuple[str, ...] = DEFAULT_VOCABULARY

    # --- reasoning -------------------------------------------------------
    model: str = "claude-opus-5"
    allowed_tools: tuple[str, ...] = (
        "Bash", "Read", "Write", "Edit", "Glob", "Grep",
        "WebFetch", "WebSearch", "TodoWrite", "Task",
    )
    session_cwd: Path = field(default_factory=lambda: ROOT / "scratch")
    scratch: Path = field(default_factory=lambda: ROOT / "scratch")
    workspace: Path = field(default_factory=lambda: ROOT)

    # --- speech ----------------------------------------------------------
    elevenlabs_key: str = ""
    voice_id: str = ""
    tts_model: str = "eleven_flash_v2_5"
    tts_format: str = "mp3_44100_64"   # mp3 works on every plan tier, PCM does not
    playback_rate: int = 44_100        # must match the format above

    # --- logs ------------------------------------------------------------
    log_path: Path = field(default_factory=lambda: ROOT / "logs" / "turns.jsonl")
    transcript_path: Path = field(default_factory=lambda: ROOT / "logs" / "transcript.md")

    # --- behaviour -------------------------------------------------------
    acoustic_barge_in: bool = False    # off: the mic hears the speakers

    def missing(self) -> list[str]:
        """Human readable setup problems, shown at startup. Never raises."""
        problems: list[str] = []
        if not shutil.which("ffmpeg"):
            problems.append("ffmpeg is not on PATH, so speech cannot be decoded")
        if not self.elevenlabs_key:
            problems.append("no ELEVENLABS_API_KEY, falling back to the macOS voice")
        elif not self.voice_id:
            problems.append("no TALKBACK_VOICE_ID, run: python run.py voices")
        if self.stt_engine not in {"parakeet", "whisper"}:
            problems.append(f"unknown TALKBACK_STT_ENGINE {self.stt_engine!r}")
        return problems


def _build() -> Config:
    vocab = _env("TALKBACK_VOCABULARY")
    cfg = Config(
        sample_rate=_int("TALKBACK_SAMPLE_RATE", 16_000),
        silence_rms=float(_int("TALKBACK_SILENCE_RMS", 400)),
        silence_hangover_ms=_int("TALKBACK_SILENCE_MS", 900),
        max_utterance_ms=_int("TALKBACK_MAX_UTTERANCE_MS", 30_000),
        stt_engine=_env("TALKBACK_STT_ENGINE", "parakeet"),
        parakeet_model=_env("TALKBACK_PARAKEET_MODEL",
                            "mlx-community/parakeet-tdt-0.6b-v2"),
        whisper_model=_env("TALKBACK_WHISPER_MODEL",
                           "mlx-community/whisper-large-v3-turbo"),
        beam_size=_int("TALKBACK_BEAM_SIZE", 2),
        vocabulary=tuple(t.strip() for t in vocab.split(",") if t.strip())
        or DEFAULT_VOCABULARY,
        model=_env("TALKBACK_MODEL", "claude-opus-5"),
        workspace=_path("TALKBACK_WORKSPACE", ROOT),
        elevenlabs_key=_env("ELEVENLABS_API_KEY"),
        voice_id=_env("TALKBACK_VOICE_ID"),
        tts_model=_env("TALKBACK_TTS_MODEL", "eleven_flash_v2_5"),
    )
    cfg.scratch.mkdir(parents=True, exist_ok=True)
    cfg.log_path.parent.mkdir(parents=True, exist_ok=True)
    return cfg


CONFIG = _build()
