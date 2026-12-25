"""Transcription on the GPU.

Two engines, both running locally on the M2:

  parakeet  NVIDIA Parakeet TDT 0.6B v2 via MLX. Beam 2 with keyword boosting
            toward your own vocabulary. ~274ms on a 4.8s utterance.
  whisper   mlx-whisper large-v3-turbo. ~1033ms on the same clip. Kept as a
            fallback and for non-English, which parakeet does not handle.

Measured side by side on the same audio, parakeet is 3.8x faster AND more
accurate on the words that matter, once boosting is on. Greedy decoding is
20ms quicker still but hears "Civani" as "Sivany", which is not a trade worth
making. Streaming was tried and rejected: parakeet's streaming mode costs
600-1300ms per chunk, far worse than one batch pass over the whole utterance.
"""

from __future__ import annotations

import re
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)


class Transcriber:
    def __init__(self, cfg):
        self.cfg = cfg
        self.engine = cfg.stt_engine
        self._model = None
        self._decoding = None
        self._mel_args = None

    # --- loading ----------------------------------------------------------

    def _load(self):
        if self._model is not None:
            return
        if self.engine == "parakeet":
            from parakeet_mlx import boost, from_pretrained
            from parakeet_mlx.parakeet import Beam, DecodingConfig

            self._model = from_pretrained(self.cfg.parakeet_model)
            self._mel_args = self._model.preprocessor_config
            booster = boost.lift(
                boost.words({term: self.cfg.boost_weight for term in self.cfg.vocabulary}),
                self._model.vocabulary,
            )
            self._decoding = DecodingConfig(
                decoding=Beam(beam_size=self.cfg.beam_size, booster=booster)
            )
        else:
            import mlx_whisper  # noqa: F401

            self._model = "mlx_whisper"

    def warm(self) -> float:
        """Load weights and run one pass, so the first real turn is not slow."""
        start = time.monotonic()
        self._load()
        self._run(np.zeros(self.cfg.sample_rate // 2, dtype=np.float32))
        return time.monotonic() - start

    # --- running ----------------------------------------------------------

    def _run(self, audio: np.ndarray) -> str:
        if self.engine == "parakeet":
            import mlx.core as mx
            from parakeet_mlx.audio import get_logmel

            mel = get_logmel(mx.array(audio), self._mel_args)
            results = self._model.generate(mel, decoding_config=self._decoding)
            return results[0].text if results else ""

        import mlx_whisper

        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.cfg.whisper_model,
            language=self.cfg.language,
            initial_prompt=", ".join(self.cfg.vocabulary),
            condition_on_previous_text=False,
            temperature=0.0,
            fp16=True,
            verbose=None,
        )
        return result.get("text", "")

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""
        self._load()
        return clean(correct(self._run(audio), self.cfg.vocabulary))


# --- tidying ---------------------------------------------------------------

_NOISE = {
    "", ".", "you", "thank you.", "thanks for watching!", "bye.", "[blank_audio]",
    "(silence)", "[silence]", "thank you for watching!", "okay.", "so.",
}


def clean(text: str) -> str:
    text = " ".join(text.split()).strip()
    if text.lower().strip(" .!?") in {n.strip(" .!?") for n in _NOISE}:
        return ""
    return text


def correct(text: str, vocabulary: tuple[str, ...]) -> str:
    """Last line of defence behind boosting: fix casing on known terms.

    Boosting gets the letters right but not always the shape, so "PayStack"
    still arrives for "Paystack". Matching is case-insensitive and whole-word.
    """
    for term in vocabulary:
        text = re.sub(rf"\b{re.escape(term)}\b", term, text, flags=re.IGNORECASE)
    return text
