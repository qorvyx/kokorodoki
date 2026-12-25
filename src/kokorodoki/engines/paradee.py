"""Paradee-8M behind the engine protocol: a small ONNX model distilled from Kokoro"""

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
from paradee import SAMPLE_RATE, Paradee

from kokorodoki.engines import ENGINES
from kokorodoki.engines.base import Chunk, Voice
from kokorodoki.memory import release_memory

# onnxruntime threads; the model is far faster than real time on two
THREADS = 2
# eSpeak NG through misaki, the front end Kokoro (and Paradee's training data) uses
G2P = "espeak"
# First-use download of the int8 model and its config
DOWNLOAD_MB = 8.5


class ParadeeEngine:
    """Paradee: one CPU model for all its languages, a G2P loaded per language"""

    id = "paradee"
    name = "Paradee"
    sample_rate = SAMPLE_RATE
    supports_speed = True
    supports_cloning = False

    def __init__(self, device: str | None = None, model=None):
        # Always CPU: the model is tiny, the GPU is left to Kokoro
        self.model = model

    @property
    def device(self) -> str:
        return "cpu"

    def load(
        self, language: str, on_status: Callable[[str], None] | None = None
    ) -> None:
        """Load the model, downloading it on first use"""
        if on_status is not None:
            on_status(f"Loading Paradee ({DOWNLOAD_MB:g} MB download on first use)…")
        self.model = Paradee(threads=THREADS, g2p=G2P)

    def unload(self) -> None:
        self.model = None
        release_memory()

    def languages(self) -> list[str]:
        return list(ENGINES[self.id].languages)

    def voices(self, language: str | None = None) -> list[Voice]:
        return [
            Voice(voice, voice, voice[0])
            for voice in ENGINES[self.id].voices
            if language is None or voice[0] == language
        ]

    def voice_language(self, voice: str) -> str | None:
        # A voice's first letter is its language code, as in Kokoro
        return voice[0] if voice in ENGINES[self.id].voices else None

    def with_language(self, language: str) -> "ParadeeEngine":
        # One model reads every language; its G2P loads on the first call
        return self

    def synthesize(self, text: str, voice: str, speed: float) -> Iterator[Chunk]:
        """One chunk per call, with the word times the model's durations give"""
        if self.model is None:
            raise RuntimeError("Paradee is not loaded")
        audio, words = self.model.with_timestamps(text, speed=speed, voice=voice)
        audio = np.asarray(audio, dtype=np.float32)
        if not len(audio):
            return
        timed = [(word, float(start), float(end)) for word, start, end in words]
        # No words: the player estimates them from the text
        yield Chunk(audio, text, timed or None)

    def clone(
        self, audio_path: Path, name: str, language: str, consent: bool = False
    ) -> Voice:
        raise NotImplementedError("Paradee can't copy a voice")
