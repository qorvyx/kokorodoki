"""What every TTS engine provides: its voices, chunks and the Engine protocol"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from kokorodoki.config import SAMPLE_RATE

# Not imported at run time, so the client can read the registry quickly
if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class Voice:
    """One voice of an engine, as lists show it"""

    # Engine-local id, e.g. "af_heart"
    id: str
    name: str
    # kokorodoki language code ("a", "f", ...)
    language: str
    # A cloned voice
    user: bool = False


@dataclass
class Chunk:
    """One generated piece of audio, before trimming"""

    # float32 mono at the engine's sample_rate
    audio: "np.ndarray"
    # The text it read
    text: str
    # [(word, start, end)] in seconds, None when the engine doesn't time words
    words: list | None = None
    # Kokoro tokens, timed by chunk_words
    tokens: object = None
    # Whether silence is trimmed at each end; False inside a streamed sentence
    trim_start: bool = True
    trim_end: bool = True


class CloningUnavailable(RuntimeError):
    """Cloning needs gated weights the loaded model doesn't have"""


class Engine(Protocol):
    """A TTS engine the player reads with"""

    id: str
    name: str
    sample_rate: int
    supports_speed: bool
    supports_cloning: bool

    @property
    def device(self) -> str:
        """The device it runs on, cuda or cpu"""
        ...

    def load(
        self, language: str, on_status: Callable[[str], None] | None = None
    ) -> None:
        """Load the model for a language, downloading it if needed"""
        ...

    def unload(self) -> None:
        """Drop the model and free its memory"""
        ...

    def languages(self) -> list[str]:
        """Language codes it reads"""
        ...

    def voices(self, language: str | None = None) -> list[Voice]:
        """Its voices, of one language or all"""
        ...

    def voice_language(self, voice: str) -> str | None:
        """The language of one of its voices, None if it has no such voice"""
        ...

    def with_language(self, language: str) -> "Engine":
        """The engine for another language, loaded; a running generation keeps the old one"""
        ...

    def synthesize(self, text: str, voice: str, speed: float) -> Iterator[Chunk]:
        """Read text, one chunk at a time"""
        ...

    def clone(
        self, audio_path: Path, name: str, language: str, consent: bool = False
    ) -> Voice:
        """Make a voice from a recording, with the speaker's consent (cloning engines only)"""
        ...


class NoEngine:
    """Stands in when no engine could be loaded; every read reports why"""

    id = "none"
    name = "No engine"
    sample_rate = SAMPLE_RATE
    supports_speed = True
    supports_cloning = False
    device = "cpu"

    def __init__(self, reason: str):
        self.reason = reason

    def load(
        self, language: str, on_status: Callable[[str], None] | None = None
    ) -> None:
        pass

    def unload(self) -> None:
        pass

    def languages(self) -> list[str]:
        return []

    def voices(self, language: str | None = None) -> list[Voice]:
        return []

    def voice_language(self, voice: str) -> str | None:
        return None

    def with_language(self, language: str) -> "NoEngine":
        return self

    def synthesize(self, text: str, voice: str, speed: float) -> Iterator[Chunk]:
        raise RuntimeError(self.reason)

    def clone(
        self, audio_path: Path, name: str, language: str, consent: bool = False
    ) -> Voice:
        raise RuntimeError(self.reason)
