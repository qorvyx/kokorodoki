"""Kokoro-82M behind the engine protocol"""

import sys
import warnings
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path

# 1. RNN dropout warning: expected with dropout > 0 and num_layers=1
# 2. weight_norm deprecation: still works, updated when PyTorch removes it
warnings.filterwarnings(
    "ignore",
    message="dropout option adds dropout after all but last recurrent layer",
    category=UserWarning,
    module="torch.nn.modules.rnn",
)
warnings.filterwarnings(
    "ignore",
    message=r"`torch\.nn\.utils\.weight_norm` is deprecated",
    category=FutureWarning,
    module="torch.nn.utils.weight_norm",
)
from kokoro import KPipeline  # noqa: E402

from kokorodoki.config import REPO_ID, SAMPLE_RATE  # noqa: E402
from kokorodoki.engines import ENGINES  # noqa: E402
from kokorodoki.engines.base import Chunk, Voice  # noqa: E402
from kokorodoki.languages import get_voices  # noqa: E402
from kokorodoki.memory import release_memory  # noqa: E402


class KokoroEngine:
    """Kokoro: one model, a G2P pipeline per language"""

    id = "kokoro"
    name = "Kokoro"
    sample_rate = SAMPLE_RATE
    supports_speed = True
    supports_cloning = False

    def __init__(self, device: str | None = None, pipeline=None, family=None):
        self.requested_device = device
        self.pipeline = pipeline
        # Every language variant sharing this model, so one unload frees it
        self.family = weakref.WeakSet() if family is None else family
        self.family.add(self)

    @property
    def device(self) -> str:
        """The device the loaded model runs on, else the one asked for"""
        try:
            return self.pipeline.model.device.type
        except AttributeError:
            return self.requested_device or "cpu"

    def load(
        self, language: str, on_status: Callable[[str], None] | None = None
    ) -> None:
        """Load the model and the language's pipeline"""
        if on_status is not None:
            on_status("Loading Kokoro…")
        self.pipeline = KPipeline(
            lang_code=language, repo_id=REPO_ID, device=self.requested_device
        )

    def unload(self) -> None:
        """Drop the pipelines of every language variant, and so their model"""
        for engine in list(self.family):
            engine.pipeline = None
        release_memory()
        # Only if torch is loaded already; unloading never imports it
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def languages(self) -> list[str]:
        return list(ENGINES[self.id].languages)

    def voices(self, language: str | None = None) -> list[Voice]:
        return [
            Voice(voice, voice, voice[0])
            for voice in get_voices()
            if language is None or voice[0] == language
        ]

    def voice_language(self, voice: str) -> str | None:
        # A voice's first letter is its language code
        return voice[0] if voice in get_voices() else None

    def with_language(self, language: str) -> "KokoroEngine":
        """A new pipeline for the language, sharing the loaded model"""
        pipeline = KPipeline(
            lang_code=language,
            repo_id=REPO_ID,
            model=self.pipeline.model,
            device=self.requested_device,
        )
        return KokoroEngine(self.requested_device, pipeline, self.family)

    def synthesize(self, text: str, voice: str, speed: float) -> Iterator[Chunk]:
        """One chunk per pipeline result that has audio"""
        if self.pipeline is None:
            raise RuntimeError("Kokoro is not loaded")
        for output in self.pipeline(text, voice=voice, speed=speed, split_pattern=None):
            if output.audio is None:
                continue
            yield Chunk(
                output.audio.numpy(),
                output.graphemes or "",
                None,
                getattr(output, "tokens", None),
            )

    def clone(
        self, audio_path: Path, name: str, language: str, consent: bool = False
    ) -> Voice:
        raise NotImplementedError("Kokoro can't copy a voice")
