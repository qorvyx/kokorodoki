"""The TTS engines: a table of what exists, each module imported only when used"""

import importlib
import importlib.util
from dataclasses import dataclass

from kokorodoki.config import DEFAULT_ENGINE, DEFAULT_LANGUAGE, DEFAULT_VOICE
from kokorodoki.engines.base import Chunk, Engine, Voice
from kokorodoki.languages import get_voices

__all__ = [
    "Chunk",
    "Engine",
    "EngineInfo",
    "EngineLoadFailed",
    "EngineNotInstalled",
    "ENGINES",
    "DEFAULT_ENGINE",
    "consistent_settings",
    "default_voice",
    "engine_ids",
    "engine_voices",
    "engine_problem",
    "get_engine",
    "install_commands",
    "is_installed",
    "missing_message",
    "parse_voice",
    "Voice",
    "voice_language",
    "voice_languages",
]


@dataclass(frozen=True)
class EngineInfo:
    """What is known of an engine without importing it"""

    id: str
    name: str
    # Module and class that implement it
    module: str
    cls: str
    # The package it needs, checked without importing it
    package: str
    # The pyproject extra that installs it, None for a base dependency
    extra: str | None
    languages: tuple[str, ...]
    speed: str
    cloning: bool = False
    # Its built-in voice ids; a voice's first letter is its language code
    voices: tuple[str, ...] = ()
    # Other packages its extra installs, checked like package
    requires: tuple[str, ...] = ()
    # Its voices read every one of its languages, else a voice's first letter is its language
    shared_voices: bool = False
    # (language, voice) defaults that differ from default_voice's rule
    default_voices: tuple[tuple[str, str], ...] = ()
    # (language, model) for engines with one model per language
    models: tuple[tuple[str, str], ...] = ()
    # What the first use downloads
    download: str = ""
    # Whether it runs on a CUDA GPU when there is one (else CPU only)
    gpu: bool = False

    def model(self, language: str) -> str | None:
        """The model that reads a language, for engines with one per language"""
        return dict(self.models).get(language)


KOKORO_LANGUAGES = ("a", "b", "e", "f", "h", "i", "p", "j", "z")
PARADEE_LANGUAGES = ("a", "b", "e", "f", "h")
# In the order the model numbers them
PARADEE_VOICES = (
    "af_heart",
    "bf_isabella",
    "am_puck",
    "bm_fable",
    "hf_alpha",
    "hm_omega",
    "ff_siwis",
    "em_alex",
)

POCKET_MODELS = (
    ("a", "english"),
    ("b", "english"),
    ("e", "spanish"),
    ("f", "french"),
    ("i", "italian"),
    ("p", "portuguese"),
    ("de", "german"),
    ("nl", "dutch"),
)
# Every predefined voice reads every language; cosette and jean (CC BY-NC
# recordings) are left out
POCKET_VOICES = (
    "alba",
    "marius",
    "javert",
    "anna",
    "vera",
    "fantine",
    "charles",
    "paul",
    "eponine",
    "azelma",
    "george",
    "mary",
    "jane",
    "michael",
    "eve",
    "bill_boerst",
    "peter_yearsley",
    "stuart_bell",
    "caro_davy",
    "estelle",
    "lola",
    "giovanni",
    "rafael",
    "juergen",
    "daan",
)
# The speaker recorded in each language, where there is one
POCKET_DEFAULT_VOICES = (
    ("f", "estelle"),
    ("e", "lola"),
    ("i", "giovanni"),
    ("p", "rafael"),
    ("de", "juergen"),
    ("nl", "daan"),
)
# Prefix of cloned voices
USER_PREFIX = "user:"

ENGINES: dict[str, EngineInfo] = {
    "kokoro": EngineInfo(
        "kokoro",
        "Kokoro",
        "kokorodoki.engines.kokoro",
        "KokoroEngine",
        "kokoro",
        None,
        KOKORO_LANGUAGES,
        "native",
        voices=tuple(get_voices()),
        download="330 MB",
        gpu=True,
    ),
    "paradee": EngineInfo(
        "paradee",
        "Paradee",
        "kokorodoki.engines.paradee",
        "ParadeeEngine",
        "paradee",
        "paradee",
        PARADEE_LANGUAGES,
        "native",
        voices=PARADEE_VOICES,
        requires=("onnxruntime",),
        download="8.5 MB",
    ),
    "pocket": EngineInfo(
        "pocket",
        "Pocket TTS",
        "kokorodoki.engines.pocket",
        "PocketEngine",
        "pocket_tts",
        "pocket",
        tuple(language for language, _ in POCKET_MODELS),
        "stretched",
        cloning=True,
        voices=POCKET_VOICES,
        requires=("einops", "sentencepiece"),
        shared_voices=True,
        default_voices=POCKET_DEFAULT_VOICES,
        models=POCKET_MODELS,
        download="219 MB per language",
        gpu=True,
    ),
}


class EngineNotInstalled(RuntimeError):
    """An engine whose optional packages are missing"""


class EngineLoadFailed(RuntimeError):
    """An engine whose packages are there but fail to import"""


def engine_ids() -> list[str]:
    return list(ENGINES)


# Where uv tool install takes kokorodoki from, as in the README
INSTALL_URL = "https://github.com/qorvyx/kokorodoki/archive/refs/heads/master.zip"


def install_commands(engine_id: str) -> tuple[str, str]:
    """How to install an engine: in a source checkout, and as a uv tool"""
    info = ENGINES[engine_id]
    if info.extra is None:
        return "uv sync --inexact", f"uv tool install -p python3.12 {INSTALL_URL}"
    return (
        f"uv sync --inexact --extra {info.extra}",
        f'uv tool install -p python3.12 "kokorodoki[{info.extra}] @ {INSTALL_URL}"',
    )


def missing_message(engine_id: str) -> str:
    """One line saying how to install an engine"""
    source, tool = install_commands(engine_id)
    return f"{ENGINES[engine_id].name} is not installed: {source} (or {tool})"


def is_installed(engine_id: str) -> bool:
    """Whether an engine's packages can be imported, without importing them"""
    info = ENGINES[engine_id]
    try:
        return all(
            importlib.util.find_spec(package) is not None
            for package in (info.package, *info.requires)
        )
    except (ImportError, ValueError):
        return False


def engine_problem(engine_id: str) -> str | None:
    """Why an engine can't be switched to (unknown, not installed), None if it can"""
    if engine_id not in ENGINES:
        return f"Unknown engine '{engine_id}', choose one of: {', '.join(ENGINES)}"
    if not is_installed(engine_id):
        return missing_message(engine_id)
    return None


def engine_voices(engine_id: str) -> list[str]:
    """An engine's built-in voice ids, then its cloned ones (user:<name>)"""
    info = ENGINES[engine_id]
    voices = list(info.voices)
    if info.cloning:
        # Imported here: the store is read only for cloning engines
        from kokorodoki.engines.voices import list_voices

        slugs = sorted({voice.slug for voice in list_voices(engine_id)})
        voices += [USER_PREFIX + slug for slug in slugs]
    return voices


def voice_languages(engine_id: str, voice: str) -> tuple[str, ...]:
    """The languages a voice of an engine reads, without loading it; () if it has no such voice"""
    info = ENGINES.get(engine_id)
    if info is None:
        return ()
    if voice.startswith(USER_PREFIX):
        if not info.cloning:
            return ()
        # Imported here: the store is read only for cloned voices
        from kokorodoki.engines.voices import voice_groups

        groups = voice_groups(engine_id, voice.removeprefix(USER_PREFIX))
        return tuple(lang for lang, model in info.models if model in groups)
    if voice not in info.voices:
        return ()
    if info.shared_voices:
        return info.languages
    return (voice[0],)


def voice_language(
    engine_id: str, voice: str, language: str | None = None
) -> str | None:
    """The language a voice of an engine reads: language if it can, else its first

    None if the engine has no such voice.
    """
    languages = voice_languages(engine_id, voice)
    if not languages:
        return None
    return language if language in languages else languages[0]


def consistent_settings(
    engine_id: str, language: str, voice: str
) -> tuple[str, str, str]:
    """(engine, language, voice) the command line accepts together

    Keeps them if engine_id has the voice in that language, else takes the
    engine that has it, else the defaults.
    """
    candidates = [engine_id, *(e for e in ENGINES if e != engine_id)]
    for candidate in candidates:
        if voice_language(candidate, voice, language) == language:
            return candidate, language, voice
    return DEFAULT_ENGINE, DEFAULT_LANGUAGE, DEFAULT_VOICE


def default_voice(engine_id: str, language: str) -> str | None:
    """DEFAULT_VOICE if the engine has it for the language, else its first one"""
    info = ENGINES[engine_id]
    if language in dict(info.default_voices):
        return dict(info.default_voices)[language]
    if info.shared_voices:
        return info.voices[0] if language in info.languages else None
    voices = [v for v in info.voices if v[0] == language]
    if DEFAULT_VOICE in voices:
        return DEFAULT_VOICE
    return voices[0] if voices else None


def get_engine(engine_id: str, device: str | None = None) -> Engine:
    """A new, unloaded engine; its module is imported here"""
    info = ENGINES.get(engine_id)
    if info is None:
        raise ValueError(f"Unknown engine '{engine_id}'")
    try:
        module = importlib.import_module(info.module)
    except ImportError as e:
        # Only a missing top-level package means the extra isn't installed;
        # a broken one (a DLL that won't load) says why
        if e.name in (info.package, *info.requires):
            raise EngineNotInstalled(missing_message(engine_id)) from e
        cause = str(e).splitlines()[0] if str(e) else type(e).__name__
        raise EngineLoadFailed(f"{info.name} failed to load: {cause}") from e
    return getattr(module, info.cls)(device)


def parse_voice(value: str, engine_id: str) -> tuple[str, str]:
    """(engine, voice) from "engine:voice", or a plain voice of engine_id"""
    prefix, sep, rest = value.partition(":")
    if sep and prefix in ENGINES:
        return prefix, rest
    return engine_id, value
