"""Cloned voices on disk: <data>/kokorodoki/voices/<engine>/<model>/<slug>.*

Each voice is a model state (.safetensors), the reference clip it was made
from (.flac, at most MAX_REFERENCE_SECONDS) so it can be rebuilt, and a .json
with its name, language, source, model revision and consent. The .json is
written last, so a voice is listed only once all of it is on disk.
"""

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from kokorodoki.config import user_data_dir

# Longer recordings are cut; the engine uses the first 30 s only
MAX_REFERENCE_SECONDS = 30
# File names Windows refuses, whatever the extension
RESERVED_NAMES = {"con", "prn", "aux", "nul"} | {
    f"{kind}{n}" for kind in ("com", "lpt") for n in range(1, 10)
}


@dataclass(frozen=True)
class UserVoice:
    """A cloned voice found on disk"""

    slug: str
    name: str
    # The engine's model it was made with, e.g. "english"
    group: str
    folder: Path
    meta: dict

    @property
    def state_path(self) -> Path:
        return self.folder / f"{self.slug}.safetensors"

    @property
    def reference_path(self) -> Path:
        return self.folder / f"{self.slug}.flac"

    @property
    def meta_path(self) -> Path:
        return self.folder / f"{self.slug}.json"


def voices_root(root: str | Path | None = None) -> Path:
    """The folder all cloned voices live in"""
    base = Path(root) if root is not None else Path(user_data_dir())
    return base / "kokorodoki" / "voices"


def slugify(name: str) -> str:
    """A file and voice id safe form of a name: lower case, a-z 0-9 _ -"""
    slug = re.sub(r"[^a-z0-9_-]+", "_", name.strip().lower()).strip("_-")[:48]
    return f"{slug}_voice" if slug in RESERVED_NAMES else slug


def _write_json(path: Path, meta: dict) -> None:
    """Write meta whole or not at all"""
    part = path.with_name(f"{path.stem}.part.json")
    try:
        part.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def _read(folder: Path, slug: str, group: str) -> UserVoice | None:
    voice = UserVoice(slug, slug, group, folder, {})
    if not voice.state_path.is_file():
        return None
    try:
        meta = json.loads(voice.meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict) or meta.get("consent") is not True:
        return None
    return UserVoice(slug, str(meta.get("name") or slug), group, folder, meta)


def list_voices(
    engine_id: str, group: str | None = None, root: str | Path | None = None
) -> list[UserVoice]:
    """The complete cloned voices of an engine, of one model or all, by name"""
    engine_dir = voices_root(root) / engine_id
    groups = [group] if group is not None else None
    if groups is None:
        try:
            groups = sorted(p.name for p in engine_dir.iterdir() if p.is_dir())
        except OSError:
            return []
    found = []
    for name in groups:
        folder = engine_dir / name
        try:
            # Slugs have no dot, so half-written .part files are skipped
            slugs = sorted(p.stem for p in folder.glob("*.json") if "." not in p.stem)
        except OSError:
            continue
        for slug in slugs:
            voice = _read(folder, slug, name)
            if voice is not None:
                found.append(voice)
    return sorted(found, key=lambda v: (v.group, v.name.lower()))


def find_voice(
    engine_id: str, slug: str, group: str, root: str | Path | None = None
) -> UserVoice | None:
    """A cloned voice of one model, None if there is none"""
    if not slug or slugify(slug) != slug:
        return None
    return _read(voices_root(root) / engine_id / group, slug, group)


def voice_groups(
    engine_id: str, slug: str, root: str | Path | None = None
) -> list[str]:
    """The models a cloned voice exists for"""
    return [v.group for v in list_voices(engine_id, root=root) if v.slug == slug]


def save_voice(
    engine_id: str,
    group: str,
    name: str,
    language: str,
    write_state: Callable[[Path], None],
    reference,
    sample_rate: int,
    *,
    source: str,
    revision: str,
    consent: bool,
    root: str | Path | None = None,
) -> UserVoice:
    """Store a cloned voice; consent must be given and the name must be new"""
    if consent is not True:
        raise ValueError("A voice is only copied with the speaker's consent")
    slug = slugify(name)
    if not slug:
        raise ValueError(f"'{name}' can't be a voice name: use letters or digits")
    folder = voices_root(root) / engine_id / group
    if find_voice(engine_id, slug, group, root) is not None:
        raise ValueError(f"A voice named '{slug}' exists already")
    folder.mkdir(parents=True, exist_ok=True)
    voice = UserVoice(slug, name.strip(), group, folder, {})

    # Imported here: listing voices needs neither
    import numpy as np
    import soundfile as sf

    clip = np.asarray(reference, dtype=np.float32)
    if clip.ndim > 1:
        clip = clip.mean(axis=1)
    clip = clip[: int(MAX_REFERENCE_SECONDS * sample_rate)]
    part = voice.state_path.with_name(f"{slug}.part.safetensors")
    try:
        write_state(part)
        os.replace(part, voice.state_path)
        sf.write(voice.reference_path, clip, sample_rate, format="FLAC")
        meta = {
            "name": voice.name,
            "language": language,
            "model": group,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "source": source,
            "model_revision": revision,
            "consent": True,
        }
        _write_json(voice.meta_path, meta)
    except BaseException:
        delete_voice(voice)
        part.unlink(missing_ok=True)
        raise
    return UserVoice(slug, voice.name, group, folder, meta)


def replace_state(
    voice: UserVoice, write_state: Callable[[Path], None], revision: str
) -> UserVoice:
    """Write a rebuilt state for a voice and record the revision it was made with"""
    part = voice.state_path.with_name(f"{voice.slug}.part.safetensors")
    try:
        write_state(part)
        os.replace(part, voice.state_path)
    finally:
        part.unlink(missing_ok=True)
    meta = {**voice.meta, "model_revision": revision}
    _write_json(voice.meta_path, meta)
    return UserVoice(voice.slug, voice.name, voice.group, voice.folder, meta)


def delete_voice(voice: UserVoice) -> None:
    """Remove all files of a voice, the .json first so it is never half listed"""
    for suffix in (".json", ".safetensors", ".flac"):
        (voice.folder / f"{voice.slug}{suffix}").unlink(missing_ok=True)
