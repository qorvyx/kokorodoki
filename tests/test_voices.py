import json
import platform

import numpy as np
import pytest
import soundfile as sf

from kokorodoki.config import user_data_dir
from kokorodoki.engines import voices as store


def fake_state(path):
    path.write_bytes(b"state")


def save(tmp_path, name="Grandpa", group="english", **kw):
    options = {"source": "file", "revision": "r1", "consent": True, "root": tmp_path}
    options.update(kw)
    return store.save_voice(
        "pocket",
        group,
        name,
        "a",
        fake_state,
        np.zeros(24000, dtype=np.float32),
        24000,
        **options,
    )


def test_round_trip(tmp_path):
    voice = save(tmp_path)
    folder = tmp_path / "kokorodoki" / "voices" / "pocket" / "english"
    assert voice.folder == folder
    assert sorted(p.name for p in folder.iterdir()) == [
        "grandpa.flac",
        "grandpa.json",
        "grandpa.safetensors",
    ]
    meta = json.loads((folder / "grandpa.json").read_text())
    assert meta["name"] == "Grandpa" and meta["consent"] is True
    assert meta["source"] == "file" and meta["model_revision"] == "r1"
    assert meta["language"] == "a" and meta["created"]

    found = store.find_voice("pocket", "grandpa", "english", tmp_path)
    assert found is not None and found.name == "Grandpa"
    assert found.state_path.read_bytes() == b"state"
    assert [v.slug for v in store.list_voices("pocket", root=tmp_path)] == ["grandpa"]
    assert store.voice_groups("pocket", "grandpa", tmp_path) == ["english"]

    store.delete_voice(found)
    assert list(folder.iterdir()) == []
    assert store.list_voices("pocket", root=tmp_path) == []


def test_consent_is_required(tmp_path):
    with pytest.raises(ValueError):
        save(tmp_path, consent=False)
    assert not (tmp_path / "kokorodoki").exists()


def test_names_must_be_new_and_usable(tmp_path):
    save(tmp_path)
    with pytest.raises(ValueError):
        save(tmp_path, name="grandpa")
    with pytest.raises(ValueError):
        save(tmp_path, name="!!!")
    # The same name in another language is another voice
    save(tmp_path, group="french")
    assert store.voice_groups("pocket", "grandpa", tmp_path) == ["english", "french"]


def test_slugify():
    assert store.slugify(" Grand Pa! ") == "grand_pa"
    assert store.slugify("Ana-María") == "ana-mar_a"
    assert store.slugify("../etc") == "etc"


def test_find_refuses_unsafe_names(tmp_path):
    save(tmp_path)
    assert store.find_voice("pocket", "../english/grandpa", "english", tmp_path) is None


def test_incomplete_or_unconsented_voices_are_not_listed(tmp_path):
    voice = save(tmp_path)
    folder = voice.folder
    (folder / "half.safetensors").write_bytes(b"x")
    (folder / "nostate.json").write_text(json.dumps({"consent": True}))
    (folder / "noconsent.safetensors").write_bytes(b"x")
    (folder / "noconsent.json").write_text(json.dumps({"consent": False}))
    (folder / "broken.safetensors").write_bytes(b"x")
    (folder / "broken.json").write_text("{")
    assert [v.slug for v in store.list_voices("pocket", root=tmp_path)] == ["grandpa"]


def test_reference_is_mono_and_at_most_30_seconds(tmp_path):
    stereo = np.zeros((40 * 8000, 2), dtype=np.float32)
    voice = store.save_voice(
        "pocket",
        "english",
        "long",
        "a",
        fake_state,
        stereo,
        8000,
        source="file",
        revision="r",
        consent=True,
        root=tmp_path,
    )
    info = sf.info(voice.reference_path)
    assert info.channels == 1 and info.duration == pytest.approx(30)


def test_a_failed_state_leaves_nothing(tmp_path):
    def broken(path):
        path.write_bytes(b"half")
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        store.save_voice(
            "pocket",
            "english",
            "me",
            "a",
            broken,
            np.zeros(10, np.float32),
            24000,
            source="file",
            revision="r",
            consent=True,
            root=tmp_path,
        )
    folder = tmp_path / "kokorodoki" / "voices" / "pocket" / "english"
    assert list(folder.iterdir()) == []


@pytest.mark.skipif(platform.system() == "Windows", reason="Linux path")
def test_user_data_dir_linux(monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", "/xdg")
    assert user_data_dir() == "/xdg"
    assert str(store.voices_root()) == "/xdg/kokorodoki/voices"
    monkeypatch.delenv("XDG_DATA_HOME")
    assert user_data_dir().endswith("/.local/share")


def test_user_data_dir_windows(monkeypatch):
    import kokorodoki.config as config

    monkeypatch.setattr(config.platform, "system", lambda: "Windows")
    monkeypatch.setenv("LOCALAPPDATA", "C:\\Users\\me\\AppData\\Local")
    assert user_data_dir() == "C:\\Users\\me\\AppData\\Local"


@pytest.mark.parametrize("name", ["CON", "nul", "Aux", "com1", "LPT9", "prn"])
def test_windows_reserved_names_get_a_suffix(name):
    assert store.slugify(name) == f"{name.lower()}_voice"


def test_no_part_files_are_left(tmp_path):
    voice = save(tmp_path)

    def broken(path):
        path.write_bytes(b"half")
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        store.replace_state(voice, broken, "r2")
    leftovers = [p.name for p in voice.folder.iterdir() if ".part" in p.name]
    assert leftovers == []
    store.replace_state(voice, fake_state, "r2")
    assert json.loads(voice.meta_path.read_text())["model_revision"] == "r2"
    assert [p.name for p in voice.folder.iterdir() if ".part" in p.name] == []
