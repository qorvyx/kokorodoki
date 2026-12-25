import importlib
import json
import sys
import threading
import time
import types
import weakref
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

import kokorodoki.engines as engines_mod
from kokorodoki.engines import voices as store

GATED = "hf://kyutai/pocket-tts/languages/{0}/model.safetensors@gated{0}"
UNGATED = "hf://kyutai/pocket-tts-without-voice-cloning/languages/{0}/model.safetensors@open{0}"


class FakeConfig:
    def __init__(self, name):
        self.name = name
        self.weights_path = GATED.format(name)
        self.weights_path_without_voice_cloning = UNGATED.format(name)
        self.default_temperature = 0.3
        self.default_eos_threshold = -4.0

    def model_copy(self, update):
        copy = FakeConfig(self.name)
        for key, value in update.items():
            setattr(copy, key, value)
        return copy


class FakeModel:
    """Records how it was loaded; reads 0.1 s per word"""

    loads: list = []
    sample_rate = 24000

    def __init__(self, name, weights, cloning):
        self.name = name
        self.weights = weights
        self.has_voice_cloning = cloning
        self.prompts = []
        FakeModel.loads.append((name, weights))

    @classmethod
    def load_model(cls, language):
        return cls(language, GATED.format(language), True)

    @classmethod
    def _from_pydantic_config_with_weights(cls, config, *args, origin=None):
        return cls(Path(origin).stem, config.weights_path, True)

    def get_state_for_audio_prompt(self, source, truncate=False):
        self.prompts.append(source)
        return {"source": str(source), "model": self.name}

    def generate_audio(self, state, text):
        return torch.ones(2400 * len(text.split()))

    def generate_audio_stream(self, state, text, stop=None):
        yield from self.generate_audio(state, text).split(1920)


def export_model_state(state, dest):
    Path(dest).write_text(json.dumps(state))


class FakePocketTts(types.ModuleType):
    """pocket_tts: taking a name from it sets one torch thread, as its import does"""

    def __getattr__(self, name):
        torch.set_num_threads(1)
        names = {"TTSModel": FakeModel, "export_model_state": export_model_state}
        if name not in names:
            raise AttributeError(name)
        return names[name]


def fake_pocket_tts(monkeypatch, configs):
    defaults = types.ModuleType("pocket_tts.default_parameters")
    defaults.DEFAULT_NOISE_CLAMP = None
    defaults.DEFAULT_SAMPLER_DECODE_STEPS = 1
    config = types.ModuleType("pocket_tts.utils.config")
    config.CONFIGS_DIR = configs
    config.load_config = lambda path: FakeConfig(Path(path).stem)
    for name, module in {
        "pocket_tts": FakePocketTts("pocket_tts"),
        "pocket_tts.default_parameters": defaults,
        "pocket_tts.utils": types.ModuleType("pocket_tts.utils"),
        "pocket_tts.utils.config": config,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "kokorodoki.engines.pocket", raising=False)


@pytest.fixture
def pocket(monkeypatch, tmp_path):
    """The pocket engine module imported against a fake pocket_tts"""
    threads = torch.get_num_threads()
    fake_pocket_tts(monkeypatch, tmp_path / "configs")
    FakeModel.loads = []
    # No real GPU in tests: one is faked where a test needs it
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    module = importlib.import_module("kokorodoki.engines.pocket")
    monkeypatch.setattr(module, "has_token", lambda: False)
    monkeypatch.setattr(module, "_cached", lambda path: False)
    yield module
    sys.modules.pop("kokorodoki.engines.pocket", None)
    torch.set_num_threads(threads)


def make(pocket, tmp_path, language="a", token=False, monkeypatch=None):
    """A loaded engine; with token, also with the cloning weights"""
    if token:
        monkeypatch.setattr(pocket, "has_token", lambda: True)
    engine = pocket.PocketEngine(root=tmp_path / "data")
    engine.load(language)
    if token:
        engine.enable_cloning()
    return engine


def test_import_keeps_the_torch_thread_count(monkeypatch, tmp_path):
    threads = torch.get_num_threads()
    target = 3 if threads != 3 else 2
    torch.set_num_threads(target)
    try:
        fake_pocket_tts(monkeypatch, tmp_path)
        importlib.import_module("kokorodoki.engines.pocket")
        assert torch.get_num_threads() == target
    finally:
        sys.modules.pop("kokorodoki.engines.pocket", None)
        torch.set_num_threads(threads)


def test_a_missing_pocket_package_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "pocket_tts", None)
    monkeypatch.delitem(sys.modules, "kokorodoki.engines.pocket", raising=False)
    with pytest.raises(engines_mod.EngineNotInstalled) as error:
        engines_mod.get_engine("pocket")
    assert "--extra pocket" in str(error.value)


@pytest.mark.parametrize(
    "language, model",
    [
        ("a", "english"),
        ("b", "english"),
        ("e", "spanish"),
        ("f", "french"),
        ("i", "italian"),
        ("p", "portuguese"),
        ("de", "german"),
        ("nl", "dutch"),
    ],
)
def test_languages_map_to_pocket_models(pocket, tmp_path, language, model):
    engine = make(pocket, tmp_path, language)
    assert engine.model.name == model
    assert engine.model_name == model


def test_languages_it_lacks_are_refused(pocket, tmp_path):
    engine = pocket.PocketEngine()
    for language in ("h", "j", "z"):
        assert language not in engine.languages()
        with pytest.raises(ValueError):
            engine.load(language)


def test_english_variants_share_one_model(pocket, tmp_path):
    engine = make(pocket, tmp_path, "a")
    british = engine.with_language("b")
    assert british.model is engine.model and british.language == "b"
    french = engine.with_language("f")
    assert french.model is not engine.model and french.model.name == "french"


def test_without_a_token_the_ungated_weights_load(pocket, tmp_path):
    engine = make(pocket, tmp_path)
    assert FakeModel.loads == [("english", UNGATED.format("english"))]
    assert not engine.can_clone


def test_a_token_alone_fetches_no_gated_weights(pocket, tmp_path, monkeypatch):
    monkeypatch.setattr(pocket, "has_token", lambda: True)
    engine = pocket.PocketEngine(root=tmp_path)
    engine.load("a")
    assert FakeModel.loads == [("english", UNGATED.format("english"))]
    assert not engine.can_clone
    statuses = []
    engine.enable_cloning(statuses.append)
    assert FakeModel.loads[-1] == ("english", GATED.format("english"))
    assert engine.can_clone and "219 MB" in statuses[0]


def test_cloning_weights_need_a_token(pocket, tmp_path):
    engine = make(pocket, tmp_path)
    with pytest.raises(pocket.CloningUnavailable) as error:
        engine.enable_cloning()
    assert "hf auth login" in str(error.value)
    assert len(FakeModel.loads) == 1


def test_refused_terms_say_so(pocket, tmp_path, monkeypatch):
    monkeypatch.setattr(pocket, "has_token", lambda: True)
    engine = make(pocket, tmp_path)
    # The real loader falls back to the ungated weights when access is refused
    monkeypatch.setattr(
        FakeModel,
        "load_model",
        classmethod(lambda cls, language: cls(language, "x", False)),
    )
    with pytest.raises(pocket.CloningUnavailable) as error:
        engine.enable_cloning()
    assert "accept the terms" in str(error.value)


def test_a_cached_ungated_copy_is_used_with_a_token(pocket, tmp_path, monkeypatch):
    monkeypatch.setattr(pocket, "has_token", lambda: True)
    monkeypatch.setattr(pocket, "_cached", lambda path: "without" in path)
    make(pocket, tmp_path)
    assert FakeModel.loads == [("english", UNGATED.format("english"))]


def test_fresh_for_only_when_the_model_differs(pocket, tmp_path):
    engine = make(pocket, tmp_path)
    assert engine.fresh_for("b") is None
    fresh = engine.fresh_for("f")
    assert fresh is not None and fresh.model is None and fresh.root == engine.root


def test_unknown_voice_folders_are_skipped(pocket, tmp_path):
    engine = make(pocket, tmp_path)
    store.save_voice(
        "pocket",
        "klingon",
        "worf",
        "a",
        lambda p: p.write_bytes(b"x"),
        np.zeros(10, np.float32),
        24000,
        source="file",
        revision="r",
        consent=True,
        root=tmp_path / "data",
    )
    assert [v for v in engine.voices() if v.user] == []


def test_a_recording_is_read_only_up_to_32_seconds(pocket, tmp_path):
    clip = write_clip(tmp_path / "long.wav", seconds=60, rate=8000)
    audio, rate = pocket.read_reference(clip)
    assert rate == 8000 and len(audio) == 32 * 8000
    resampled = pocket.to_model_rate(audio, rate, 24000)
    assert len(resampled) == pytest.approx(30 * 24000, abs=10)


class FakeCachedFile:
    """A file of the HF cache: a symlink to its blob, or a plain copy without symlinks"""

    def __init__(self, folder, name, blob, size=5000, symlink=True):
        self.file_path = folder / name
        self.blob_path = folder.parent / "blobs" / blob
        self.size_on_disk = size
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        if symlink:
            self.blob_path.parent.mkdir(parents=True, exist_ok=True)
            self.blob_path.write_bytes(b"x" * size)
            self.file_path.symlink_to(self.blob_path)
        else:
            # Windows without symlinks: the file is the data, no blob exists
            self.file_path.write_bytes(b"x" * size)


def fake_cache(monkeypatch, files):
    import huggingface_hub

    repo = types.SimpleNamespace(
        repo_id="kyutai/pocket-tts-without-voice-cloning",
        revisions=[types.SimpleNamespace(files=files)],
    )
    monkeypatch.setattr(
        huggingface_hub, "scan_cache_dir", lambda: types.SimpleNamespace(repos=[repo])
    )


def test_delete_ungated_removes_only_that_model(pocket, tmp_path, monkeypatch):
    snap = tmp_path / "hub" / "snapshots"
    model = FakeCachedFile(snap, "languages/english/model.safetensors", "m")
    voice = FakeCachedFile(snap, "languages/english/embeddings/alba.safetensors", "v")
    french = FakeCachedFile(snap, "languages/french/model.safetensors", "f")
    fake_cache(monkeypatch, [model, voice, french])
    assert pocket.delete_ungated("english") == 5000
    assert not model.file_path.exists() and not model.blob_path.exists()
    assert voice.file_path.exists() and french.blob_path.exists()


def test_delete_ungated_counts_plain_copies(pocket, tmp_path, monkeypatch):
    snap = tmp_path / "hub" / "snapshots"
    model = FakeCachedFile(
        snap, "languages/english/model.safetensors", "m", 7000, symlink=False
    )
    voice = FakeCachedFile(
        snap, "languages/english/embeddings/alba.safetensors", "v", symlink=False
    )
    fake_cache(monkeypatch, [model, voice])
    assert pocket.delete_ungated("english") == 7000
    assert not model.file_path.exists() and voice.file_path.exists()


def test_downloaded_gated_weights_are_used_without_a_token(
    pocket, tmp_path, monkeypatch
):
    monkeypatch.setattr(pocket, "_cached", lambda path: "pocket-tts/" in path)
    make(pocket, tmp_path)
    assert FakeModel.loads == [("english", GATED.format("english"))]


def test_non_commercial_voices_are_hidden(pocket, tmp_path):
    engine = make(pocket, tmp_path)
    ids = [voice.id for voice in engine.voices()]
    assert "alba" in ids and "estelle" in ids
    assert "cosette" not in ids and "jean" not in ids
    assert engine.voice_language("cosette") is None
    assert engines_mod.voice_languages("pocket", "jean") == ()


def test_built_in_voices_read_every_language(pocket, tmp_path):
    engine = make(pocket, tmp_path, "f")
    assert engine.voice_language("alba") == "f"
    assert {v.language for v in engine.voices("de")} == {"de"}
    assert engines_mod.voice_language("pocket", "alba", "f") == "f"
    assert engines_mod.voice_language("pocket", "alba", "h") == "a"
    assert engines_mod.consistent_settings("pocket", "f", "alba") == (
        "pocket",
        "f",
        "alba",
    )


def test_default_voices_per_language():
    assert engines_mod.default_voice("pocket", "a") == "alba"
    assert engines_mod.default_voice("pocket", "f") == "estelle"
    assert engines_mod.default_voice("pocket", "de") == "juergen"
    assert engines_mod.default_voice("pocket", "h") is None


def test_synthesize_reads_at_speed_one(pocket, tmp_path):
    engine = make(pocket, tmp_path)
    assert not engine.supports_speed
    chunks = list(engine.synthesize("Hello there friend.", "alba", 1.5))
    assert len(chunks) == 1
    assert chunks[0].audio.dtype == np.float32 and len(chunks[0].audio) == 7200
    assert chunks[0].words is None
    assert engine.model.prompts == ["alba"]
    list(engine.synthesize("Again.", "alba", 1.0))
    # The voice state is made once
    assert engine.model.prompts == ["alba"]
    assert list(engine.synthesize("  ", "alba", 1.0)) == []


def write_clip(path, seconds=2.0, rate=16000):
    sf.write(path, np.zeros(int(seconds * rate), dtype=np.float32), rate)
    return path


def test_clone_needs_consent(pocket, tmp_path, monkeypatch):
    engine = make(pocket, tmp_path, token=True, monkeypatch=monkeypatch)
    clip = write_clip(tmp_path / "me.wav")
    with pytest.raises(ValueError):
        engine.clone(clip, "Me", "a")
    assert store.list_voices("pocket", root=tmp_path / "data") == []


def test_clone_without_gated_weights_says_how_to_get_them(pocket, tmp_path):
    engine = make(pocket, tmp_path)
    clip = write_clip(tmp_path / "me.wav")
    with pytest.raises(pocket.CloningUnavailable) as error:
        engine.clone(clip, "Me", "a", consent=True)
    message = str(error.value)
    assert "huggingface.co/kyutai/pocket-tts" in message
    assert "hf auth login" in message
    assert engine.model.prompts == []


def test_cloned_voice_is_stored_and_found_again(pocket, tmp_path, monkeypatch):
    engine = make(pocket, tmp_path, token=True, monkeypatch=monkeypatch)
    clip = write_clip(tmp_path / "me.wav", seconds=40)
    voice = engine.clone(clip, "Grand Pa", "a", consent=True)
    assert voice.id == "user:grand_pa" and voice.user
    assert engine.voice_language("user:grand_pa") == "a"
    saved = store.find_voice("pocket", "grand_pa", "english", tmp_path / "data")
    assert saved.meta["consent"] is True
    assert saved.meta["model_revision"] == "gatedenglish"
    # The reference is cut at 30 s
    assert sf.info(saved.reference_path).duration == pytest.approx(30, abs=0.01)

    # A new process: the state file is loaded, not rebuilt
    again = pocket.PocketEngine(root=tmp_path / "data")
    again.load("b")
    assert "user:grand_pa" in [v.id for v in again.voices("b")]
    assert "user:grand_pa" not in [v.id for v in again.voices("f")]
    list(again.synthesize("Hi.", "user:grand_pa", 1.0))
    assert again.model.prompts == [saved.state_path]
    # From another language, the voice's own language
    french = again.with_language("f")
    assert french.voice_language("user:grand_pa") == "a"


def test_a_voice_from_other_weights_is_rebuilt(pocket, tmp_path, monkeypatch):
    engine = make(pocket, tmp_path, token=True, monkeypatch=monkeypatch)
    engine.clone(write_clip(tmp_path / "me.wav"), "me", "a", consent=True)
    saved = store.find_voice("pocket", "me", "english", tmp_path / "data")
    saved.meta_path.write_text(json.dumps({**saved.meta, "model_revision": "old"}))
    again = make(pocket, tmp_path, token=True, monkeypatch=monkeypatch)
    list(again.synthesize("Hi.", "user:me", 1.0))
    assert again.model.prompts == [saved.reference_path]
    rebuilt = store.find_voice("pocket", "me", "english", tmp_path / "data")
    assert rebuilt.meta["model_revision"] == "gatedenglish"


def test_registry_knows_cloned_voices(pocket, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "xdg"))
    monkeypatch.setattr(pocket, "has_token", lambda: True)
    engine = pocket.PocketEngine()
    engine.load("f")
    engine.enable_cloning()
    engine.clone(write_clip(tmp_path / "me.wav"), "me", "f", consent=True)
    assert engines_mod.voice_languages("pocket", "user:me") == ("f",)
    assert engines_mod.voice_languages("kokoro", "user:me") == ()
    assert engines_mod.voice_language("pocket", "user:me", "a") == "f"


class Player:
    def __init__(self, engine):
        import threading

        self.engine = engine
        self.language = "a"
        self.infer_lock = threading.Lock()


def test_console_clone_without_access_downloads_nothing(pocket, tmp_path, capsys):
    from kokorodoki import run

    engine = make(pocket, tmp_path)
    loads = list(FakeModel.loads)
    asked = []
    result = run.clone_voice(
        Player(engine), f"{tmp_path / 'me.wav'} me", lambda: None, asked.append
    )
    assert result is None and asked == []
    out = capsys.readouterr().out
    assert "huggingface.co/kyutai/pocket-tts" in out and "hf auth login" in out
    assert FakeModel.loads == loads


@pytest.mark.parametrize("answer, made", [("y", True), ("n", False), ("", False)])
def test_console_clone_asks_for_consent(pocket, tmp_path, monkeypatch, answer, made):
    from kokorodoki import run

    engine = make(pocket, tmp_path, token=True, monkeypatch=monkeypatch)
    clip = write_clip(tmp_path / "my voice.wav")
    stopped = []
    result = run.clone_voice(
        Player(engine), f'"{clip}" me', lambda: stopped.append(1), lambda q: answer
    )
    assert (result == "user:me") is made
    assert bool(stopped) is made
    assert bool(store.list_voices("pocket", root=tmp_path / "data")) is made


def test_console_clone_needs_a_cloning_engine(capsys):
    from kokorodoki import run

    engine = types.SimpleNamespace(name="Kokoro", supports_cloning=False)
    assert run.clone_voice(Player(engine), "a.wav me", lambda: None) is None
    assert "!engine pocket" in capsys.readouterr().out


def test_clone_arguments():
    from kokorodoki.run import parse_clone_args

    assert parse_clone_args("me.wav grandpa") == ("me.wav", "grandpa")
    assert parse_clone_args('"my file.wav" grandpa') == ("my file.wav", "grandpa")
    assert parse_clone_args("me.wav") is None
    assert parse_clone_args("") is None


def test_doki_keeps_the_language_for_shared_voices(monkeypatch):
    from kokorodoki import client

    monkeypatch.setattr(sys, "argv", ["doki", "--voice", "pocket:alba"])
    monkeypatch.setattr(client, "PORT", client.PORT)
    parsed = client.parse_args()
    assert (parsed[2], parsed[3]) == (None, "pocket:alba")


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["--engine", "pocket"], ("pocket", "a", "alba")),
        (["--engine", "pocket", "-l", "f"], ("pocket", "f", "estelle")),
        (["-l", "de", "-v", "pocket:alba"], ("pocket", "de", "alba")),
    ],
)
def test_pocket_command_lines(monkeypatch, argv, expected):
    from kokorodoki import args as args_mod

    monkeypatch.setattr(sys, "argv", ["kokorodoki", *argv])
    parsed = args_mod.parse_args()
    assert (parsed.engine, parsed.language, parsed.voice) == expected


def test_console_clone_offers_the_download_then_the_ungated_delete(
    pocket, tmp_path, monkeypatch
):
    from kokorodoki import run

    monkeypatch.setattr(pocket, "has_token", lambda: True)
    monkeypatch.setattr(pocket, "ungated_cached", lambda model: True)
    deleted = []
    monkeypatch.setattr(pocket, "delete_ungated", lambda m: deleted.append(m) or 0)
    engine = make(pocket, tmp_path)
    clip = write_clip(tmp_path / "me.wav")
    questions = []

    def ask(question):
        questions.append(question)
        return "y"

    assert run.clone_voice(Player(engine), f"{clip} me", lambda: None, ask) == "user:me"
    assert len(questions) == 3
    assert "219 MB" in questions[1] and "Delete" in questions[2]
    assert deleted == ["english"]


def test_console_clone_download_declined_makes_nothing(pocket, tmp_path, monkeypatch):
    from kokorodoki import run

    monkeypatch.setattr(pocket, "has_token", lambda: True)
    engine = make(pocket, tmp_path)
    answers = iter(["y", "n"])
    clip = write_clip(tmp_path / "me.wav")
    result = run.clone_voice(
        Player(engine), f"{clip} me", lambda: None, lambda q: next(answers)
    )
    assert result is None and len(FakeModel.loads) == 1


def test_clone_path_expands_home(monkeypatch, tmp_path):
    from kokorodoki.run import parse_clone_args

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("CLIPS", "clips")
    path, name = parse_clone_args("~/$CLIPS/me.wav me")
    assert Path(path) == tmp_path / "clips" / "me.wav" and name == "me"


def test_gui_groups_pocket_and_cloned_voices(pocket, tmp_path, monkeypatch):
    from kokorodoki.gui.core import voice_groups, voice_name

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "xdg"))
    monkeypatch.setattr(pocket, "has_token", lambda: True)
    engine = pocket.PocketEngine()
    engine.load("f")
    engine.enable_cloning()
    engine.clone(write_clip(tmp_path / "me.wav"), "Grand Pa", "f", consent=True)
    voices = engines_mod.engine_voices("pocket")
    assert voices[-1] == "user:grand_pa"
    groups = dict(voice_groups(voices, "f", engine_id="pocket"))
    assert groups["Your voices, 1"] == ["user:grand_pa"]
    assert "alba" in groups["Other voices, 25"]
    # Not French: only the built-in voices
    assert list(dict(voice_groups(voices, "de", engine_id="pocket"))) == [
        "Other voices, 25"
    ]
    assert voice_name("user:grand_pa") == "Grand Pa"
    assert voice_name("bill_boerst") == "Bill Boerst"


def test_wanting_cloning_fetches_the_gated_weights_first(pocket, tmp_path, monkeypatch):
    pocket.set_cloning_wanted(True)
    # No token: the ungated weights, nothing gated is tried
    make(pocket, tmp_path)
    assert FakeModel.loads == [("english", UNGATED.format("english"))]
    FakeModel.loads = []
    monkeypatch.setattr(pocket, "has_token", lambda: True)
    engine = make(pocket, tmp_path)
    assert FakeModel.loads == [("english", GATED.format("english"))]
    assert engine.can_clone
    # An ungated copy already on disk is used: 219 MB are never fetched twice
    FakeModel.loads = []
    monkeypatch.setattr(pocket, "_cached", lambda path: "without" in path)
    make(pocket, tmp_path)
    assert FakeModel.loads == [("english", UNGATED.format("english"))]


def test_ungated_copy_only_with_the_cloning_weights(pocket, tmp_path, monkeypatch):
    monkeypatch.setattr(pocket, "_cached", lambda path: "without" in path)
    engine = make(pocket, tmp_path)
    assert not engine.ungated_copy()
    engine = make(pocket, tmp_path, token=True, monkeypatch=monkeypatch)
    assert engine.ungated_copy()
    freed = []
    monkeypatch.setattr(
        pocket, "delete_ungated", lambda model: freed.append(model) or 5
    )
    assert engine.delete_ungated_copy() == 5 and freed == ["english"]


def test_delete_user_voice_removes_its_files(pocket, tmp_path, monkeypatch):
    engine = make(pocket, tmp_path, token=True, monkeypatch=monkeypatch)
    engine.clone(
        write_clip(tmp_path / "me.wav"), "me", "a", consent=True, source="recorded"
    )
    saved = store.find_voice("pocket", "me", "english", tmp_path / "data")
    assert saved.meta["source"] == "recorded"
    list(engine.synthesize("Hi.", "user:me", 1.0))
    assert engine.delete_user_voice("user:me")
    assert store.find_voice("pocket", "me", "english", tmp_path / "data") is None
    assert not saved.reference_path.exists() and "user:me" not in engine.states
    assert not engine.delete_user_voice("user:me")
    assert not engine.delete_user_voice("alba")


def test_failed_cloning_download_keeps_a_model(pocket, tmp_path, monkeypatch):
    engine = make(pocket, tmp_path)
    monkeypatch.setattr(pocket, "has_token", lambda: True)

    def fail(cls, language):
        raise OSError("network down")

    monkeypatch.setattr(FakeModel, "load_model", classmethod(fail))
    with pytest.raises(OSError):
        engine.enable_cloning()
    assert engine.model is not None and not engine.can_clone
    assert FakeModel.loads[-1] == ("english", UNGATED.format("english"))
    assert list(engine.synthesize("Hi there.", "alba", 1.0))


# ----- Device -----


class DeviceModel(FakeModel):
    """A fake model that moves between devices; the GPU can be made to run out"""

    def __init__(self, *args):
        super().__init__(*args)
        self.device = "cpu"
        self.moves = []
        self.full_on = set()

    def to(self, device):
        self.moves.append(device)
        if device == "cuda" and "to" in self.full_on:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20 MiB")
        self.device = device
        return self

    def generate_audio(self, state, text):
        if self.device == "cuda" and "generate" in self.full_on:
            raise torch.OutOfMemoryError("CUDA out of memory")
        assert state["device"] == self.device
        return super().generate_audio(state, text)

    def get_state_for_audio_prompt(self, source, truncate=False):
        state = super().get_state_for_audio_prompt(source, truncate)
        return {**state, "device": self.device}


@pytest.fixture
def gpu(monkeypatch, pocket):
    """A fake GPU, and DeviceModel as the loaded model"""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pocket, "free_cuda_cache", lambda: None)
    monkeypatch.setattr(pocket, "TTSModel", DeviceModel)
    return pocket


def test_pocket_loads_on_the_gpu_when_there_is_one(gpu, tmp_path):
    engine = gpu.PocketEngine(root=tmp_path)
    assert engine.device == "cuda"
    engine.load("a")
    assert engine.model.moves == ["cuda"] and engine.device == "cuda"
    assert len(list(engine.synthesize("one two", "alba", 1.0))[0].audio) == 4800


def test_pocket_stays_on_the_cpu_when_asked_or_without_a_gpu(
    gpu, monkeypatch, tmp_path
):
    engine = gpu.PocketEngine("cpu", root=tmp_path)
    engine.load("a")
    assert engine.model.moves == [] and engine.device == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    engine = gpu.PocketEngine("cuda", root=tmp_path)
    engine.load("a")
    assert engine.model.moves == [] and engine.device == "cpu"


def test_pocket_falls_back_to_the_cpu_when_loading_runs_out_of_gpu_memory(
    gpu, monkeypatch, tmp_path
):
    monkeypatch.setattr(DeviceModel, "__init__", _full("to"))
    engine = gpu.PocketEngine(root=tmp_path)
    engine.load("a")
    assert engine.device == "cpu" and engine.model.moves == ["cuda", "cpu"]
    assert list(engine.synthesize("one", "alba", 1.0))
    # Later languages load on the CPU too
    other = engine.with_language("f")
    assert other.device == "cpu" and other.model.moves == []


def test_pocket_reads_again_on_the_cpu_when_a_sentence_runs_out_of_gpu_memory(
    gpu, monkeypatch, tmp_path
):
    monkeypatch.setattr(DeviceModel, "__init__", _full("generate"))
    engine = gpu.PocketEngine(root=tmp_path)
    engine.load("a")
    assert engine.device == "cuda"
    chunks = list(engine.synthesize("one two", "alba", 1.0))
    # The voice state made on the GPU is made again on the CPU
    assert len(chunks[0].audio) == 4800 and engine.device == "cpu"
    assert engine.model.prompts == ["alba", "alba"]


def test_other_errors_on_the_gpu_are_not_hidden(gpu, monkeypatch, tmp_path):
    engine = gpu.PocketEngine(root=tmp_path)
    engine.load("a")

    def broken(state, text):
        raise RuntimeError("shape mismatch")

    monkeypatch.setattr(engine.model, "generate_audio", broken)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        list(engine.synthesize("one", "alba", 1.0))
    assert engine.device == "cuda"


def test_a_language_switch_keeps_the_device(gpu, tmp_path):
    engine = gpu.PocketEngine(root=tmp_path)
    engine.load("a")
    assert engine.with_language("b").device == "cuda"
    fresh = engine.fresh_for("f")
    assert fresh.device == "cuda"
    fresh.load("f")
    assert fresh.model.moves == ["cuda"]


def test_engines_sharing_a_model_follow_its_move_to_the_cpu(gpu, tmp_path):
    first = gpu.PocketEngine(root=tmp_path)
    first.load("a")
    second = first.with_language("b")
    assert second.model is first.model
    list(second.synthesize("one", "alba", 1.0))
    assert second.states["alba"]["device"] == "cuda"
    # The first engine runs out of GPU memory and moves the shared model
    first.model.full_on = {"generate"}
    list(first.synthesize("one", "alba", 1.0))
    assert first.device == "cpu"
    # The second rebuilds its GPU state on the CPU instead of failing
    assert len(list(second.synthesize("one two", "alba", 1.0))[0].audio) == 4800
    assert second.states["alba"]["device"] == "cpu"
    # And a later model loads on the CPU, not the full GPU
    fresh = second.fresh_for("f")
    assert fresh.device == "cpu"
    fresh.load("f")
    assert fresh.model.moves == []


def _full(where):
    """A DeviceModel __init__ whose GPU runs out of memory at where"""
    init = DeviceModel.__init__

    def __init__(self, *args):
        init(self, *args)
        self.full_on = {where}

    return __init__


# ----- Streaming -----


def frames(*runs):
    """1920-sample frames: (count, level) runs"""
    return [
        np.full(1920, level, np.float32) for count, level in runs for _ in range(count)
    ]


def test_share_words_follows_the_parts_word_counts(pocket):
    text = "One two three, four five."
    assert pocket.share_words(text, ["One two three,", "Four five."]) == [
        "One two three,",
        "four five.",
    ]
    # Parts reworded by the model still share out every word of the text
    shared = pocket.share_words(text, ["One two", "three four five six"])
    assert " ".join(shared).split() == text.split()


def test_group_words_cuts_at_a_pause_and_keeps_every_word(pocket):
    text = "one two three four five six seven eight"
    audio = frames((15, 0.5), (3, 0.0), (15, 0.5), (2, 0.0))
    pieces = list(pocket.group_words(iter(audio), text, 0.05, 24000))
    assert len(pieces) == 2
    # The cut keeps the pause with the first piece
    assert len(pieces[0][0]) == 18 * 1920
    assert sum(len(piece[0]) for piece in pieces) == len(audio) * 1920
    assert " ".join(piece[1] for piece in pieces) == text
    assert [piece[2:4] for piece in pieces] == [(True, False), (False, True)]
    assert all(piece[1] for piece in pieces)


def test_group_words_without_a_pause_cuts_at_the_quietest_frame(pocket):
    audio = frames((12, 0.5), (1, 0.2), (30, 0.5), (1, 0.2), (40, 0.5))
    pieces = list(pocket.group_words(iter(audio), "a b c d e", 0.05, 24000))
    # The first piece by FIRST_MAX_SECONDS, the next by PIECE_MAX_SECONDS
    assert [len(piece[0]) // 1920 for piece in pieces[:2]] == [13, 31]
    assert sum(len(piece[0]) for piece in pieces) == len(audio) * 1920


def test_a_short_tail_goes_with_the_piece_before(pocket):
    audio = frames((15, 0.5), (1, 0.0), (15, 0.5), (1, 0.0), (3, 0.5))
    pieces = list(pocket.group_words(iter(audio), "a b c d", 0.05, 24000))
    assert len(pieces) == 2 and len(pieces[1][0]) == 19 * 1920
    assert pieces[1][3] and " ".join(piece[1] for piece in pieces) == "a b c d"


def test_the_first_piece_is_sent_soon(pocket):
    pulled = []

    def stream():
        for frame in frames((8, 0.5), (1, 0.0), (40, 0.5), (1, 0.0), (20, 0.5)):
            pulled.append(frame)
            yield frame

    pieces = pocket.group_words(stream(), "a b c d e f g h", 0.065, 24000)
    first = next(pieces)
    # Sent once a frame after its pause came: 10 frames, 0.8 s
    assert len(first[0]) == 9 * 1920 and len(pulled) == 10
    assert first[2] and not first[3]


def speech(words: list[str], pace: float, rate: int, pause_every: int = 4):
    """1920-sample frames reading words at pace seconds a character, a pause every few words"""
    out = []
    for number, word in enumerate(words, 1):
        count = round((len(word) + 1) * pace * rate / 1920)
        out += [np.full(1920, 0.5, np.float32)] * count
        if number % pause_every == 0:
            out += [np.zeros(1920, np.float32)] * 3
    return out


@pytest.mark.parametrize("error", [0.9, 1.0, 1.1])
def test_words_are_shared_by_how_long_each_piece_is(pocket, error):
    text = (
        "This time it goes through all seven judges' reports in full, rather "
        "than only the problems the last judge named: every middle or severe "
        "stop is checked against the merge list"
    )
    words = text.split()
    audio = speech(words, 0.07, 24000)
    # The learnt pace, as seconds of audio a character, a bit off
    pace = len(audio) * 1920 / 24000 / (len(text) + 1) * error
    pieces = list(pocket.group_words(iter(audio), text, pace, 24000))
    assert len(pieces) > 3
    assert " ".join(p[1] for p in pieces).split() == words
    total = sum(p[4] for p in pieces)
    seconds = said = 0
    for piece in pieces:
        seconds += piece[4]
        said += len(piece[1].split())
        # Words keep up with the audio, within a few words
        assert abs(said - len(words) * seconds / total) <= 3
    # No piece takes a pile of words for a short time
    assert all(len(p[1].split()) / p[4] < 6 for p in pieces)


def test_the_pace_is_learnt_per_character(pocket, tmp_path):
    engine = make(pocket, tmp_path)
    # The fake reads 0.1 s a word, 3 characters with the space: 0.033 s each
    list(engine.synthesize("ab cd ef gh ij kl", "alba", 1.0))
    assert 0.03 < engine.pace < pocket.PACE


def test_a_long_sentence_is_streamed_in_pieces(pocket, tmp_path):
    engine = make(pocket, tmp_path)
    # 0.1 s a word: 60 words are 6 s, longer than PIECE_MAX_SECONDS
    text = " ".join(f"w{n}" for n in range(60))
    chunks = list(engine.synthesize(text, "alba", 1.0))
    assert len(chunks) > 1
    assert " ".join(chunk.text for chunk in chunks) == text
    assert sum(len(chunk.audio) for chunk in chunks) == 2400 * 60
    # Silence is trimmed only at the ends of the sentence
    assert [(c.trim_start, c.trim_end) for c in chunks] == (
        [(True, False)] + [(False, False)] * (len(chunks) - 2) + [(False, True)]
    )


class MidStreamModel(DeviceModel):
    """Runs out of GPU memory after a few frames"""

    def generate_audio_stream(self, state, text, stop=None):
        for number, frame in enumerate(super().generate_audio_stream(state, text)):
            if self.device == "cuda" and number == 3:
                raise torch.OutOfMemoryError("CUDA out of memory")
            yield frame


def test_running_out_of_gpu_memory_mid_sentence_goes_on_on_the_cpu(
    gpu, monkeypatch, tmp_path
):
    monkeypatch.setattr(gpu, "TTSModel", MidStreamModel)
    engine = gpu.PocketEngine(root=tmp_path)
    engine.load("a")
    monkeypatch.setattr(engine, "pieces", lambda text: ["one two three four", "five"])
    chunks = list(engine.synthesize("one two three four five", "alba", 1.0))
    # The cut part ends where the GPU stopped (no splice of two runs), the
    # next is read whole on the CPU, and every word is still counted
    assert sum(len(chunk.audio) for chunk in chunks) == 1920 * 3 + 2400
    assert (
        " ".join(chunk.text for chunk in chunks).split()
        == "one two three four five".split()
    )
    assert engine.device == "cpu" and engine.model.moves[-1] == "cpu"


class Held:
    """Stands in for a GPU tensor the failing stream still held"""


class HoldingModel(DeviceModel):
    """Runs out of GPU memory with a tensor in the failing frame"""

    held = None

    def generate_audio_stream(self, state, text, stop=None):
        if self.device == "cuda":
            tensor = Held()
            HoldingModel.held = weakref.ref(tensor)
            yield torch.full((1920,), 0.5)
            raise torch.OutOfMemoryError("CUDA out of memory")
        yield from super().generate_audio_stream(state, text)


def test_the_gpu_cache_is_freed_after_the_failed_streams_tensors(
    gpu, monkeypatch, tmp_path
):
    monkeypatch.setattr(gpu, "TTSModel", HoldingModel)
    engine = gpu.PocketEngine(root=tmp_path)
    engine.load("a")
    alive = []
    monkeypatch.setattr(
        gpu, "free_cuda_cache", lambda: alive.append(HoldingModel.held() is not None)
    )
    list(engine._frames("one two", "alba"))
    assert alive == [False]


def test_running_out_before_any_audio_reads_the_part_again_on_the_cpu(
    gpu, monkeypatch, tmp_path
):
    monkeypatch.setattr(DeviceModel, "__init__", _full("generate"))
    engine = gpu.PocketEngine(root=tmp_path)
    engine.load("a")
    chunks = list(engine.synthesize("one two", "alba", 1.0))
    assert sum(len(chunk.audio) for chunk in chunks) == 4800


class SlowModel(FakeModel):
    """Streams until stopped, a frame every 10 ms"""

    def generate_audio_stream(self, state, text, stop=None):
        import time

        self.streaming = True
        while not stop.is_set():
            time.sleep(0.01)
            yield torch.full((1920,), 0.5)
        self.streaming = False


def test_unload_stops_a_running_stream_before_dropping_the_model(
    pocket, monkeypatch, tmp_path
):
    monkeypatch.setattr(pocket, "TTSModel", SlowModel)
    engine = make(pocket, tmp_path)
    model = engine.model
    stream = engine._frames("one two", "alba")
    next(stream)
    # The consumer is gone, the producer still runs
    engine.unload()
    assert engine.model is None and model.streaming is False
    assert not pocket._STREAMS or all(stop.is_set() for stop in pocket._STREAMS)
    stream.close()


def test_enable_cloning_waits_for_the_model(pocket, monkeypatch, tmp_path):
    monkeypatch.setattr(pocket, "TTSModel", SlowModel)
    monkeypatch.setattr(pocket, "has_token", lambda: True)
    engine = make(pocket, tmp_path)
    engine.model.has_voice_cloning = False
    model = engine.model
    stream = engine._frames("one", "alba")
    next(stream)
    engine.enable_cloning()
    assert model.streaming is False and engine.can_clone
    stream.close()


class EndlessModel(FakeModel):
    """Makes a frame every 20 ms until stopped, like a long piece on the CPU"""

    stopped = None

    def generate_audio_stream(self, state, text, stop=None):
        EndlessModel.stopped = stop
        while not stop.wait(0.02):
            yield torch.ones(1920)


def test_a_stop_ends_the_piece_being_made(pocket, tmp_path):
    engine = make(pocket, tmp_path)
    engine.model.__class__ = EndlessModel
    stop = threading.Event()
    chunks = []
    reader = threading.Thread(
        target=lambda: chunks.extend(
            engine.synthesize("A sentence that never ends.", "alba", 1.0, stop=stop)
        )
    )
    reader.start()
    time.sleep(0.2)
    began = time.monotonic()
    stop.set()
    reader.join(2)
    assert not reader.is_alive() and time.monotonic() - began < 0.5
    assert chunks == []
    # The producer stopped too, and gave the model back
    assert EndlessModel.stopped.is_set()
    assert engine.model_lock.acquire(timeout=1)
    engine.model_lock.release()


def test_the_player_passes_its_stop_only_to_engines_that_take_it():
    from kokorodoki.player import TTSPlayer

    stop = threading.Event()
    calls = []

    class Plain:
        def synthesize(self, text, voice, speed):
            calls.append("plain")
            return iter(())

    class Stoppable:
        takes_stop = True

        def synthesize(self, text, voice, speed, stop=None):
            calls.append(stop)
            return iter(())

    TTSPlayer._synthesize(Plain(), "Hi.", "alba", 1.0, stop)
    TTSPlayer._synthesize(Stoppable(), "Hi.", "alba", 1.0, stop)
    assert calls == ["plain", stop]


def test_a_stopped_stream_waits_for_its_producer(pocket, monkeypatch, tmp_path):
    monkeypatch.setattr(pocket, "TTSModel", SlowModel)
    engine = make(pocket, tmp_path)
    stop = threading.Event()
    stream = engine._frames("one", "alba", stop)
    next(stream)
    stop.set()
    started = time.monotonic()
    list(stream)
    assert time.monotonic() - started < 0.15
    assert not pocket._PRODUCERS and engine.model.streaming is False


def _linger():
    time.sleep(0.2)


# Like pocket_tts's generation thread, which outlives the stream it feeds
_linger.__module__ = "pocket_tts.models.tts_model"


class LingeringModel(FakeModel):
    """Leaves a pocket_tts thread running after its stream ends"""

    thread = None

    def generate_audio_stream(self, state, text, stop=None):
        LingeringModel.thread = threading.Thread(target=_linger, daemon=True)
        LingeringModel.thread.start()
        yield torch.ones(1920)


def test_pocket_tts_threads_are_joined_after_a_normal_end(
    pocket, monkeypatch, tmp_path
):
    monkeypatch.setattr(pocket, "TTSModel", LingeringModel)
    engine = make(pocket, tmp_path)
    assert len(list(engine._frames("one", "alba"))) == 1
    assert not LingeringModel.thread.is_alive() and not pocket._PRODUCERS


def test_exit_stops_a_stream_nobody_closed(pocket, monkeypatch, tmp_path):
    monkeypatch.setattr(pocket, "TTSModel", SlowModel)
    engine = make(pocket, tmp_path)
    stream = engine._frames("one", "alba")
    next(stream)
    producers = list(pocket._PRODUCERS)
    pocket.end_streams()
    assert producers and not any(thread.is_alive() for thread in producers)
    assert engine.model.streaming is False
    stream.close()
