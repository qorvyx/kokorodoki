import os
import queue
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import kokorodoki.engines as engines_mod
import kokorodoki.player as player_mod
from kokorodoki.config import SAMPLE_RATE
from kokorodoki.engines import (
    Chunk,
    EngineInfo,
    EngineNotInstalled,
    Voice,
    get_engine,
    parse_voice,
)
from kokorodoki.memory import restart_argv
from kokorodoki.player import GenerationEnd, TTSPlayer
from kokorodoki.text import chunk_words, estimate_words

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "test_subtitle.srt"


class FakeEngine:
    """Reads each text as one chunk of 0.5 s, optionally with word times"""

    supports_speed = True
    supports_cloning = False

    def __init__(self, id="fake", sample_rate=SAMPLE_RATE, words=None, fail=False):
        self.id = id
        self.name = id.title()
        self.sample_rate = sample_rate
        self.words = words
        self.fail = fail
        self.device = "cpu"
        self.calls = []
        self.loaded = []
        self.unloaded = 0

    def load(self, language, on_status=None):
        if self.fail:
            raise RuntimeError("model download failed")
        self.loaded.append(language)

    def unload(self):
        self.unloaded += 1

    def languages(self):
        return ["a", "b"]

    def voices(self, language=None):
        voices = [Voice("alba", "Alba", "a"), Voice("bert", "Bert", "b")]
        return [v for v in voices if language is None or v.language == language]

    def voice_language(self, voice):
        return next((v.language for v in self.voices() if v.id == voice), None)

    def with_language(self, language):
        return self

    def synthesize(self, text, voice, speed):
        self.calls.append((text, voice, speed))
        audio = np.full(self.sample_rate // 2, 0.5, dtype=np.float32)
        yield Chunk(audio, text, self.words)


def make_player(engine):
    return TTSPlayer(engine, "a", "alba", 1.0, False)


def no_trim(monkeypatch):
    monkeypatch.setattr(player_mod, "trim_bounds", lambda audio, *a: (0, len(audio)))


def queued(player, sentences):
    audio_queue = queue.Queue()
    player.generate_audio(sentences, audio_queue=audio_queue)
    items = []
    while not isinstance(item := audio_queue.get_nowait(), GenerationEnd):
        items.append(item)
    return items


def test_estimate_words_shares_the_duration_by_characters():
    assert estimate_words("ab c", 1.0) == [("ab", 0.0, 0.6), ("c", 0.6, 1.0)]
    assert estimate_words("", 1.0) == []


def test_chunk_words_without_tokens_is_the_estimate():
    assert chunk_words("one two", None, 2.0) == estimate_words("one two", 2.0)


def test_a_fake_engine_reads_through_generate_audio(monkeypatch):
    no_trim(monkeypatch)
    engine = FakeEngine()
    items = queued(make_player(engine), ["One two.", "Three."])
    assert [index for index, _, _ in items] == [0, 1]
    assert engine.calls == [("One two.", "alba", 1.0), ("Three.", "alba", 1.0)]
    info = items[0][2]
    assert info.duration == 0.5 and info.word_count == 2 and info.voice == "alba"
    # No word times from the engine: shared out by characters
    assert info.words == estimate_words("One two.", 0.5)


def test_engine_word_times_are_shifted_by_the_trimmed_silence(monkeypatch):
    # 0.1 s trimmed from the start, 0.3 s kept
    monkeypatch.setattr(player_mod, "trim_bounds", lambda audio, *a: (2400, 9600))
    engine = FakeEngine(words=[("Hi", 0.05, 0.2), ("there", 0.2, 0.45)])
    (item,) = queued(make_player(engine), ["Hi there"])
    words = item[2].words
    assert [word for word, _, _ in words] == ["Hi", "there"]
    assert words[0] == ("Hi", 0.0, pytest.approx(0.1))
    assert words[1][1] == pytest.approx(0.1) and words[1][2] == pytest.approx(0.3)


def test_audio_of_another_rate_is_resampled(monkeypatch):
    no_trim(monkeypatch)
    (item,) = queued(make_player(FakeEngine(sample_rate=12000)), ["One."])
    assert abs(len(item[1]) - SAMPLE_RATE // 2) <= 2


def test_a_fake_engine_exports_a_wav(monkeypatch, tmp_path):
    no_trim(monkeypatch)
    out = tmp_path / "out.wav"
    player = make_player(FakeEngine())
    assert player.generate_audio_file(["One.", "Two."], str(out), lambda *a: None)
    audio, rate = sf.read(out, dtype="float32")
    assert rate == SAMPLE_RATE and len(audio) == SAMPLE_RATE


class CutEngine(FakeEngine):
    """Takes the player's stop, and is stopped while making the last sentence"""

    takes_stop = True

    def synthesize(self, text, voice, speed, stop=None):
        yield from super().synthesize(text, voice, speed)
        if text == "Two.":
            stop.set()


def test_an_export_stopped_in_its_last_sentence_is_not_saved(monkeypatch, tmp_path):
    no_trim(monkeypatch)
    out = tmp_path / "out.wav"
    player = make_player(CutEngine())
    assert not player.generate_audio_file(["One.", "Two."], str(out), lambda *a: None)
    assert not out.exists() and list(tmp_path.iterdir()) == []


def test_a_fake_engine_makes_srt_timed_audio(monkeypatch, tmp_path):
    no_trim(monkeypatch)
    monkeypatch.setattr(
        player_mod, "split_text_to_sentences", lambda text, lang, lines=True: [text]
    )
    out = tmp_path / "srt.wav"
    engine = FakeEngine()
    player = make_player(engine)
    assert player.generate_srt_timed_audio(str(FIXTURE), str(out))
    audio, rate = sf.read(out, dtype="float32")
    assert rate == SAMPLE_RATE and len(audio) > 0 and audio.any()
    assert engine.calls and all(voice == "alba" for _, voice, _ in engine.calls)


def test_voice_language_decides_a_voice_change(monkeypatch):
    engine = FakeEngine()
    player = make_player(engine)
    assert not player.change_voice("af_heart", None)
    assert player.change_voice("bert", None)
    assert (player.language, player.voice) == ("b", "bert")


def test_change_engine_loads_the_new_one(monkeypatch):
    old, new = FakeEngine("old"), FakeEngine("new")
    monkeypatch.setattr(engines_mod, "get_engine", lambda engine_id, device: new)
    player = make_player(old)
    assert player.change_engine("new", None)
    assert player.engine is new and old.unloaded == 1 and new.loaded == ["a"]
    assert (player.language, player.voice) == ("a", "alba")


def test_change_engine_keeps_the_old_engine_on_failure(monkeypatch):
    old, new = FakeEngine("old"), FakeEngine("new", fail=True)
    monkeypatch.setattr(engines_mod, "get_engine", lambda engine_id, device: new)
    player = make_player(old)
    player.change_voice("bert", None)
    with pytest.raises(RuntimeError, match="model download failed"):
        player.change_engine("new", None)
    assert player.engine is old
    # Unloaded for the new one, then loaded back
    assert old.unloaded == 1 and old.loaded == ["b"]
    assert (player.language, player.voice) == ("b", "bert")


def test_change_engine_to_the_current_one_does_nothing():
    engine = FakeEngine("kokoro")
    player = make_player(engine)
    assert player.change_engine("kokoro", None)
    assert player.engine is engine and engine.unloaded == 0


def test_parse_voice():
    assert parse_voice("af_heart", "kokoro") == ("kokoro", "af_heart")
    assert parse_voice("kokoro:af_heart", "other") == ("kokoro", "af_heart")
    # Not an engine prefix: the whole name is the current engine's voice
    assert parse_voice("user:grandpa", "kokoro") == ("kokoro", "user:grandpa")


def test_voice_option_takes_an_engine_prefix(monkeypatch):
    from kokorodoki import args as args_mod

    monkeypatch.setattr(sys, "argv", ["kokorodoki", "--voice", "kokoro:af_bella"])
    parsed = args_mod.parse_args()
    assert parsed.voice == "af_bella" and parsed.engine == "kokoro"


def test_a_missing_engine_package_says_how_to_install_it(monkeypatch):
    info = EngineInfo(
        "ghost",
        "Ghost TTS",
        "ghost_tts_missing.engine",
        "Ghost",
        "ghost_tts_missing",
        "ghost",
        ("a",),
        "native",
    )
    monkeypatch.setitem(engines_mod.ENGINES, "ghost", info)
    assert not engines_mod.is_installed("ghost")
    with pytest.raises(EngineNotInstalled) as error:
        get_engine("ghost")
    assert (
        str(error.value)
        == "Ghost TTS is not installed: uv sync --inexact --extra ghost (or uv tool "
        'install -p python3.12 "kokorodoki[ghost] @ '
        'https://github.com/qorvyx/kokorodoki/archive/refs/heads/master.zip")'
    )
    with pytest.raises(ValueError):
        get_engine("nope")


def test_restart_argv_keeps_the_engine():
    argv = ["kokorodoki", "--daemon", "--engine", "kokoro"]
    assert restart_argv(argv, "a", "af_heart", 1.0, "kokoro") == [
        "kokorodoki",
        "--daemon",
        "--engine",
        "kokoro",
        "--language",
        "a",
        "--voice",
        "af_heart",
        "--speed",
        "1.0",
    ]


@pytest.mark.parametrize("flag", ["--help", "--version", "--list-engines"])
def test_startup_flags_import_no_engine_module(flag):
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    code = (
        "import sys\nfrom kokorodoki import main\n"
        f"sys.argv = ['kokorodoki', '{flag}']\n"
        "try:\n    main.main()\nexcept SystemExit as e:\n    assert not e.code\n"
        "loaded = [m for m in ('kokorodoki.engines.kokoro', 'kokoro', 'torch')"
        " if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


# Phase 4b: Paradee, engine switches


class FakeParadee:
    """Stands in for paradee.Paradee: one tone per call, two timed words"""

    made = []

    def __init__(self, threads=1, g2p="paradee"):
        self.threads, self.g2p = threads, g2p
        self.calls = []
        FakeParadee.made.append(self)

    def with_timestamps(self, text, speed=1.0, voice="af_heart"):
        self.calls.append((text, speed, voice))
        audio = np.full(SAMPLE_RATE // 2, 0.5, dtype=np.float64)
        return audio, [("Bonjour", 0.0, 0.2), ("Marie", 0.2, 0.45)]


@pytest.fixture
def paradee_mod(monkeypatch):
    """kokorodoki.engines.paradee imported over a fake paradee package"""
    import importlib
    import types

    fake = types.ModuleType("paradee")
    fake.Paradee = FakeParadee
    fake.SAMPLE_RATE = SAMPLE_RATE
    FakeParadee.made = []
    monkeypatch.setitem(sys.modules, "paradee", fake)
    monkeypatch.delitem(sys.modules, "kokorodoki.engines.paradee", raising=False)
    module = importlib.import_module("kokorodoki.engines.paradee")
    yield module
    sys.modules.pop("kokorodoki.engines.paradee", None)


def test_paradee_loads_with_espeak_and_two_threads(paradee_mod):
    engine = get_engine("paradee")
    assert engine.device == "cpu" and engine.supports_speed
    engine.load("f")
    (model,) = FakeParadee.made
    assert (model.threads, model.g2p) == (2, "espeak")
    engine.unload()
    assert engine.model is None


def test_paradee_times_words_and_passes_speed_natively(paradee_mod):
    engine = get_engine("paradee")
    engine.load("f")
    (chunk,) = engine.synthesize("Bonjour Marie.", "ff_siwis", 1.5)
    assert engine.model.calls == [("Bonjour Marie.", 1.5, "ff_siwis")]
    assert chunk.audio.dtype == np.float32 and chunk.text == "Bonjour Marie."
    assert chunk.words == [("Bonjour", 0.0, 0.2), ("Marie", 0.2, 0.45)]


def test_paradee_voices_and_languages(paradee_mod):
    engine = get_engine("paradee")
    assert engine.languages() == ["a", "b", "e", "f", "h"]
    assert [v.id for v in engine.voices("h")] == ["hf_alpha", "hm_omega"]
    assert engine.voice_language("ff_siwis") == "f"
    assert engine.voice_language("em_alex") == "e"
    assert engine.voice_language("af_bella") is None
    assert engines_mod.voice_language("paradee", "bm_fable") == "b"
    assert engines_mod.default_voice("paradee", "a") == "af_heart"
    assert engines_mod.default_voice("paradee", "e") == "em_alex"
    assert engines_mod.default_voice("paradee", "j") is None


def test_paradee_words_reach_the_player(monkeypatch, paradee_mod):
    no_trim(monkeypatch)
    engine = get_engine("paradee")
    engine.load("f")
    player = TTSPlayer(engine, "f", "ff_siwis", 0.8, False)
    (item,) = queued(player, ["Bonjour Marie."])
    assert [w for w, _, _ in item[2].words] == ["Bonjour", "Marie"]
    assert engine.model.calls[0][1] == 0.8


def test_unloaded_paradee_says_so(paradee_mod):
    with pytest.raises(RuntimeError, match="not loaded"):
        next(get_engine("paradee").synthesize("Hi.", "af_heart", 1.0))


def test_missing_paradee_extra_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "paradee", None)
    monkeypatch.delitem(sys.modules, "kokorodoki.engines.paradee", raising=False)
    with pytest.raises(EngineNotInstalled) as error:
        get_engine("paradee")
    assert str(error.value) == (
        "Paradee is not installed: uv sync --inexact --extra paradee (or uv tool "
        'install -p python3.12 "kokorodoki[paradee] @ '
        'https://github.com/qorvyx/kokorodoki/archive/refs/heads/master.zip")'
    )


def test_doki_sends_the_engine_first():
    from kokorodoki.client import settings_commands

    assert settings_commands(None, "f", "ff_siwis", False, "paradee") == [
        "!engine paradee f ff_siwis"
    ]
    assert settings_commands(1.2, None, "pocket:user:me", False, "pocket") == [
        "!engine pocket user:me",
        "!speed 1.2",
    ]


@pytest.mark.parametrize(
    "argv, engine, language, voice",
    [
        (["--engine", "paradee"], "paradee", None, None),
        (["--voice", "kokoro:af_bella"], None, "a", "kokoro:af_bella"),
        (["--voice", "paradee:ff_siwis"], None, "f", "paradee:ff_siwis"),
        (["--engine", "paradee", "-v", "em_alex"], "paradee", "e", "em_alex"),
        # A plain voice: the daemon resolves it, no language is sent
        (["--voice", "af_bella"], None, None, "af_bella"),
        (["-l", "a", "--voice", "af_bella"], None, "a", "af_bella"),
    ],
)
def test_doki_engine_and_voice_options(monkeypatch, argv, engine, language, voice):
    from kokorodoki import client

    monkeypatch.setattr(sys, "argv", ["doki", *argv])
    monkeypatch.setattr(client, "PORT", client.PORT)
    parsed = client.parse_args()
    assert (parsed[6], parsed[2], parsed[3]) == (engine, language, voice)


@pytest.mark.parametrize(
    "argv",
    [
        ["--engine", "paradee", "--voice", "af_bella"],
        ["--engine", "kokoro", "--voice", "paradee:af_heart"],
        ["--voice", "kokoro:nobody"],
    ],
)
def test_doki_rejects_a_voice_its_engine_lacks(monkeypatch, argv):
    from kokorodoki import client

    monkeypatch.setattr(sys, "argv", ["doki", *argv])
    monkeypatch.setattr(client, "PORT", client.PORT)
    with pytest.raises(SystemExit):
        client.parse_args()


class SlowEngine(FakeEngine):
    """A fake whose calls wait for release, to keep a reading or export busy"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import threading

        self.release = threading.Event()
        self.started = threading.Event()
        self.in_call = 0
        self.busy_at_unload = None

    def synthesize(self, text, voice, speed):
        self.in_call += 1
        self.started.set()
        self.release.wait(5)
        self.in_call -= 1
        yield from super().synthesize(text, voice, speed)

    def unload(self):
        self.busy_at_unload = self.in_call
        super().unload()


def test_a_running_export_blocks_an_engine_change_untouched(monkeypatch, tmp_path):
    import threading

    from kokorodoki.player import EngineBusy

    no_trim(monkeypatch)
    old, new = SlowEngine("old"), FakeEngine("new")
    monkeypatch.setattr(engines_mod, "get_engine", lambda engine_id, device: new)
    player = make_player(old)
    results = []
    out = tmp_path / "x.wav"
    export = threading.Thread(
        target=lambda: results.append(
            player.generate_audio_file(["One.", "Two."], str(out), lambda *a: None)
        )
    )
    export.start()
    assert old.started.wait(2)
    assert player.exporting()
    with pytest.raises(EngineBusy, match="export is running"):
        player.change_engine("new", None)
    # Refused before anything was cancelled or unloaded
    assert player.engine is old and old.unloaded == 0 and new.loaded == []
    old.release.set()
    export.join(2)
    assert results == [True] and out.exists()


def test_an_export_starting_during_a_change_takes_the_new_engine(monkeypatch, tmp_path):
    import threading

    no_trim(monkeypatch)
    old, new = FakeEngine("old"), FakeEngine("new")
    loading, release = threading.Event(), threading.Event()

    def slow_load(language, on_status=None):
        loading.set()
        release.wait(5)
        new.loaded.append(language)

    new.load = slow_load
    monkeypatch.setattr(engines_mod, "get_engine", lambda engine_id, device: new)
    player = make_player(old)
    change = threading.Thread(target=player.change_engine, args=("new", None))
    change.start()
    assert loading.wait(2)
    results = []
    export = threading.Thread(
        target=lambda: results.append(
            player.generate_audio_file(
                ["One."], str(tmp_path / "x.wav"), lambda *a: None
            )
        )
    )
    export.start()
    release.set()
    change.join(2)
    export.join(2)
    assert results == [True] and old.calls == [] and new.calls


def test_change_engine_refuses_while_the_reading_is_still_stopping(monkeypatch):
    from kokorodoki.player import EngineBusy

    old, new = FakeEngine("old"), FakeEngine("new")
    monkeypatch.setattr(engines_mod, "get_engine", lambda engine_id, device: new)
    player = make_player(old)
    stopped = []
    monkeypatch.setattr(player, "stop_playback", lambda printm=True: stopped.append(1))
    monkeypatch.setattr(player, "wait_until_idle", lambda timeout: False)
    with pytest.raises(EngineBusy, match="still stopping"):
        player.change_engine("new", None)
    assert stopped == [1]
    assert player.engine is old and old.unloaded == 0 and new.loaded == []


def test_both_engines_failing_leaves_a_clear_no_engine_state(monkeypatch, tmp_path):
    import threading

    from kokorodoki.player import EngineLoadError

    old = FakeEngine("old")
    new = FakeEngine("new", fail=True)
    monkeypatch.setattr(engines_mod, "get_engine", lambda engine_id, device: new)
    player = make_player(old)

    def reload_fails(language, on_status=None):
        raise RuntimeError("disk full")

    old.load = reload_fails
    with pytest.raises(EngineLoadError) as error:
        player.change_engine("new", None)
    assert "model download failed" in str(error.value)
    assert "disk full" in str(error.value)
    assert player.engine.id == "none"
    # Every reading path reports it instead of crashing
    result = {"error": None}
    audio_queue = queue.Queue()
    # A new stop event, as speak() makes; the old one was set by the change
    player.generate_audio(["Hi."], threading.Event(), audio_queue, result)
    assert "No engine is loaded" in result["error"]
    assert not player.generate_audio_file(["Hi."], str(tmp_path / "x.wav"), print)
    assert "No engine is loaded" in player.export_error
    assert not player.change_voice("alba", None)
    assert not player.change_language("b", None)
    # A later change loads an engine again
    good = FakeEngine("good")
    monkeypatch.setattr(engines_mod, "get_engine", lambda engine_id, device: good)
    assert player.change_engine("good", None) and player.engine is good


def test_a_bad_engine_voice_is_refused_before_anything_stops(monkeypatch):
    from kokorodoki import run

    player = make_player(FakeEngine("kokoro"))
    stops, switches = [], []
    monkeypatch.setattr(player, "change_engine", lambda *a: switches.append(a))
    assert not run.switch_voice(
        player, "paradee:badvoice", None, lambda: stops.append(1)
    )
    assert not run.switch_voice(player, "nobody", None, lambda: stops.append(1))
    assert stops == [] and switches == []


def test_an_engine_voice_switches_the_engine_after_stopping(monkeypatch):
    from kokorodoki import run

    player = make_player(FakeEngine("kokoro"))
    paradee = FakeEngine("paradee")
    paradee.voices = lambda language=None: [Voice("ff_siwis", "ff_siwis", "f")]
    paradee.languages = lambda: ["f"]
    order = []
    monkeypatch.setattr(run, "engine_problem", lambda engine_id: None)
    monkeypatch.setattr(engines_mod, "get_engine", lambda engine_id, device: paradee)
    assert run.switch_voice(player, "paradee:ff_siwis", None, lambda: order.append(1))
    assert order == [1] and player.engine is paradee
    assert (player.language, player.voice) == ("f", "ff_siwis")


@pytest.mark.parametrize("engine_id", ["paradise", "ghost"])
def test_a_bad_engine_id_is_refused_before_anything_stops(monkeypatch, engine_id):
    from kokorodoki import run

    info = EngineInfo(
        "ghost",
        "Ghost TTS",
        "ghost_missing.engine",
        "Ghost",
        "ghost_missing",
        "ghost",
        ("a",),
        "native",
    )
    monkeypatch.setitem(engines_mod.ENGINES, "ghost", info)
    engine = FakeEngine("kokoro")
    player = make_player(engine)
    stops = []
    problem = run.switch_engine(player, engine_id, None, lambda: stops.append(1))
    assert problem and stops == [] and player.engine is engine
    if engine_id == "ghost":
        assert "uv sync --inexact --extra ghost" in problem
    else:
        assert "Unknown engine 'paradise'" in problem


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["--engine", "paradee", "-l", "f"], ("paradee", "f", "ff_siwis")),
        (
            ["--engine", "paradee", "-l", "f", "-v", "ff_siwis"],
            ("paradee", "f", "ff_siwis"),
        ),
        (["-l", "e", "-v", "paradee:em_alex"], ("paradee", "e", "em_alex")),
        (["-l", "f"], ("kokoro", "f", "ff_siwis")),
    ],
)
def test_voice_option_uses_the_chosen_engine(monkeypatch, argv, expected):
    from kokorodoki import args as args_mod

    monkeypatch.setattr(sys, "argv", ["kokorodoki", *argv])
    parsed = args_mod.parse_args()
    assert (parsed.engine, parsed.language, parsed.voice) == expected


@pytest.mark.parametrize(
    "argv",
    [
        ["--engine", "paradee", "--voice", "af_bella"],
        ["--engine", "paradee", "-l", "j"],
        ["--engine", "paradee", "-l", "a", "-v", "ff_siwis"],
    ],
)
def test_voice_option_rejects_what_the_engine_lacks(monkeypatch, argv):
    from kokorodoki import args as args_mod

    monkeypatch.setattr(sys, "argv", ["kokorodoki", *argv])
    with pytest.raises(SystemExit):
        args_mod.parse_args()


def test_a_memory_restart_argv_parses_with_paradee(monkeypatch):
    from kokorodoki import args as args_mod

    argv = restart_argv(
        ["kokorodoki", "--daemon", "--port", "5611"], "h", "hm_omega", 1.3, "paradee"
    )
    monkeypatch.setattr(sys, "argv", argv)
    parsed = args_mod.parse_args()
    assert (parsed.engine, parsed.language, parsed.voice, parsed.speed) == (
        "paradee",
        "h",
        "hm_omega",
        1.3,
    )


@pytest.fixture
def kokoro_mod(monkeypatch):
    """kokorodoki.engines.kokoro over a fake kokoro package (no torch, no model)"""
    import importlib
    import types

    class FakeModel:
        pass

    class FakePipeline:
        def __init__(self, lang_code, repo_id=None, model=None, device=None):
            self.lang_code = lang_code
            self.model = model if model is not None else FakeModel()

    fake = types.ModuleType("kokoro")
    fake.KPipeline = FakePipeline
    monkeypatch.setitem(sys.modules, "kokoro", fake)
    monkeypatch.delitem(sys.modules, "kokorodoki.engines.kokoro", raising=False)
    module = importlib.import_module("kokorodoki.engines.kokoro")
    yield module
    sys.modules.pop("kokorodoki.engines.kokoro", None)


def test_an_engine_change_frees_the_kokoro_model_of_every_language(
    monkeypatch, kokoro_mod
):
    import gc
    import weakref

    engine = kokoro_mod.KokoroEngine("cpu")
    engine.load("a")
    model = weakref.ref(engine.pipeline.model)
    player = TTSPlayer(engine, "a", "af_heart", 1.0, False)
    assert player.change_language("b", None)
    # The British variant shares the model
    assert player.engine is not engine and player.engine.pipeline.model is model()
    paradee = FakeEngine("paradee")
    monkeypatch.setattr(engines_mod, "get_engine", lambda engine_id, device: paradee)
    assert player.change_engine("paradee", None)
    # Still referenced, as start() does, yet the model is gone
    assert engine.pipeline is None
    gc.collect()
    assert model() is None


def test_a_broken_engine_package_is_not_called_missing(monkeypatch):
    def broken_import(name, *args, **kwargs):
        if name == "kokorodoki.engines.paradee":
            raise ImportError(
                "DLL load failed while importing onnxruntime_pybind11_state",
                name="onnxruntime.capi.onnxruntime_pybind11_state",
            )
        return real_import(name, *args, **kwargs)

    real_import = engines_mod.importlib.import_module
    monkeypatch.setattr(engines_mod.importlib, "import_module", broken_import)
    with pytest.raises(engines_mod.EngineLoadFailed) as error:
        get_engine("paradee")
    assert str(error.value) == (
        "Paradee failed to load: "
        "DLL load failed while importing onnxruntime_pybind11_state"
    )


@pytest.mark.parametrize(
    "current, language, voice, expected",
    [
        ("paradee", "f", "ff_siwis", ("paradee", "f", "ff_siwis")),
        ("kokoro", "f", "ff_siwis", ("kokoro", "f", "ff_siwis")),
        # No engine loaded: the engine that has the voice
        ("none", "a", "af_bella", ("kokoro", "a", "af_bella")),
        ("none", "x", "nobody", ("kokoro", "a", "af_heart")),
    ],
)
def test_restart_settings_are_always_accepted(
    monkeypatch, current, language, voice, expected
):
    from kokorodoki import args as args_mod

    settings = engines_mod.consistent_settings(current, language, voice)
    assert settings == expected
    engine, language, voice = settings
    argv = restart_argv(
        ["kokorodoki", "--daemon", "--engine", "paradee"], language, voice, 1.0, engine
    )
    monkeypatch.setattr(sys, "argv", argv)
    parsed = args_mod.parse_args()
    assert (parsed.engine, parsed.language, parsed.voice) == expected


class PerLanguageEngine(FakeEngine):
    """A model per language (like Pocket): another language needs a fresh engine"""

    def __init__(self, log, *args, **kwargs):
        super().__init__("pocketish", *args, **kwargs)
        self.log = log
        self.language = None

    def languages(self):
        return ["a", "b", "f"]

    def voices(self, language=None):
        return [Voice("alba", "Alba", language or self.language or "a")]

    def voice_language(self, voice):
        return self.language if voice == "alba" else None

    def load(self, language, on_status=None):
        if on_status is not None:
            on_status(f"Loading {language}")
        self.log.append(("load", language))
        self.language = language

    def unload(self):
        self.log.append(("unload", self.language))

    def fresh_for(self, language):
        same = {self.language, language} <= {"a", "b"}
        return None if same else PerLanguageEngine(self.log)


def test_a_language_with_its_own_model_swaps_models(monkeypatch):
    log = []
    engine = PerLanguageEngine(log)
    engine.load("a")
    player = make_player(engine)
    stops = []
    monkeypatch.setattr(player, "stop_playback", lambda printm=True: stops.append(1))
    statuses = []
    assert player.change_language("f", None, on_status=statuses.append)
    # The old model goes before the new one loads: never two in memory
    assert log == [("load", "a"), ("unload", "a"), ("load", "f")]
    assert stops and statuses == ["Loading f"]
    assert player.engine is not engine and player.language == "f"
    assert player.voice == "alba"


def test_a_language_sharing_the_model_keeps_the_reading(monkeypatch):
    log = []
    engine = PerLanguageEngine(log)
    engine.load("a")
    player = make_player(engine)
    monkeypatch.setattr(player, "stop_playback", lambda printm=True: 1 / 0)
    assert player.change_language("b", None)
    assert log == [("load", "a")] and player.language == "b"


def test_change_engine_loads_the_voice_language_straight_away(monkeypatch):
    log = []
    monkeypatch.setattr(
        engines_mod, "get_engine", lambda engine_id, device=None: PerLanguageEngine(log)
    )
    player = make_player(FakeEngine("kokoro"))
    player.change_engine("pocketish", None, language="f", voice="alba")
    assert log == [("load", "f")]
    assert (player.language, player.voice) == ("f", "alba")


def test_switch_voice_passes_the_voice_language(monkeypatch):
    from kokorodoki import run

    calls = []
    player = make_player(FakeEngine("kokoro"))
    monkeypatch.setattr(run, "voice_language", lambda e, v, lang=None: "f")
    monkeypatch.setattr(run, "engine_problem", lambda e: None)
    monkeypatch.setattr(
        player, "change_engine", lambda *a, **kw: calls.append(a) or True
    )
    monkeypatch.setattr(player, "change_voice", lambda *a: True)
    assert run.switch_voice(player, "pocket:user:fr", None, lambda: None)
    assert calls == [("pocket", None, None, "f", "user:fr")]


@pytest.mark.parametrize(
    "argv, chosen",
    [
        ([], set()),
        (["--engine", "paradee"], {"engine"}),
        (["-l", "f"], {"language"}),
        (["-v", "pocket:alba"], {"voice"}),
    ],
)
def test_args_record_what_the_command_line_chose(monkeypatch, argv, chosen):
    from kokorodoki import args as args_mod

    monkeypatch.setattr(sys, "argv", ["kokorodoki", "--gui", *argv])
    parsed = args_mod.parse_args()
    assert parsed.chosen == chosen
    assert parsed.language


# ----- Final review fixes -----


def test_change_engine_waits_for_a_cpu_sentence_to_finish(monkeypatch):
    from kokorodoki import player as player_module

    old, new = FakeEngine("old"), FakeEngine("new")
    monkeypatch.setattr(engines_mod, "get_engine", lambda engine_id, device: new)
    player = make_player(old)
    waits = []

    def wait_until_idle(timeout):
        waits.append(timeout)
        return len(waits) > 1

    monkeypatch.setattr(player, "wait_until_idle", wait_until_idle)
    statuses = []
    player.change_engine("new", None, statuses.append)
    assert waits[1] == player_module.SLOW_STOP_TIMEOUT and player.engine is new
    assert "sentence being made" in statuses[0]
    # On the GPU nothing runs long: no second wait
    waits.clear()
    old.device = "cuda"
    player = make_player(old)
    monkeypatch.setattr(
        player, "wait_until_idle", lambda timeout: waits.append(timeout) and False
    )
    with pytest.raises(player_module.EngineBusy):
        player.change_engine("new", None)
    assert waits[1] == 0


@pytest.mark.parametrize(
    "arg, expected",
    [
        ("pocket", ("pocket", None, None)),
        ("pocket f", ("pocket", "f", None)),
        ("pocket f estelle", ("pocket", "f", "estelle")),
        ("pocket user:grandpa", ("pocket", None, "user:grandpa")),
        ("pocket pocket:alba de", ("pocket", "de", "alba")),
        ("", ("", None, None)),
    ],
)
def test_engine_command_arguments(arg, expected):
    from kokorodoki.run import parse_engine_args

    assert parse_engine_args(arg) == expected


class SwitchPlayer:
    """Records what switch_engine asks of the player"""

    def __init__(self, engine_id="kokoro", language="a"):
        self.engine = types.SimpleNamespace(id=engine_id)
        self.language = language
        self.calls = []

    def change_engine(self, engine_id, device, on_status, language, voice):
        self.calls.append(("engine", engine_id, language, voice))

    def change_language(self, language, device, voice=None, on_status=None):
        self.calls.append(("lang", language, voice))
        return True

    def change_voice(self, voice, device, on_status=None):
        self.calls.append(("voice", voice))
        return True


def test_engine_switch_loads_straight_in_the_language_and_voice(monkeypatch):
    from kokorodoki import run

    monkeypatch.setattr(run, "engine_problem", lambda engine_id: None)
    player = SwitchPlayer()
    stops = []
    assert (
        run.switch_engine(player, "pocket", None, lambda: stops.append(1), None, "f")
        is None
    )
    assert player.calls == [("engine", "pocket", "f", None)] and stops == [1]
    player = SwitchPlayer()
    run.switch_engine(player, "paradee", None, lambda: None, None, None, "em_alex")
    assert player.calls == [("engine", "paradee", "e", "em_alex")]
    # Checked before anything stops
    player = SwitchPlayer()
    problem = run.switch_engine(player, "paradee", None, stops.append, None, "j")
    assert "doesn't read Japanese" in problem and player.calls == []
    problem = run.switch_engine(
        player, "paradee", None, stops.append, None, "f", "em_alex"
    )
    assert "no voice 'em_alex' for French" in problem and player.calls == []
    # The same engine: only the language (Pocket stops to swap models)
    player = SwitchPlayer("pocket")
    stops.clear()
    run.switch_engine(
        player, "pocket", None, lambda: stops.append(1), None, "f", "estelle"
    )
    assert player.calls == [("lang", "f", "estelle")] and stops == [1]
    player = SwitchPlayer("pocket")
    run.switch_engine(player, "pocket", None, lambda: None, None, None, "anna")
    assert player.calls == [("voice", "anna")]


def test_a_pocket_language_change_needs_a_reload():
    from kokorodoki.run import needs_reload

    pocket = SwitchPlayer("pocket")
    assert needs_reload(pocket, "f") and not needs_reload(pocket, "b")
    assert not needs_reload(SwitchPlayer("kokoro"), "f")


def test_another_engines_voice_says_which_engine(monkeypatch):
    from kokorodoki.run import unknown_voice

    player = SwitchPlayer("pocket")
    assert unknown_voice(player, "af_heart") == (
        "Voice af_heart is a Kokoro voice; use kokoro:af_heart"
    )
    assert unknown_voice(player, "nobody") == "Invalid voice."


def test_the_daemon_memory_limit_follows_the_engine(capsys):
    from kokorodoki.config import DEFAULT_MAX_MEMORY
    from kokorodoki.run import announce_limit, daemon_memory_limit

    gpu = types.SimpleNamespace(device="cuda")
    cpu = types.SimpleNamespace(device="cpu")
    assert daemon_memory_limit(None, gpu) == 0
    assert daemon_memory_limit(None, cpu) == DEFAULT_MAX_MEMORY
    # --max-memory stays whatever the engine
    assert daemon_memory_limit(1200, gpu) == 1200
    assert daemon_memory_limit(None, cpu, readable=False) == 0
    limit = announce_limit(0, daemon_memory_limit(None, gpu))
    assert capsys.readouterr().out == ""
    limit = announce_limit(limit, daemon_memory_limit(None, cpu))
    assert f"above {DEFAULT_MAX_MEMORY} MB" in capsys.readouterr().out
    announce_limit(limit, 0)
    assert "No memory limit" in capsys.readouterr().out


def test_inner_pieces_of_a_streamed_sentence_keep_their_silence():
    audio = np.concatenate([np.zeros(4800), np.full(4800, 0.5), np.zeros(4800)])
    audio = audio.astype(np.float32)
    engine = FakeEngine()
    whole, _ = TTSPlayer._prepare(engine, Chunk(audio, "hi"))
    inner, _ = TTSPlayer._prepare(
        engine, Chunk(audio, "hi", trim_start=False, trim_end=False)
    )
    assert len(whole) < len(audio) and len(inner) == len(audio)
