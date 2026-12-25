"""The GUI's engine switch, settings and "Your voices", with a fake player and engines"""

import os
import threading
import types

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QEvent, QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from test_gui_window import FakePlayer, split, wait_for  # noqa: E402

import kokorodoki.engines as engines_mod  # noqa: E402
import kokorodoki.gui.window as gui  # noqa: E402
from kokorodoki.engines import ENGINES, PARADEE_VOICES, POCKET_VOICES  # noqa: E402
from kokorodoki.engines.base import Chunk, CloningUnavailable, Voice  # noqa: E402
from kokorodoki.gui import clone as clone_mod  # noqa: E402
from kokorodoki.gui.core import (  # noqa: E402
    CONSENT_TEXT,
    STRETCH_TIP,
    engine_badges,
    engine_note,
    engine_settings,
    start_settings,
)
from kokorodoki.gui.core import ENGINES as GUI_ENGINES  # noqa: E402
from kokorodoki.player import EngineBusy  # noqa: E402


class FakeEngine:
    """An engine of the registry that makes silence"""

    def __init__(self, engine_id, language="a"):
        info = ENGINES[engine_id]
        self.id = engine_id
        self.name = info.name
        self.device = "cpu"
        self.sample_rate = 24000
        self.supports_speed = info.speed == "native"
        self.supports_cloning = info.cloning
        self.can_clone = False
        self.language = language
        self.model_name = info.model(language)
        self.user: list[str] = []
        self.cloned = []
        self.deleted = []
        self.ungated = False
        self.refuse = None

    def languages(self):
        return list(ENGINES[self.id].languages)

    def voice_language(self, voice):
        if voice in self.user:
            return self.language
        return engines_mod.voice_language(self.id, voice, self.language)

    def voices(self, language=None):
        ids = [*self.user, *ENGINES[self.id].voices]
        return [Voice(v, v, language or self.language) for v in ids]

    def synthesize(self, text, voice, speed):
        yield Chunk(np.zeros(240, dtype=np.float32), text, None)

    def enable_cloning(self, on_status=None):
        if self.refuse:
            raise CloningUnavailable(self.refuse)
        self.can_clone = True

    def ungated_copy(self):
        return self.ungated

    def delete_ungated_copy(self):
        self.ungated = False
        return 219_000_000

    def clone(self, path, name, language, consent=False, source="file"):
        assert consent is True
        self.cloned.append((path, name, language, source))
        voice = "user:" + name.lower()
        self.user.append(voice)
        return Voice(voice, name, language, True)

    def delete_user_voice(self, voice):
        self.deleted.append(voice)
        if voice in self.user:
            self.user.remove(voice)
            return True
        return False


class EnginePlayer(FakePlayer):
    """FakePlayer that changes engines like TTSPlayer"""

    def __init__(self, engine_id="kokoro"):
        super().__init__()
        self.engine = FakeEngine(engine_id)
        self.infer_lock = threading.Lock()
        self.release = threading.Event()
        self.release.set()
        self.busy = False
        self.changes = []

    def change_engine(
        self, engine_id, device, on_status=None, language=None, voice=None
    ):
        self.changes.append((engine_id, language, voice))
        if self.busy:
            raise EngineBusy(
                "An audio export is running; change the engine once it ends"
            )
        if on_status is not None:
            on_status(f"Loading {ENGINES[engine_id].name}")
        self.release.wait(5)
        self.engine = FakeEngine(engine_id, language or self.language)
        self.language = language or self.language
        self.voice = voice or self.engine.voices(self.language)[0].id
        return True

    def change_voice(self, voice, device, on_status=None):
        if self.engine.voice_language(voice) is None:
            return False
        self.voice = voice
        return True

    def change_language(self, code, device, voice=None, on_status=None):
        self.language = code
        self.engine.language = code
        return True


@pytest.fixture
def make_window(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "split_text_to_sentences", split)
    monkeypatch.setattr(gui, "hf_token_present", lambda: False)
    played = []
    monkeypatch.setattr(gui, "play_clip", lambda audio, rate: played.append(rate))
    gui.make_app()
    made = []

    # Every engine counts as installed, also where CI lacks the extras
    monkeypatch.setattr(engines_mod, "is_installed", lambda engine_id: True)

    def make(engine_id="kokoro", player=True, prefs=None, args=None):
        args = args or types.SimpleNamespace(
            language="a",
            voice="af_heart" if engine_id != "pocket" else "alba",
            speed=1.0,
            device=None,
            theme=None,
            engine=engine_id,
        )
        settings = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
        for key, value in (prefs or {}).items():
            settings.setValue(key, value)
        fake = EnginePlayer(engine_id) if player else None
        if fake is not None:
            fake.voice = args.voice
        win = gui.MainWindow(args, settings, ("Sans", "Serif"), player=fake)
        # Every engine is installed, and none needs a first download
        win.installed = {engine_id: True for engine_id in ENGINES}
        monkeypatch.setattr(win, "engine_downloaded", lambda engine_id: True)
        win.played = played
        win.show()
        made.append(win)
        return win

    yield make
    for win in made:
        win.quitting = True
        if win.add_dialog is not None:
            win.add_dialog.busy = False
            win.add_dialog.reject()
        win.close()
        win.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


# ----- Pure helpers -----


def test_start_settings_restore_the_saved_engine_language_and_voice():
    saved = {"engine": "pocket", "language/pocket": "f", "voice/pocket": "estelle"}
    installed = lambda engine_id: True  # noqa: E731
    assert start_settings(saved, "kokoro", "a", "af_heart", frozenset(), installed) == (
        "pocket",
        "f",
        "estelle",
    )
    # --engine on the command line wins, with that engine's saved language
    saved["language/paradee"] = "e"
    assert start_settings(
        saved, "paradee", "a", "af_heart", frozenset({"engine"}), installed
    ) == ("paradee", "e", "em_alex")
    # A saved engine that isn't installed gives Kokoro
    assert (
        start_settings(
            saved, "kokoro", "a", "af_heart", frozenset(), lambda e: e == "kokoro"
        )[0]
        == "kokoro"
    )
    # Unknown or mismatched values fall back to the engine's defaults
    bad = {"engine": "ghost", "voice/kokoro": "nobody"}
    assert start_settings(bad, "kokoro", "a", "af_heart", frozenset(), installed) == (
        "kokoro",
        "a",
        "af_heart",
    )


def test_engine_settings_keep_the_language_when_nothing_is_saved():
    assert engine_settings({}, "pocket", "f") == ("f", "estelle")
    # Paradee doesn't read Japanese: its first language
    assert engine_settings({}, "paradee", "j") == ("a", "af_heart")
    assert engine_settings({"voice/paradee": "bm_fable"}, "paradee", "a") == (
        "a",
        "af_heart",
    )
    assert engine_settings(
        {"language/paradee": "b", "voice/paradee": "bm_fable"}, "paradee", "a"
    ) == ("b", "bm_fable")


def test_engine_rows_say_not_installed_and_the_first_download():
    note, tip = engine_note("pocket", False, False, "219 MB")
    assert note == "Not installed" and "uv sync --inexact --extra pocket" in tip
    assert engine_note("paradee", True, False, "8.5 MB") == (
        "Downloads 8.5 MB the first time",
        "",
    )
    assert engine_note("paradee", True, True, "8.5 MB") == ("", "")
    kokoro, paradee, pocket = GUI_ENGINES
    assert engine_badges(kokoro, True, "GPU") == ["GPU"]
    assert engine_badges(kokoro, False, "") == []
    assert engine_badges(paradee, False, "") == ["CPU"]
    # Pocket runs on the GPU when there is one: only the loaded engine tells
    assert engine_badges(pocket, False, "") == ["Copies a voice"]
    assert engine_badges(pocket, True, "GPU") == ["GPU", "Copies a voice"]


# ----- Engine switch -----


def test_picking_an_engine_loads_it_in_the_worker(make_window):
    win = make_window()
    player = win.player
    player.release.clear()
    win.open_sheet()
    win.sheet.engine_rows["paradee"].click()
    wait_for(lambda: player.changes)
    # Loading: play is off and the sheet shows the row being loaded
    assert not win.can_play()
    assert win.pending_engine == "paradee"
    assert win.sheet.engine_rows["paradee"].isChecked()
    assert not win.sheet.engine_rows["pocket"].isEnabled()
    player.release.set()
    wait_for(lambda: not win.loading)
    assert player.changes == [("paradee", "a", "af_heart")]
    assert win.engine_id == "paradee" and win.pending_engine is None
    assert set(win.sheet.voice_rows) == {v for v in PARADEE_VOICES if v[0] == "a"}
    assert "Paradee ready" in win.status_text.text()
    assert win.prefs.value("engine") == "paradee"
    assert win.prefs.value("voice/paradee") == "af_heart"
    assert win.prefs.value("language/paradee") == "a"


def test_another_engine_learns_the_pace_again(make_window):
    win = make_window()
    win.rate.add(400, 10.0, 1.0)
    win.change_engine("paradee")
    wait_for(lambda: not win.loading)
    assert win.engine_id == "paradee" and win.rate.timed_chars == 0


def test_a_running_export_refuses_the_engine_change(make_window):
    win = make_window()
    win.player.busy = True
    win.change_engine("paradee")
    wait_for(lambda: not win.loading)
    assert win.engine_id == "kokoro"
    assert win.banner.isVisible() and "export" in win.banner.text.text()
    # The UI refuses at once while its own export runs
    win.player.changes.clear()
    win.export_stop = threading.Event()
    win.change_engine("paradee")
    assert win.player.changes == [] and not win.loading
    win.export_stop = None


def test_engines_not_installed_are_disabled(make_window):
    win = make_window()
    win.installed = {"kokoro": True, "paradee": False, "pocket": True}
    win.open_sheet()
    row = win.sheet.engine_rows["paradee"]
    assert not row.isEnabled()
    assert win.sheet.engine_notes["paradee"].text() == "Not installed"
    assert "--extra paradee" in row.toolTip()
    assert win.sheet.engine_rows["pocket"].isEnabled()


def test_the_voice_list_follows_the_engine_and_pocket_stretches(make_window):
    win = make_window("pocket")
    win.open_sheet()
    assert set(win.sheet.voice_rows) == set(POCKET_VOICES)
    assert win.sheet.add_button.isVisible()
    assert win.speed_slider.toolTip() == STRETCH_TIP
    win.change_engine("kokoro")
    wait_for(lambda: not win.loading)
    assert "af_heart" in win.sheet.voice_rows
    assert not win.sheet.add_button.isVisible()
    assert "Stretched" not in win.speed_slider.toolTip()


def test_switching_back_restores_each_engines_voice(make_window):
    win = make_window(prefs={"voice/paradee": "bf_isabella", "language/paradee": "b"})
    win.change_engine("paradee")
    wait_for(lambda: not win.loading)
    assert (win.language, win.voice) == ("b", "bf_isabella")


def test_saved_settings_choose_the_engine_at_start(make_window, monkeypatch):
    monkeypatch.setattr(engines_mod, "is_installed", lambda engine_id: True)
    prefs = {"engine": "pocket", "language/pocket": "f", "voice/pocket": "estelle"}
    win = make_window("kokoro", player=False, prefs=prefs)
    assert (win.engine_id, win.language, win.voice) == ("pocket", "f", "estelle")
    # --engine on the command line wins
    args = types.SimpleNamespace(
        language="a",
        voice="af_heart",
        speed=1.0,
        device=None,
        theme=None,
        engine="kokoro",
        chosen=frozenset({"engine"}),
    )
    win = make_window("kokoro", player=False, prefs=prefs, args=args)
    assert (win.engine_id, win.language, win.voice) == ("kokoro", "a", "af_heart")


def test_first_pocket_download_asks_about_cloning_once(make_window, monkeypatch):
    win = make_window()
    monkeypatch.setattr(win, "engine_downloaded", lambda engine_id: False)
    asked = []

    def choose(title, text, choices):
        asked.append(title)
        return "read"

    monkeypatch.setattr(win, "choose", choose)
    assert win.ask_cloning("pocket") == "read"
    assert win.ask_cloning("pocket") == "read"
    assert len(asked) == 1
    assert win.prefs.value("pocket/cloning") == "read"


def test_cloning_without_a_token_shows_the_steps_first(make_window, monkeypatch):
    win = make_window()
    monkeypatch.setattr(win, "engine_downloaded", lambda engine_id: False)
    monkeypatch.setattr(win, "choose", lambda *a: "cloning")
    shown = []

    def run_dialog(dialog):
        shown.append(dialog)
        return False

    monkeypatch.setattr(win, "run_dialog", run_dialog)
    assert win.ask_cloning("pocket") == "cancel"
    assert shown and isinstance(shown[0], clone_mod.AccessDialog)
    assert win.prefs.value("pocket/cloning") is None


# ----- Your voices -----


def open_dialog(win):
    win.open_add_voice()
    dialog = win.add_dialog
    assert dialog is not None
    return dialog


def test_the_token_steps_show_without_access(make_window, monkeypatch):
    win = make_window("pocket")
    dialog = open_dialog(win)
    assert dialog.page == 0 and dialog.access.isVisible()
    assert not dialog.make_button.isVisible()
    assert "hf auth login" in dialog.access.command.text()
    dialog.check_again()
    assert dialog.page == 0
    monkeypatch.setattr(gui, "hf_token_present", lambda: True)
    dialog.check_again()
    assert dialog.page == 1 and dialog.make_button.isVisible()


def test_consent_gates_make_voice(make_window, monkeypatch, tmp_path):
    monkeypatch.setattr(gui, "hf_token_present", lambda: True)
    win = make_window("pocket")
    dialog = open_dialog(win)
    assert dialog.consent.accessibleName() == CONSENT_TEXT
    requests = []
    dialog.make_requested.connect(requests.append)
    dialog.set_clip(str(tmp_path / "me.wav"), "file", 15.0, "me.wav")
    dialog.name.setText("Grandpa")
    assert not dialog.make_button.isEnabled()
    dialog.make()
    assert requests == []
    dialog.consent.setChecked(True)
    assert dialog.make_button.isEnabled()


def test_make_voice_clones_selects_and_plays_a_sample(
    make_window, monkeypatch, tmp_path
):
    monkeypatch.setattr(gui, "hf_token_present", lambda: True)
    win = make_window("pocket")
    engine = win.player.engine
    engine.ungated = True
    offered = []
    monkeypatch.setattr(win, "confirm", lambda *a: offered.append(a[0]) or True)
    dialog = open_dialog(win)
    dialog.set_clip(str(tmp_path / "me.wav"), "file", 15.0, "me.wav")
    dialog.name.setText("Grandpa")
    dialog.consent.setChecked(True)
    dialog.make_button.click()
    wait_for(lambda: win.add_dialog is None and not win.loading)
    assert engine.cloned == [(str(tmp_path / "me.wav"), "Grandpa", "a", "file")]
    assert win.voice == "user:grandpa" and win.player.voice == "user:grandpa"
    wait_for(lambda: win.played == [24000])
    # The ungated copy is offered for deletion once
    assert offered == ["Delete the copy without cloning?"] and not engine.ungated
    win.offer_ungated_delete("english")
    assert len(offered) == 1


def test_no_voice_is_copied_during_an_export(make_window, monkeypatch, tmp_path):
    monkeypatch.setattr(gui, "hf_token_present", lambda: True)
    win = make_window("pocket")
    engine = win.player.engine
    dialog = open_dialog(win)
    dialog.set_clip(str(tmp_path / "me.wav"), "file", 15.0, "me.wav")
    dialog.name.setText("Grandpa")
    dialog.consent.setChecked(True)
    win.export_stop = threading.Event()
    dialog.make()
    assert not engine.can_clone and engine.cloned == [] and not win.loading
    assert "export is running" in dialog.status.text()
    dialog.reject()
    win.add_dialog = None
    win.open_add_voice()
    assert win.add_dialog is None
    win.export_stop = None


def test_refused_access_goes_back_to_the_token_steps(
    make_window, monkeypatch, tmp_path
):
    monkeypatch.setattr(gui, "hf_token_present", lambda: True)
    win = make_window("pocket")
    win.player.engine.refuse = "no access"
    dialog = open_dialog(win)
    dialog.set_clip(str(tmp_path / "me.wav"), "file", 15.0, "me.wav")
    dialog.name.setText("Grandpa")
    dialog.consent.setChecked(True)
    dialog.make()
    wait_for(lambda: dialog.page == 0)
    assert "accept the terms" in dialog.access.status.text()
    assert win.add_dialog is dialog and not win.loading


def test_delete_asks_first(make_window, monkeypatch):
    win = make_window("pocket")
    engine = win.player.engine
    engine.user = ["user:grandpa"]
    win.player.voice = win.voice = "user:grandpa"
    answers = iter([False, True])
    monkeypatch.setattr(win, "confirm", lambda *a: next(answers))
    win.delete_voice("user:grandpa")
    assert engine.deleted == []
    win.delete_voice("user:grandpa")
    assert engine.deleted == ["user:grandpa"]
    # The voice in use went: the engine's first voice instead
    assert win.voice == "alba"
    assert "Deleted Grandpa" in win.status_text.text()


def test_preview_plays_a_users_voice(make_window):
    win = make_window("pocket")
    win.player.engine.user = ["user:grandpa"]
    win.preview_voice("user:grandpa")
    wait_for(lambda: win.played == [24000])
    wait_for(lambda: win.status_text.text() == "Ready")


class FakeStream:
    def __init__(self, seconds, rate, callback=None, **kwargs):
        self.callback = callback
        self.frames = int(seconds * rate)
        self.closed = False

    def start(self):
        block = np.full((self.frames, 1), 0.3, dtype=np.float32)
        self.callback(block, self.frames, None, None)

    def stop(self):
        pass

    def close(self):
        self.closed = True


def fake_sounddevice(seconds, rate=16000):
    streams = []

    def input_stream(**kwargs):
        stream = FakeStream(seconds, rate, **kwargs)
        streams.append(stream)
        return stream

    return types.SimpleNamespace(
        query_devices=lambda kind=None: {"default_samplerate": rate},
        InputStream=input_stream,
        streams=streams,
    )


def test_recording_with_sounddevice_becomes_the_clip(make_window, monkeypatch):
    import soundfile as sf

    monkeypatch.setattr(gui, "hf_token_present", lambda: True)
    win = make_window("pocket")
    dialog = open_dialog(win)
    dialog.sd = fake_sounddevice(12)
    dialog.start_recording()
    assert dialog.record_box.isVisible() and not dialog.record_button.isEnabled()
    assert "morning train" in dialog.read_text.text()
    dialog.tick_recording()
    assert dialog.meter.level == pytest.approx(0.3)
    assert dialog.countdown.text() == "00:12 of 00:30"
    dialog.stop_recording()
    path, source, seconds = dialog.clip
    assert source == "recorded" and seconds == pytest.approx(12)
    assert sf.info(path).duration == pytest.approx(12)
    assert dialog.sd.streams[0].closed
    dialog.reject()
    assert not os.path.exists(path)


def test_a_short_recording_is_refused_and_a_long_one_stops_itself(
    make_window, monkeypatch
):
    monkeypatch.setattr(gui, "hf_token_present", lambda: True)
    win = make_window("pocket")
    dialog = open_dialog(win)
    dialog.sd = fake_sounddevice(4)
    dialog.start_recording()
    dialog.stop_recording()
    assert dialog.clip is None
    assert "at least 10 seconds" in dialog.status.text()
    dialog.sd = fake_sounddevice(45)
    dialog.start_recording()
    # Full at 30 s: the next tick stops it
    dialog.tick_recording()
    assert dialog.recorder is None
    assert dialog.clip[2] == pytest.approx(30)


# ----- Review fixes -----


def test_no_test_reads_the_real_user_data_folder(private_data_folder):
    from kokorodoki.config import user_data_dir

    assert user_data_dir() == str(private_data_folder)


def test_a_language_from_the_command_line_beats_the_saved_engine():
    saved = {"engine": "pocket", "language/pocket": "f", "voice/pocket": "estelle"}
    installed = lambda engine_id: True  # noqa: E731
    # Pocket can't read Japanese: Kokoro, as the command line would
    assert start_settings(
        saved, "kokoro", "j", "jf_alpha", frozenset({"language"}), installed
    ) == ("kokoro", "j", "jf_alpha")
    # It can read French: the saved engine stays
    assert start_settings(
        saved, "kokoro", "f", "ff_siwis", frozenset({"language"}), installed
    ) == ("pocket", "f", "estelle")


def test_delete_waits_for_an_export_or_that_voices_sample(make_window, monkeypatch):
    win = make_window("pocket")
    engine = win.player.engine
    engine.user = ["user:grandpa"]
    monkeypatch.setattr(win, "confirm", lambda *a: True)
    win.export_stop = threading.Event()
    win.delete_voice("user:grandpa")
    assert engine.deleted == [] and "export" in win.banner.text.text()
    win.export_stop = None
    win.previewing = "user:grandpa"
    win.delete_voice("user:grandpa")
    assert engine.deleted == [] and "sample" in win.banner.text.text()
    win.previewing = None
    win.delete_voice("user:grandpa")
    assert engine.deleted == ["user:grandpa"]


def test_a_reading_or_engine_change_stops_a_sample(make_window, monkeypatch):
    win = make_window("pocket")
    stopped = []
    monkeypatch.setattr(gui, "stop_clip", lambda: stopped.append(1))
    win.sample_voice = "user:grandpa"
    win.set_text("One sentence. Two.", "t.txt")
    wait_for(lambda: win.analysis is not None and win.analysis.sentences)
    win.play_pause()
    assert stopped == [1] and win.sample_cancel.is_set()
    win.stop("")
    win.change_engine("kokoro")
    wait_for(lambda: not win.loading)
    assert stopped == [1, 1]
    # A sample made after it was cut doesn't play
    win.sample_voice = None
    win.play_sample((np.ones(10, dtype=np.float32), 24000), "user:grandpa")
    assert win.played == []


def test_a_broken_pocket_falls_back_to_kokoro_with_its_ocr_language(
    make_window, monkeypatch
):
    import sys

    from kokorodoki import run

    monkeypatch.setattr(engines_mod, "is_installed", lambda engine_id: True)
    prefs = {"engine": "pocket", "language/pocket": "de", "pocket/cloning": "read"}
    win = make_window("kokoro", player=False, prefs=prefs)
    assert (win.engine_id, win.language) == ("pocket", "de")
    # The Pocket module fails to import
    monkeypatch.setitem(sys.modules, "kokorodoki.engines.pocket", None)
    # An earlier test's import leaves it on the package, which `from` would find
    monkeypatch.delattr(engines_mod, "pocket", raising=False)
    loads = []

    def load_engine(engine_id, language, device, on_status=None):
        loads.append((engine_id, language))
        return FakeEngine(engine_id, language)

    monkeypatch.setattr(run, "load_engine", load_engine)
    languages = []
    monkeypatch.setattr(win.reader, "set_language", languages.append)
    win._load_engine("read")
    wait_for(lambda: win.player is not None)
    assert loads == [("kokoro", "a")]
    assert (win.engine_id, win.language, win.voice) == ("kokoro", "a", "af_heart")
    assert languages == ["a"]


def test_starting_on_pocket_asks_the_cloning_question(make_window, monkeypatch):
    monkeypatch.setattr(engines_mod, "is_installed", lambda engine_id: True)
    args = types.SimpleNamespace(
        language="a",
        voice="alba",
        speed=1.0,
        device=None,
        theme=None,
        engine="pocket",
        chosen=frozenset({"engine"}),
    )
    win = make_window("pocket", player=False, args=args)
    monkeypatch.setattr(win, "engine_downloaded", lambda engine_id: False)
    started = []
    monkeypatch.setattr(win, "_load_engine", lambda cloning="": started.append(cloning))
    asked = []
    monkeypatch.setattr(win, "choose", lambda title, *a: asked.append(title) or "read")
    win.load_engine()
    wait_for(lambda: started)
    assert asked == ["Copy voices with Pocket TTS?"] and started == ["read"]
    # Cancel starts on Kokoro instead
    win.prefs.remove("pocket/cloning")
    started.clear()
    monkeypatch.setattr(win, "choose", lambda *a: "cancel")
    win.load_engine()
    wait_for(lambda: started)
    assert win.engine_id == "kokoro" and started == [""]


def test_a_failed_stream_start_is_closed():
    class Stream(FakeStream):
        def start(self):
            raise RuntimeError("device busy")

    streams = []

    def input_stream(**kwargs):
        streams.append(Stream(1, 16000, **kwargs))
        return streams[-1]

    sd = types.SimpleNamespace(
        query_devices=lambda kind=None: {"default_samplerate": 16000},
        InputStream=input_stream,
    )
    recorder = clone_mod.Recorder(sd)
    with pytest.raises(RuntimeError):
        recorder.start()
    assert streams[0].closed and recorder.stream is None


def test_the_ungated_offer_runs_once_the_player_is_set(make_window, monkeypatch):
    win = make_window("kokoro", player=False)
    checked = []
    monkeypatch.setattr(win, "check_ungated", lambda: checked.append(win.player))
    win.on_loaded(EnginePlayer("pocket"))
    assert checked and checked[0] is win.player


def test_install_hints_give_both_commands():
    note, tip = engine_note("pocket", False, True, "219 MB")
    assert "uv sync --inexact --extra pocket" in tip
    assert '"kokorodoki[pocket] @ https://github.com/qorvyx/kokorodoki/' in tip
    assert "huggingface_hub hf auth login" in clone_mod.LOGIN_COMMAND
