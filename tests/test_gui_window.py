"""A few checks of the Qt window with a fake player: no model, no audio device"""

import os
import re
import sys
import threading
import time
import types

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QEvent, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QMenu  # noqa: E402

import kokorodoki.gui.window as gui  # noqa: E402

TEXT = "The first sentence. The second one! A third?\n\nThe fourth, after a gap."


class FakeAudio:
    def __init__(self):
        self.playing = True

    def close(self):
        pass


class FakePlayer:
    """Plays nothing; reports a sentence and waits until stopped"""

    def __init__(self):
        self.language = "a"
        self.voice = "af_heart"
        self.nltk_language = "english"
        self.speed = 1.0
        self.device_error = None
        self.fail = None
        self.audio_player = FakeAudio()
        self.stop_event = threading.Event()
        self.engine = types.SimpleNamespace(
            device="cpu", voice_language=lambda voice: voice[0]
        )
        self.spoken = []
        self.regenerated = 0
        self.position = None
        self.export_error = None

    @property
    def paused(self):
        return not self.audio_player.playing

    def pause_playback(self):
        self.audio_player.playing = False

    def resume_playback(self):
        self.audio_player.playing = True

    def stop_playback(self, printm=True):
        self.stop_event.set()

    def speak(
        self,
        sentences,
        console_mode=True,
        on_sentence=None,
        start_paused=False,
        stop_event=None,
    ):
        self.stop_event = stop = stop_event or threading.Event()
        self.spoken.append(list(sentences))
        if self.fail:
            self.device_error = self.fail
            return False
        on_sentence(0)
        stop.wait(10)
        return True

    def back_sentence(self):
        pass

    def skip_sentence(self):
        pass

    def change_speed(self, speed):
        self.speed = speed
        return True

    def change_voice(self, voice, device):
        self.voice = voice
        return True

    def regenerate(self):
        self.regenerated += 1
        return True

    def chunk_position(self):
        return self.position

    def generate_audio_file(self, sentences, path, on_progress=None, stop_event=None):
        on_progress(0, len(sentences))
        with open(path, "wb") as file:
            file.write(b"RIFF")
        on_progress(len(sentences), len(sentences))
        return True

    def wait_until_idle(self, timeout):
        return True

    def exporting(self):
        return False


def split(text, language):
    """Stands in for nltk, whose data CI doesn't download"""
    return [part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part]


def wait_for(condition, timeout=5.0):
    app = QApplication.instance()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return
        time.sleep(0.005)
    raise AssertionError("condition not met in time")


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "split_text_to_sentences", split)
    gui.make_app()
    args = types.SimpleNamespace(
        language="a", voice="af_heart", speed=1.0, device=None, theme=None
    )
    prefs = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    win = gui.MainWindow(args, prefs, ("Sans", "Serif"), player=FakePlayer())
    win.show()
    # Focus only moves inside an active window; the tests that type wait for it
    win.activateWindow()
    QApplication.processEvents()
    yield win
    win.quitting = True
    win.stop("")
    win.close()
    # Deleted now, so later style changes don't repolish old windows
    win.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def press(win, key, text=""):
    focus = QApplication.focusWidget() or win
    QApplication.sendEvent(
        focus,
        QKeyEvent(QKeyEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, text),
    )


def load(win):
    win.set_text(TEXT, "test.txt")
    wait_for(lambda: win.analysis is not None and win.analysis.sentences)


def test_play_highlights_sentences_from_the_player_signal(window):
    load(window)
    assert window.analysis.sentences == split(TEXT, "english")
    window.play_pause()
    wait_for(lambda: window.current == 0 and window.state() == "playing")
    assert window.pane.isReadOnly()
    start, end = window.analysis.spans[0]
    assert window.pane.current == (start, end)
    assert "Sentence 1" in window.where.text()


def test_pause_state_comes_from_the_player(window):
    load(window)
    window.play_pause()
    wait_for(lambda: window.state() == "playing")
    window.play_pause()
    assert window.player.paused and window.state() == "paused"
    # The text stays locked while paused, so Space resumes instead of typing
    window.pane.setFocus()
    wait_for(window.pane.hasFocus)
    press(window, Qt.Key.Key_Space, " ")
    assert window.state() == "playing"
    assert window.pane.toPlainText() == TEXT


def test_space_types_while_editing(window):
    window.pane.setFocus()
    wait_for(window.pane.hasFocus)
    press(window, Qt.Key.Key_A, "a")
    press(window, Qt.Key.Key_Space, " ")
    assert window.pane.toPlainText() == "a "
    assert window.state() == "idle"
    press(window, Qt.Key.Key_Escape)
    assert not window.pane.hasFocus()


def test_jump_and_stop(window):
    load(window)
    window.jump_to(2)
    wait_for(lambda: window.current == 2)
    assert window.player.spoken[-1] == window.analysis.sentences[2:]
    window.stop("Stopped")
    assert window.state() == "idle" and window.current is None
    assert not window.pane.isReadOnly()


def test_device_error_shows_the_banner(window):
    load(window)
    window.player.fail = "No audio output device found (no devices)"
    window.play_pause()
    wait_for(lambda: not window.session_active)
    assert window.banner.isVisible()
    assert window.banner.title.text() == "No sound output found"
    assert not window.map_row.isVisible()


def test_theme_switch_is_saved(window):
    assert gui.TOKENS["surface"] == gui.THEMES["evening"]["surface"]
    window.switch_theme()
    assert gui.TOKENS["surface"] == gui.THEMES["morning"]["surface"]
    assert window.prefs.value("theme") == "morning"


def reading_font(win):
    block = win.pane.document().firstBlock().blockFormat()
    font = win.pane.font()
    return font.family(), font.pixelSize(), block.lineHeight()


def test_theme_switch_keeps_the_reading_font(window):
    load(window)
    window.set_text_size("larger")
    before = reading_font(window)
    assert before == ("Serif", 26, round(26 * 1.7))
    window.switch_theme()
    assert reading_font(window) == before
    assert window.pane.document().defaultFont().pixelSize() == 26


def test_stop_drops_a_start_waiting_for_the_split(window):
    window.pane.set_plain_text(TEXT)
    window.play_pause()
    assert window.pending_start is not None
    window.stop("Stopped")
    assert window.pending_start is None
    wait_for(lambda: window.analysis is not None and window.analysis.sentences)
    QApplication.processEvents()
    assert window.state() == "idle" and window.player.spoken == []


def test_typing_drops_a_start_waiting_for_the_split(window):
    window.pane.set_plain_text(TEXT)
    window.play_pause()
    window.pane.insertPlainText(" More.")
    assert window.pending_start is None
    assert window.status_text.text() == "Ready"


def test_a_stop_before_playback_starts_is_kept(window):
    load(window)
    gate = threading.Event()
    # Stands in for the last playback, still ending
    window.worker = threading.Thread(target=gate.wait, daemon=True)
    window.worker.start()
    window.start_from(0)
    worker = window.worker
    window.stop("Stopped")
    gate.set()
    worker.join(5)
    assert not worker.is_alive()
    assert window.player.spoken == [] and window.state() == "idle"


def test_keys_go_to_an_open_menu(window):
    load(window)
    window.play_pause()
    wait_for(lambda: window.state() == "playing")
    window.pane.setFocus()
    wait_for(window.pane.hasFocus)
    menu = QMenu(window)
    menu.addAction("Nothing")
    menu.popup(window.mapToGlobal(window.rect().center()))
    wait_for(lambda: QApplication.activePopupWidget() is menu)
    # The focus stays in the window while the menu takes the keys
    focus = QApplication.focusWidget()
    space = QKeyEvent(
        QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " "
    )
    assert not window.eventFilter(focus, space)
    assert window.state() == "playing"
    menu.close()


def test_a_retried_language_load_clears_its_banner(window):
    window.on_language_loaded("b", "No such model")
    assert window.banner.isVisible() and not window.map_row.isVisible()
    window.player.language = "b"
    window.on_language_loaded("b", "")
    assert not window.banner.isVisible() and window.map_row.isVisible()


def test_a_click_after_a_language_change_reads_the_clicked_sentence(
    window, monkeypatch
):
    load(window)
    window.play_pause()
    wait_for(lambda: window.current == 0)
    # The new language splits the text differently: two sentences become one
    window.player.nltk_language = "german"
    monkeypatch.setattr(
        gui,
        "split_text_to_sentences",
        lambda text, language: [
            "The first sentence. The second one!",
            "A third?",
            "The fourth, after a gap.",
        ],
    )
    window.jump_to(2)
    wait_for(lambda: window.player.spoken[-1][0] == "A third?")
    assert window.current == 1


def test_the_spoken_word_is_highlighted(window):
    from kokorodoki.text import ChunkInfo

    load(window)
    window.play_pause()
    wait_for(lambda: window.current == 0)
    words = [("The", 0.0, 0.3), ("first", 0.3, 0.7), ("sentence.", 0.7, 1.2)]
    window.player.position = 0.5
    window.on_sentence(window.token, 0, ChunkInfo(0, words, 1.2, 1.0))
    assert TEXT[slice(*window.pane.word)] == "first"
    window.player.position = 1.0
    window.tick_word()
    assert TEXT[slice(*window.pane.word)] == "sentence."
    # The map now knows how long the first sentence takes
    assert window.chunk_times == {0: {0: 1.2}}
    window.stop("Stopped")
    assert window.pane.word is None


def test_a_click_on_a_word_reads_from_it(window):
    load(window)
    window.play_pause()
    wait_for(lambda: window.current == 0)
    window.on_text_clicked(TEXT.index("second") + 2)
    wait_for(lambda: window.player.spoken[-1][0] == "second one!")
    assert window.player.spoken[-1][1:] == window.analysis.sentences[2:]
    assert window.current == 1


def test_a_voice_change_while_reading_makes_the_audio_again(window):
    load(window)
    window.play_pause()
    wait_for(lambda: window.state() == "playing")
    window.change_voice("af_bella")
    assert window.player.regenerated == 1
    assert window.voice == "af_bella"


def test_the_pill_leaves_the_focus_where_it_was(window):
    load(window)
    window.play_pause()
    wait_for(lambda: window.current == 0)
    window.pane.setFocus()
    wait_for(window.pane.hasFocus)
    window.scrolled_away = True
    window.refresh()
    assert window.pill.isVisible()
    window.pill.click()
    QApplication.processEvents()
    assert not window.pill.isVisible()
    assert window.pane.hasFocus() and not window.open_button.hasFocus()


def test_the_combo_box_arrow_follows_the_theme(window):
    style = QApplication.instance().styleSheet()
    assert "QComboBox::drop-down" in style and "QComboBox::down-arrow" in style


def test_save_audio_writes_a_wav_in_the_background(window, tmp_path, monkeypatch):
    load(window)
    target = tmp_path / "out"
    monkeypatch.setattr(
        gui.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), "")
    )
    window.save_audio()
    wait_for(lambda: window.export_stop is None)
    assert (tmp_path / "out.wav").exists()
    assert window.status_text.text() == "Saved out.wav"


def test_an_ocr_error_is_short(window):
    window.ocr_token = 1
    error = (
        "CUDA out of memory. Tried to allocate 2.00 GiB\nTraceback (most recent call)"
    )
    window.on_ocr_done(1, "page.png", "", error)
    assert window.banner.text.text() == "Out of memory"
    assert window.status_text.text() == "Couldn't read page.png: out of memory"


def test_the_gpu_fallback_is_shown(window):
    window.ocr_token = 1
    window.on_ocr_on_cpu(1)
    assert "GPU memory full" in window.status_text.text()
    window.on_ocr_done(1, "page.png", "Some text.", "")
    assert "GPU memory full" in window.status_text.text()


def test_the_time_bar_shows_elapsed_and_total_time(window):
    from kokorodoki.text import ChunkInfo

    load(window)
    assert window.time_bar.isVisible() and not window.map.isVisible()
    assert window.total.text() != "00:00"
    window.play_pause()
    wait_for(lambda: window.current == 0)
    words = [("The", 0.0, 0.3), ("first", 0.3, 0.7), ("sentence.", 0.7, 1.2)]
    window.player.position = 1.0
    window.on_sentence(window.token, 0, ChunkInfo(0, words, 1.2, 1.0))
    window.update_clock()
    assert window.elapsed_seconds() == pytest.approx(1.0)
    assert 0 < window.time_bar.fraction < 1


def test_the_total_is_the_audio_length_after_another_reading(window):
    from kokorodoki.text import ChunkInfo

    load(window)
    lengths = window.analysis.lengths
    words = window.analysis.words
    # Pocket-like: several chunks per sentence, stretched to 1.5×
    window.play_pause()
    wait_for(lambda: window.current == 0)
    for index, count in enumerate(words):
        for part in range(count):
            info = ChunkInfo(part, [], 0.2, 1.5, 0, "", part, 1)
            window.on_sentence(window.token, index, info)
    window.update_progress()
    assert sum(window.weights) == pytest.approx(0.3 * sum(words))
    window.stop("")
    # Paradee-like: one chunk per sentence at native speed 1.2, read again
    window.set_speed(1.2)
    window.play_pause()
    wait_for(lambda: window.current == 0)
    for index, count in enumerate(words):
        info = ChunkInfo(0, [], 1.0, 1.2, 0, "", 0, count)
        window.on_sentence(window.token, index, info)
    window.on_finished(window.token, "")
    assert window.chunk_times == {i: {0: 1.2} for i in range(len(lengths))}
    assert window.total.text() == gui.format_clock(len(lengths))


def test_the_total_holds_while_a_sentence_streams(window):
    from kokorodoki.text import ChunkInfo

    load(window)
    window.play_pause()
    wait_for(lambda: window.current == 0)
    window.update_progress()
    before = sum(window.weights)
    # A first short chunk of a sentence doesn't shrink the total to it
    window.on_sentence(window.token, 0, ChunkInfo(0, [], 0.1, 1.0, 0, "", 0, 1))
    window.update_progress()
    assert sum(window.weights) > before - window.weights[0]
    assert window.weights[0] > 0.1


def test_the_clock_holds_while_the_next_chunk_is_made(window, monkeypatch):
    from kokorodoki.text import ChunkInfo

    monkeypatch.setattr(gui, "WAIT_SPINNER", 0.0)
    load(window)
    window.play_pause()
    wait_for(lambda: window.current == 0)
    words = [("The", 0.0, 0.3), ("first", 0.3, 0.7), ("sentence.", 0.7, 1.2)]
    window.player.position = 1.0
    window.on_sentence(window.token, 0, ChunkInfo(0, words, 1.2, 1.0))
    assert window.elapsed_seconds() == pytest.approx(1.0)
    # The chunk ended and the next isn't made yet: no jump back to 0
    window.player.position = None
    window.update_clock()
    assert window.elapsed_seconds() == pytest.approx(1.2)
    assert window.elapsed.text() == "00:01"
    window.update_clock()
    assert "wait" in window.waits and window.spinner.active
    window.player.position = 0.1
    window.update_clock()
    assert "wait" not in window.waits and not window.spinner.active


def test_seeking_on_the_time_bar_reads_from_that_word(window):
    load(window)
    window.play_pause()
    wait_for(lambda: window.current == 0)
    # 60% into "The second one!" falls on "second"
    weights = window.weights
    seconds = weights[0] + weights[1] * 0.6
    window.seek_time(seconds / sum(weights))
    wait_for(lambda: window.player.spoken[-1][0] == "second one!")
    assert window.current == 1


def test_sentence_segments_are_an_option(window):
    load(window)
    window.set_map_mode("sentences")
    assert window.map.isVisible() and not window.time_bar.isVisible()
    assert window.prefs.value("map_mode") == "sentences"


def test_the_gpu_fallback_shows_a_warning_banner(window):
    window.ocr_token = 1
    window.on_ocr_on_cpu(1)
    assert window.banner.isVisible() and window.banner.tone == "warn"
    assert window.banner.property("tone") == "warn"
    assert window.banner.title.text() == "GPU memory full"
    # The text found replaces the old one, and the warning stays with it
    window.on_ocr_done(1, "page.png", "Some text.", "")
    assert window.banner.isVisible() and window.banner.tone == "warn"
    assert window.map_row.isVisible()
    # A new text clears it
    load(window)
    assert not window.banner.isVisible()


def test_a_move_to_the_cpu_while_reading_updates_the_device(window):
    window.player.engine.device = "cuda"
    window.show_device()
    window.update_about()
    assert window.settings.device_badge.text() == "GPU"
    load(window)
    window.play_pause()
    wait_for(lambda: window.current == 0)
    # The engine ran out of GPU memory and moved to the CPU
    window.player.engine.device = "cpu"
    window.on_sentence(window.token, 0)
    assert window.device_label == "CPU"
    assert window.settings.device_badge.text() == "CPU"
    assert window.status_engine.text().endswith("on CPU")
    assert window.banner.isVisible() and window.banner.title.text() == "GPU memory full"
    assert "on CPU" in window.version_details()["engines"]
    window.stop("Stopped")


def test_a_dismissed_gpu_warning_stays_hidden_for_that_image(window):
    window.ocr_token = 1
    window.on_ocr_on_cpu(1)
    window.dismiss_error()
    window.on_ocr_done(1, "page.png", "Some text.", "")
    assert not window.banner.isVisible()
    assert "GPU memory full" in window.status_text.text()


def test_a_warning_hides_by_itself_but_an_error_stays(window):
    window.banner.hide_timer.setInterval(50)
    window.show_gpu_warning()
    assert window.banner.hide_timer.isActive()
    wait_for(lambda: not window.banner.isVisible())
    window.ocr_token = 1
    window.on_ocr_done(1, "page.png", "", "No such file")
    assert window.banner.isVisible() and not window.banner.hide_timer.isActive()


def test_playing_keeps_a_warning_until_dismissed(window):
    load(window)
    window.show_gpu_warning()
    window.play_pause()
    wait_for(lambda: window.current == 0)
    assert window.banner.isVisible()
    window.dismiss_error()
    assert not window.banner.isVisible()


def test_an_error_after_a_warning_uses_the_error_style(window):
    window.show_gpu_warning()
    window.ocr_token = 1
    window.on_ocr_done(1, "page.png", "", "No such file")
    assert window.banner.tone == "danger"
    assert window.banner.property("tone") == "danger"


def test_the_spinner_waits_before_showing(window):
    window.busy("ocr", "Reading the image…")
    assert window.spinner.active and not window.spinner.isVisible()
    window.idle("ocr")
    assert not window.spinner.active
    QApplication.processEvents()
    time.sleep(0.4)
    QApplication.processEvents()
    assert not window.spinner.isVisible()


def test_the_spinner_shows_while_an_image_is_read(window, monkeypatch):
    release = threading.Event()

    def readtext(data, on_cpu=None):
        release.wait(5)
        return [([], "Some text.", 0.9)]

    monkeypatch.setattr(window.reader, "readtext", readtext)
    monkeypatch.setattr(gui, "check_image", lambda data: None)
    monkeypatch.setattr(gui, "ocr_text", lambda results: "Some text.")
    window.read_image(b"png", "page.png")
    wait_for(window.spinner.isVisible)
    assert window.spinner.text == "Reading the image…"
    release.set()
    wait_for(lambda: not window.spinner.isVisible())
    assert window.pane.toPlainText() == "Some text."


def test_the_spinner_hides_when_an_image_fails(window, monkeypatch):
    release = threading.Event()

    def readtext(data, on_cpu=None):
        release.wait(5)
        raise RuntimeError("broken image")

    monkeypatch.setattr(window.reader, "readtext", readtext)
    monkeypatch.setattr(gui, "check_image", lambda data: None)
    window.read_image(b"png", "page.png")
    wait_for(window.spinner.isVisible)
    release.set()
    wait_for(lambda: not window.spinner.isVisible())
    assert window.banner.isVisible() and window.banner.tone == "danger"


def test_the_spinner_shows_while_a_language_loads(window, monkeypatch):
    release = threading.Event()
    fail = []

    def change_language(code, device, voice=None):
        release.wait(5)
        if fail:
            raise RuntimeError("No such model")
        window.player.language = code
        return True

    monkeypatch.setattr(
        window.player, "change_language", change_language, raising=False
    )
    monkeypatch.setattr(window.reader, "set_language", lambda code: None)
    window.change_language("b")
    wait_for(window.spinner.isVisible)
    assert window.spinner.text.startswith("Loading ")
    release.set()
    wait_for(lambda: not window.spinner.isVisible())
    assert window.language == "b"
    # And after a failure
    release.clear()
    fail.append(True)
    window.change_language("a")
    wait_for(window.spinner.isVisible)
    release.set()
    wait_for(lambda: not window.spinner.isVisible())
    assert window.banner.isVisible() and not window.loading


def test_a_model_swap_reads_on_from_the_sentence_it_cut(window, monkeypatch):
    release = threading.Event()

    def change_language(code, device, voice=None):
        # Like Pocket: the swap ends the reading before the new model loads
        window.player.stop_playback(False)
        release.wait(5)
        window.player.language = code
        return True

    monkeypatch.setattr(
        window.player, "change_language", change_language, raising=False
    )
    monkeypatch.setattr(
        window.player, "language_stops_reading", lambda code: True, raising=False
    )
    monkeypatch.setattr(window.reader, "set_language", lambda code: None)
    load(window)
    window.jump_to(2)
    wait_for(lambda: window.current == 2)
    heard = []
    monkeypatch.setattr(window.times, "finish", heard.append)
    window.change_language("b")
    assert not window.session_active
    release.set()
    wait_for(lambda: window.session_active and len(window.player.spoken) == 2)
    assert window.player.spoken[-1] == window.analysis.sentences[2:]
    assert window.language == "b" and heard == []
    assert window.status_text.text() != "Finished"


def test_a_model_swap_during_an_export_is_refused_and_the_reading_kept(
    window, monkeypatch
):
    called = []
    monkeypatch.setattr(
        window.player, "change_language", lambda *a: called.append(a), raising=False
    )
    monkeypatch.setattr(
        window.player, "language_stops_reading", lambda code: True, raising=False
    )
    monkeypatch.setattr(window.player, "exporting", lambda: True)
    load(window)
    window.play_pause()
    wait_for(lambda: window.session_active)
    window.change_language("b")
    assert window.session_active and not window.loading and called == []
    assert window.banner.isVisible() and window.language == "a"


def test_no_spinner_while_kokoro_loads(window, monkeypatch):
    release = threading.Event()

    def load_engine(engine_id, language, device):
        release.wait(5)
        raise RuntimeError("no model")

    # A stand-in for run, which loads Kokoro when imported
    fake_run = types.SimpleNamespace(load_engine=load_engine)
    monkeypatch.setitem(sys.modules, "kokorodoki.run", fake_run)
    # The package attribute wins over sys.modules once run was imported
    import kokorodoki

    monkeypatch.setattr(kokorodoki, "run", fake_run, raising=False)
    window.load_engine()
    assert not window.spinner.active
    assert window.status_text.text() == "Loading Kokoro…"
    release.set()
    wait_for(lambda: not window.loading)
    assert not window.spinner.isVisible()
    assert window.banner.isVisible() and window.banner.tone == "danger"


def test_closing_during_an_export_asks_and_removes_the_partial_file(
    window, tmp_path, monkeypatch
):
    load(window)
    target = tmp_path / "out.wav"
    part = tmp_path / "out.wav.part"

    def generate_audio_file(sentences, path, on_progress=None, stop_event=None):
        part.write_bytes(b"RIFF")
        try:
            stop_event.wait(5)
            return False
        finally:
            part.unlink()

    monkeypatch.setattr(window.player, "generate_audio_file", generate_audio_file)
    monkeypatch.setattr(
        gui.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), "")
    )
    asked = []

    def question(parent, title, text, buttons):
        asked.append(text)
        return answer

    monkeypatch.setattr(gui.QMessageBox, "question", question)
    window.save_audio()
    wait_for(part.exists)
    answer = gui.QMessageBox.StandardButton.No
    window.close()
    assert asked == ["Saving the audio, quit anyway?"]
    assert window.isVisible() and part.exists()
    answer = gui.QMessageBox.StandardButton.Yes
    window.close()
    assert window.stop_export(5)
    assert not part.exists() and not target.exists()


def test_a_cpu_note_from_an_older_image_is_ignored(window):
    window.ocr_token = 2
    window.on_ocr_on_cpu(1)
    assert not window.ocr_on_cpu and not window.banner.isVisible()


def test_images_after_the_gpu_filled_note_the_cpu_quietly(window, monkeypatch):
    window.reader.gpu = False
    monkeypatch.setattr(window.reader, "readtext", lambda data, on_cpu=None: [])
    monkeypatch.setattr(gui, "check_image", lambda data: None)
    monkeypatch.setattr(gui, "ocr_text", lambda results: "Some text.")
    window.read_image(b"png", "page.png")
    wait_for(lambda: "ocr" not in window.waits)
    assert window.status_text.text() == "Text found in page.png (on the CPU)"
    assert not window.banner.isVisible()


def paradee_player(window):
    from kokorodoki.engines import PARADEE_VOICES

    window.player.engine = types.SimpleNamespace(
        id="paradee",
        name="Paradee",
        device="cpu",
        voice_language=lambda voice: voice[0] if voice in PARADEE_VOICES else None,
    )


def test_the_voice_sheet_lists_the_current_engines_voices(window):
    from kokorodoki.engines import PARADEE_LANGUAGES, PARADEE_VOICES

    paradee_player(window)
    window.open_sheet()
    sheet = window.sheet
    assert sheet.engine_rows["paradee"].isChecked()
    assert not sheet.engine_rows["kokoro"].isChecked()
    assert set(sheet.voice_rows) == {v for v in PARADEE_VOICES if v[0] == "a"}
    codes = [sheet.languages.itemData(i) for i in range(sheet.languages.count())]
    assert codes == list(PARADEE_LANGUAGES)
    assert "Paradee" in sheet.foot_text.text()
    window.close_sheet()


def test_a_voice_the_engine_lacks_says_so(window):
    paradee_player(window)
    window.change_voice("af_bella")
    assert "Paradee has no voice af_bella" in window.status_text.text()
    assert window.player.voice == "af_heart" and window.voice == "af_heart"


def test_a_language_the_engine_lacks_keeps_ocr_and_says_so(window, monkeypatch):
    paradee_player(window)
    monkeypatch.setattr(
        window.player,
        "change_language",
        lambda code, device, voice=None: False,
        raising=False,
    )
    ocr = []
    monkeypatch.setattr(window.reader, "set_language", ocr.append)
    window.change_language("j")
    wait_for(lambda: not window.loading)
    assert ocr == [] and window.language == "a"
    assert window.banner.isVisible()
    assert "Couldn't load Japanese" in window.status_text.text()


def test_the_clock_goes_on_inside_a_sentence_read_from_a_word(window):
    from kokorodoki.text import ChunkInfo

    load(window)
    window.play_pause()
    wait_for(lambda: window.current == 0)
    window.on_text_clicked(TEXT.index("second") + 2)
    wait_for(lambda: window.player.spoken[-1][0] == "second one!")
    before = window.elapsed_seconds()
    seen = []
    for part, position in [(0, 0.0), (0, 0.4), (1, 0.0), (1, 0.3), (1, None)]:
        window.player.position = position
        info = ChunkInfo(part, [("second", 0.0, 0.5)], 0.5, 1.0)
        if window.playing_chunk is None or window.playing_chunk[1].part != part:
            window.on_sentence(window.token, 0, info)
        seen.append(window.elapsed_seconds())
    # From the clicked word on, never back
    assert seen == sorted(seen) and seen[0] >= before - 1e-6
    assert seen[2] > seen[1]
    assert window.chunk_times.get(1) is None


def test_the_pace_comes_from_the_chunks_not_the_clock(window):
    from kokorodoki.text import ChunkInfo

    text = " ".join(f"Sentence number {n} is a little longer here." for n in range(12))
    window.set_text(text, "t.txt")
    wait_for(lambda: window.analysis is not None and window.analysis.sentences)
    window.play_pause()
    wait_for(lambda: window.current == 0)
    lengths, words = window.analysis.lengths, window.analysis.words
    # 30 chars/s at 1×, made at 1.5×; no time passes between sentences
    for index, length in enumerate(lengths):
        info = ChunkInfo(0, [], length / 30 / 1.5, 1.5, 0, "", 0, words[index])
        window.on_sentence(window.token, index, info)
    window.on_finished(window.token, "")
    assert window.rate.rate == pytest.approx(30.0)


def test_a_new_voice_learns_the_pace_again(window):
    window.rate.add(400, 10.0, 1.0)
    assert window.rate.timed_chars
    window.change_voice("af_bella")
    assert window.rate.timed_chars == 0


def test_a_finished_preview_keeps_the_reading_status(window):
    load(window)
    window.play_pause()
    wait_for(lambda: window.state() == "playing")
    window.on_preview_done("")
    assert window.status_text.text() == "Reading"
    window.stop("")
    window.on_preview_done("")
    assert window.status_text.text() == "Ready"


def test_no_engine_is_shown_as_such(window):
    from kokorodoki.engines.base import NoEngine

    window.player.engine = NoEngine("both failed")
    window.update_chip()
    assert window.status_engine.text() == "No engine"
    assert window.chip_engine.text().startswith("No engine")
