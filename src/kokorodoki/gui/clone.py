"""Add a voice: the consent, a recording from a file or the microphone, the token steps

The dialog only gathers what is needed; the window makes the voice in its
worker thread and tells the dialog how it went.
"""

import os
import tempfile
import threading

from PySide6.QtCore import QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from kokorodoki.gui.core import (
    CONSENT_TEXT,
    RECORD_MAX_SECONDS,
    RECORD_MIN_SECONDS,
    format_clock,
    read_aloud_text,
)
from kokorodoki.gui.widgets import CheckBox, ComboBox, Icons, colour, label

ACCESS_URL = "https://huggingface.co/kyutai/pocket-tts"
# hf comes with huggingface_hub; uvx runs it without installing anything
LOGIN_COMMAND = "uvx --from huggingface_hub hf auth login"
AUDIO_FILTER = "Audio (*.wav *.flac *.ogg *.mp3);;All files (*)"
# Milliseconds between updates of the level meter and countdown
RECORD_TICK = 50
WIDTH = 540
NO_TOKEN = "No Hugging Face token found yet."
REFUSED = (
    "Your Hugging Face token can't open kyutai/pocket-tts yet: accept the terms "
    "there with the same account, then check again."
)


def load_sounddevice():
    """sounddevice, imported on the first recording"""
    import sounddevice

    return sounddevice


class Recorder:
    """Records the default microphone, mono float32, up to max_seconds"""

    def __init__(self, sd=None, max_seconds: float = RECORD_MAX_SECONDS):
        self.sd = sd or load_sounddevice()
        self.max_seconds = max_seconds
        self.rate = 48000
        self.blocks: list = []
        self.frames = 0
        self.level = 0.0
        self.lock = threading.Lock()
        self.stream = None

    @property
    def seconds(self) -> float:
        return self.frames / self.rate

    @property
    def full(self) -> bool:
        return self.seconds >= self.max_seconds

    def start(self) -> None:
        try:
            info = self.sd.query_devices(kind="input")
            self.rate = int(info.get("default_samplerate") or self.rate)
        except Exception as e:
            raise RuntimeError(f"No microphone found: {e}") from e
        stream = self.sd.InputStream(
            samplerate=self.rate, channels=1, dtype="float32", callback=self._callback
        )
        try:
            stream.start()
        except BaseException:
            stream.close()
            raise
        self.stream = stream

    def _callback(self, indata, frames, time, status) -> None:
        import numpy as np

        block = np.asarray(indata, dtype=np.float32).reshape(len(indata), -1)[:, 0]
        with self.lock:
            if self.full:
                return
            self.blocks.append(block.copy())
            self.frames += len(block)
            self.level = float(np.abs(block).max()) if len(block) else 0.0

    def stop(self):
        """End the recording, return its audio"""
        import numpy as np

        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()
        with self.lock:
            audio = np.concatenate(self.blocks) if self.blocks else np.zeros(0)
        return audio[: int(self.max_seconds * self.rate)].astype(np.float32)


class LevelMeter(QWidget):
    """How loud the microphone is, as a bar"""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.level = 0.0
        self.setFixedHeight(8)
        self.setAccessibleName("Microphone level")

    def set_level(self, level: float) -> None:
        self.level = max(0.0, min(1.0, level))
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        rect = QRectF(self.rect())
        painter.setBrush(colour("line"))
        painter.drawRoundedRect(rect, 4, 4)
        if self.level > 0:
            # Near full scale clips: shown in the danger colour
            painter.setBrush(colour("danger" if self.level > 0.97 else "accent"))
            filled = QRectF(
                rect.x(), rect.y(), rect.width() * self.level, rect.height()
            )
            painter.drawRoundedRect(filled, 4, 4)
        painter.end()


class AccessSteps(QWidget):
    """The steps to get Kyutai's gated weights; the app never sees the token"""

    check_requested = Signal()

    def __init__(self, icons: Icons, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        lead = label(
            "Copying a voice uses Kyutai's gated Pocket TTS weights, so Kyutai asks "
            "you to accept their terms first. kokorodoki doesn't see or keep your "
            "Hugging Face token: the Hugging Face tools store it.",
            role="muted",
        )
        lead.setWordWrap(True)
        layout.addWidget(lead)
        steps = QGridLayout()
        steps.setHorizontalSpacing(12)
        steps.setVerticalSpacing(12)
        open_page = QPushButton("Open the page")
        open_page.setProperty("kind", "small")
        open_page.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(ACCESS_URL)))
        self.command = QLabel(LOGIN_COMMAND)
        self.command.setProperty("kind", "kbd")
        self.command.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        copy = QPushButton("Copy")
        copy.setProperty("kind", "small")
        copy.clicked.connect(lambda: QApplication.clipboard().setText(LOGIN_COMMAND))
        self.check = QPushButton("Check again")
        self.check.setProperty("kind", "primary")
        self.check.clicked.connect(self.check_requested)
        rows = [
            (
                "Open huggingface.co/kyutai/pocket-tts, sign in and accept the terms.",
                [open_page],
            ),
            (
                "In a terminal, sign in to Hugging Face (or set HF_TOKEN). In a "
                "source checkout, .venv/bin/hf auth login works too.",
                [self.command, copy],
            ),
            ("Come back here and check again.", [self.check]),
        ]
        for i, (text, controls) in enumerate(rows):
            number = label(str(i + 1), "StepNumber")
            number.setAlignment(Qt.AlignmentFlag.AlignCenter)
            number.setFixedSize(24, 24)
            body = QVBoxLayout()
            body.setSpacing(6)
            words = label(text)
            words.setWordWrap(True)
            body.addWidget(words)
            line = QHBoxLayout()
            line.setSpacing(8)
            for control in controls:
                line.addWidget(control)
            line.addStretch()
            body.addLayout(line)
            steps.addWidget(number, i, 0, Qt.AlignmentFlag.AlignTop)
            steps.addLayout(body, i, 1)
        steps.setColumnStretch(1, 1)
        layout.addLayout(steps)
        self.status = label(NO_TOKEN, "DialogStatus")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        icons.set(open_page, "open", "ink", 15)

    def set_message(self, text: str, tone: str = "warn") -> None:
        self.status.setText(text)
        self.status.setProperty("tone", tone)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)


class AccessDialog(QDialog):
    """The token steps on their own, before Pocket's first download"""

    def __init__(self, icons: Icons, check_access, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Dialog")
        self.setWindowTitle("Copy voices with Pocket TTS")
        self.setFixedWidth(WIDTH)
        self.check_access = check_access
        # "cloning" once access is there, "read" to go on without copying
        self.choice = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 20)
        layout.setSpacing(14)
        layout.addWidget(label("Copy voices with Pocket TTS", "DialogTitle"))
        self.steps = AccessSteps(icons)
        self.steps.check_requested.connect(self.check)
        layout.addWidget(self.steps)
        foot = QHBoxLayout()
        foot.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        read = QPushButton("Just read for now")
        read.setToolTip(
            "Downloads the weights without cloning; copying needs them again"
        )
        read.clicked.connect(self.read_only)
        foot.addWidget(cancel)
        foot.addWidget(read)
        layout.addLayout(foot)

    def check(self) -> None:
        ok, message = self.check_access()
        if ok:
            self.choice = "cloning"
            self.accept()
        else:
            self.steps.set_message(message)

    def read_only(self) -> None:
        self.choice = "read"
        self.accept()


class AddVoiceDialog(QDialog):
    """Consent, a recording and a name; "Make voice" hands them to the window"""

    make_requested = Signal(dict)

    def __init__(
        self,
        icons: Icons,
        languages: list[tuple[str, str]],
        language: str,
        has_access: bool,
        check_access,
        engine_name: str = "Pocket TTS",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("Dialog")
        self.setWindowTitle("Add a voice")
        self.icons = icons
        self.check_access = check_access
        self.recorder: Recorder | None = None
        self.page = 0
        # The sounddevice module; None imports it on the first recording
        self.sd = None
        self.busy = False
        # (path, source, seconds) of the chosen or recorded clip
        self.clip: tuple[str, str, float] | None = None
        self.temp_path: str | None = None
        self.record_timer = QTimer(self)
        self.record_timer.setInterval(RECORD_TICK)
        self.record_timer.timeout.connect(self.tick_recording)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 24, 28, 20)
        outer.setSpacing(14)
        # The dialog takes the height of what it shows, as parts come and go
        outer.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        outer.addWidget(label("Add a voice", "DialogTitle"))
        # The token steps, then the form; one shows at a time
        self.pages: list[QWidget] = []

        access = QWidget()
        access_layout = QVBoxLayout(access)
        access_layout.setContentsMargins(0, 0, 0, 0)
        self.access = AccessSteps(icons)
        self.access.check_requested.connect(self.check_again)
        access_layout.addWidget(self.access)
        access_layout.addStretch()
        access.setFixedWidth(WIDTH - 56)
        self.pages.append(access)
        outer.addWidget(access)

        form = QWidget()
        layout = QVBoxLayout(form)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        lead = label(
            f"{engine_name} can speak in a voice copied from a recording. One person "
            "talking for 10 to 30 seconds, with no music and little echo, works "
            "best. Longer recordings are cut at 30 seconds.",
            role="muted",
        )
        lead.setWordWrap(True)
        layout.addWidget(lead)

        source = QHBoxLayout()
        source.setSpacing(6)
        source.addWidget(label("Recording", role="muted"))
        source.addStretch()
        self.file_button = QPushButton("Choose file")
        self.file_button.setProperty("kind", "small")
        self.file_button.clicked.connect(self.choose_file)
        self.record_button = QPushButton("Record")
        self.record_button.setProperty("kind", "small")
        icons.set(self.record_button, "mic", "ink", 15)
        self.record_button.clicked.connect(self.start_recording)
        source.addWidget(self.file_button)
        source.addWidget(self.record_button)
        layout.addLayout(source)

        self.clip_box = QFrame()
        self.clip_box.setObjectName("Clip")
        clip_layout = QHBoxLayout(self.clip_box)
        clip_layout.setContentsMargins(12, 10, 12, 10)
        clip_layout.setSpacing(10)
        wave = QLabel()
        icons.set(wave, "wave", "muted", 15)
        clip_layout.addWidget(wave, 0, Qt.AlignmentFlag.AlignTop)
        self.clip_text = label(
            "No recording yet. Choose a file, or record yourself reading the text "
            "that appears.",
            role="muted",
        )
        self.clip_text.setWordWrap(True)
        clip_layout.addWidget(self.clip_text, 1)
        layout.addWidget(self.clip_box)

        self.record_box = QFrame()
        self.record_box.setObjectName("Clip")
        record_layout = QVBoxLayout(self.record_box)
        record_layout.setContentsMargins(14, 12, 14, 12)
        record_layout.setSpacing(10)
        record_layout.addWidget(label("Read this aloud", role="muted"))
        self.read_text = label("", "ReadAloud")
        self.read_text.setWordWrap(True)
        record_layout.addWidget(self.read_text)
        self.meter = LevelMeter()
        record_layout.addWidget(self.meter)
        clock = QHBoxLayout()
        self.countdown = label("", "Countdown")
        self.record_hint = label("", role="caption")
        clock.addWidget(self.countdown)
        clock.addSpacing(8)
        clock.addWidget(self.record_hint, 1)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setProperty("kind", "small")
        icons.set(self.stop_button, "stop", "ink", 15)
        self.stop_button.clicked.connect(self.stop_recording)
        clock.addWidget(self.stop_button)
        record_layout.addLayout(clock)
        self.record_box.hide()
        layout.addWidget(self.record_box)

        fields = QGridLayout()
        fields.setHorizontalSpacing(10)
        fields.setVerticalSpacing(6)
        fields.addWidget(label("Name", role="muted"), 0, 0)
        fields.addWidget(label("Language", role="muted"), 0, 1)
        self.name = QLineEdit()
        self.name.setPlaceholderText("For example, Grandpa")
        self.name.setAccessibleName("Voice name")
        self.name.setMaxLength(48)
        self.name.textChanged.connect(self.update_state)
        self.language = ComboBox()
        self.language.setAccessibleName("Language of the voice")
        for code, name in languages:
            self.language.addItem(name, code)
        index = self.language.findData(language)
        self.language.setCurrentIndex(max(0, index))
        self.language.currentIndexChanged.connect(self.update_read_text)
        fields.addWidget(self.name, 1, 0)
        fields.addWidget(self.language, 1, 1)
        layout.addLayout(fields)

        consent = QHBoxLayout()
        consent.setSpacing(10)
        self.consent = CheckBox()
        self.consent.setAccessibleName(CONSENT_TEXT)
        self.consent.toggled.connect(self.update_state)
        consent_text = label(CONSENT_TEXT)
        consent_text.setWordWrap(True)
        consent_text.setObjectName("ConsentText")
        consent_text.mousePressEvent = lambda event: self.consent.toggle()
        consent.addWidget(self.consent, 0, Qt.AlignmentFlag.AlignTop)
        consent.addWidget(consent_text, 1)
        layout.addLayout(consent)

        notice = QFrame()
        notice.setObjectName("Notice")
        notice_layout = QHBoxLayout(notice)
        notice_layout.setContentsMargins(12, 10, 12, 10)
        notice_layout.setSpacing(8)
        shield = QLabel()
        icons.set(shield, "shield", "muted", 15)
        notice_layout.addWidget(shield, 0, Qt.AlignmentFlag.AlignTop)
        notice_text = label(
            "The recording and the voice stay on this computer.", role="muted"
        )
        notice_text.setWordWrap(True)
        notice_layout.addWidget(notice_text, 1)
        layout.addWidget(notice)
        form.setFixedWidth(WIDTH - 56)
        self.pages.append(form)
        outer.addWidget(form)

        self.status = label("", "DialogStatus")
        self.status.setWordWrap(True)
        self.status.hide()
        outer.addWidget(self.status)
        foot = QHBoxLayout()
        foot.setSpacing(8)
        foot.addStretch()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.make_button = QPushButton("Make voice")
        self.make_button.setProperty("kind", "primary")
        self.make_button.clicked.connect(self.make)
        foot.addWidget(self.cancel_button)
        foot.addWidget(self.make_button)
        outer.addLayout(foot)

        self.update_read_text()
        if has_access:
            self.show_form()
        else:
            self.show_access(NO_TOKEN)

    # ----- Pages -----

    def show_page(self, index: int) -> None:
        for i, page in enumerate(self.pages):
            page.setVisible(i == index)
        self.page = index
        self.fit()

    def fit(self) -> None:
        self.adjustSize()

    def show_access(self, message: str) -> None:
        self.make_button.hide()
        self.show_page(0)
        self.access.set_message(message)
        self.set_busy(False)
        self.access.check.setFocus()

    def show_form(self) -> None:
        self.make_button.show()
        self.show_page(1)
        self.update_state()

    def check_again(self) -> None:
        ok, message = self.check_access()
        if ok:
            self.show_form()
        else:
            self.access.set_message(message)

    # ----- The clip -----

    def choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a recording of one person speaking", "", AUDIO_FILTER
        )
        if path:
            self.use_file(path)

    def use_file(self, path: str) -> None:
        """Take an audio file, if soundfile can read it"""
        try:
            import soundfile as sf

            seconds = float(sf.info(path).duration)
        except Exception:
            self.show_message(
                "That file can't be read as audio: use WAV, FLAC, OGG or MP3."
            )
            return
        self.set_clip(path, "file", seconds, os.path.basename(path))
        if not self.name.text().strip():
            stem = os.path.splitext(os.path.basename(path))[0]
            self.name.setText(stem.replace("_", " ").replace("-", " ").strip()[:48])

    def set_clip(self, path: str, source: str, seconds: float, shown: str) -> None:
        self.clip = (path, source, seconds)
        used = (
            f", the first {RECORD_MAX_SECONDS} s are used"
            if seconds > RECORD_MAX_SECONDS
            else ""
        )
        text = f"{shown}, {format_clock(seconds)}{used}"
        if seconds < RECORD_MIN_SECONDS:
            text += ". Short recordings copy less well: 10 to 30 seconds works best."
        self.clip_text.setText(text)
        self.clip_text.setProperty("role", "")
        self.clip_text.style().unpolish(self.clip_text)
        self.clip_text.style().polish(self.clip_text)
        self.show_message("")
        self.update_state()

    def update_read_text(self) -> None:
        self.read_text.setText(read_aloud_text(self.language.currentData() or "a"))

    # ----- Recording -----

    def start_recording(self) -> None:
        self.show_message("")
        try:
            self.recorder = Recorder(self.sd)
            self.recorder.start()
        except Exception as e:
            self.recorder = None
            text = str(e).splitlines()[0] if str(e) else type(e).__name__
            self.show_message(f"Recording didn't start: {text}")
            return
        self.clip_box.hide()
        self.record_box.show()
        self.fit()
        self.stop_button.setFocus()
        self.meter.set_level(0)
        self.tick_recording()
        self.record_timer.start()
        self.update_state()

    def tick_recording(self) -> None:
        recorder = self.recorder
        if recorder is None:
            return
        seconds = recorder.seconds
        self.meter.set_level(recorder.level)
        self.countdown.setText(
            f"{format_clock(seconds)} of {format_clock(RECORD_MAX_SECONDS)}"
        )
        left = RECORD_MIN_SECONDS - seconds
        self.record_hint.setText(
            f"Keep reading, at least {format_clock(RECORD_MIN_SECONDS)}"
            if left > 0
            else "Stop whenever you like"
        )
        if recorder.full:
            self.stop_recording()

    def stop_recording(self) -> None:
        recorder, self.recorder = self.recorder, None
        self.record_timer.stop()
        self.record_box.hide()
        self.clip_box.show()
        self.fit()
        if recorder is None:
            return
        try:
            audio = recorder.stop()
        except Exception as e:
            self.show_message(f"Recording failed: {e}")
            self.update_state()
            return
        seconds = len(audio) / recorder.rate
        if seconds < RECORD_MIN_SECONDS:
            self.show_message(
                f"That was {format_clock(seconds)}: record at least "
                f"{RECORD_MIN_SECONDS} seconds."
            )
            self.update_state()
            return
        import soundfile as sf

        self.drop_temp()
        handle, path = tempfile.mkstemp(prefix="kokorodoki-voice-", suffix=".wav")
        os.close(handle)
        sf.write(path, audio, recorder.rate)
        self.temp_path = path
        self.set_clip(path, "recorded", seconds, "Your recording")

    def drop_temp(self) -> None:
        if self.temp_path is not None:
            try:
                os.remove(self.temp_path)
            except OSError:
                pass
            self.temp_path = None

    # ----- Making the voice -----

    def ready(self) -> bool:
        return (
            self.consent.isChecked()
            and self.clip is not None
            and bool(self.name.text().strip())
            and self.recorder is None
            and not self.busy
        )

    def update_state(self) -> None:
        self.make_button.setEnabled(self.ready())
        if not self.consent.isChecked():
            tip = "Tick the consent box first"
        elif self.clip is None:
            tip = "Choose a file or record first"
        elif not self.name.text().strip():
            tip = "Give the voice a name"
        else:
            tip = "Copy the voice, then hear a short sample"
        self.make_button.setToolTip(tip)
        recording = self.recorder is not None
        for widget in (self.file_button, self.record_button, self.language):
            widget.setEnabled(not recording and not self.busy)
        self.name.setEnabled(not self.busy)
        self.consent.setEnabled(not self.busy)

    def make(self) -> None:
        if not self.ready():
            return
        path, source, _ = self.clip
        self.set_busy(True, "Copying the voice…")
        self.make_requested.emit(
            {
                "path": path,
                "source": source,
                "name": self.name.text().strip(),
                "language": self.language.currentData(),
                "consent": True,
            }
        )

    def set_busy(self, busy: bool, text: str = "") -> None:
        self.busy = busy
        self.cancel_button.setEnabled(not busy)
        if text or not busy:
            self.show_message(text, "muted" if busy else "warn")
        self.update_state()

    def show_message(self, text: str, tone: str = "warn") -> None:
        self.status.setText(text)
        if self.status.isVisible() != bool(text):
            self.status.setVisible(bool(text))
            self.fit()
        self.status.setProperty("tone", tone)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def failed(self, text: str) -> None:
        self.set_busy(False)
        self.show_message(text)

    def done(self, result: int) -> None:
        if self.busy and result != QDialog.DialogCode.Accepted:
            # The voice is being made; the window closes the dialog when it ends
            return
        if self.recorder is not None:
            self.recorder_stop_quietly()
        self.drop_temp()
        super().done(result)

    def recorder_stop_quietly(self) -> None:
        recorder, self.recorder = self.recorder, None
        self.record_timer.stop()
        try:
            recorder.stop()
        except Exception:
            pass
