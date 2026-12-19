"""The kokorodoki window (Qt Widgets): a read-along text pane with a player dock

The player runs in worker threads and talks to the window only through Qt
signals (queued across threads), so no widget is touched off the UI thread and
nothing is polled. Whether playback is paused is read from the player.
"""

import os
import platform
import signal
import sys
import threading
import time
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QBuffer, QObject, QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction,
    QDesktopServices,
    QFont,
    QFontDatabase,
    QGuiApplication,
    QIcon,
    QKeySequence,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractSlider,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSlider,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from kokorodoki.config import (
    IMAGE_EXTENSIONS,
    MAX_SPEED,
    MIN_SPEED,
    MIN_WINDOW_SIZE,
    TIMEOUT,
    TITLE,
    WINDOW_SIZE,
    get_version,
)
from kokorodoki.gui.core import (
    DEFAULT_MAP_MODE,
    DEFAULT_TEXT_SIZE,
    MAP_MODES,
    READING_FONTS,
    TEXT_SIZES,
    THEME_CHOICES,
    THEMES,
    UI_FONTS,
    SpeakingRate,
    align_words,
    avatar_colours,
    error_banner,
    format_clock,
    format_speed,
    has_text,
    is_image_file,
    is_subtitle_file,
    other_theme,
    pick_font,
    progress_text,
    resolve_theme,
    seek_point,
    sentence_at,
    sentence_spans,
    sentence_weights,
    short_error,
    single_key_action,
    span_starts,
    step_speed,
    time_at,
    timed_word,
    voice_name,
    word_at,
    word_spans,
)
from kokorodoki.gui.panels import SettingsView, VoiceSheet
from kokorodoki.gui.style import build_stylesheet
from kokorodoki.gui.widgets import (
    TOKENS,
    Avatar,
    Banner,
    ClickArea,
    Dot,
    Icons,
    LayoutButton,
    ReadingPane,
    Scrim,
    SentenceMap,
    Spinner,
    TimeBar,
    label,
    mark_pixmap,
    set_palette,
    shadow,
    svg_icon,
    tool_button,
    transparent,
)
from kokorodoki.languages import get_language_map
from kokorodoki.ocr import OcrReader, ocr_text
from kokorodoki.protocol import check_image
from kokorodoki.srt import parse_srt_file
from kokorodoki.text import split_text_to_sentences

# Bundled fonts (Literata, Atkinson Hyperlegible Next; SIL OFL 1.1, with their
# licence files) are loaded from here when present, else system fonts are used
ASSETS = Path(__file__).resolve().parent / "assets"
FONT_DIR = ASSETS / "fonts"
EMPTY_TITLE = "Paste something to listen to, or start typing."
EMPTY_LEAD = (
    "An article, a chapter, subtitles or a screenshot. Everything is read on "
    "this computer, nothing is sent anywhere."
)
TEXT_FILTER = "*.txt *.md *.srt"
IMAGE_FILTER = " ".join(f"*{ext}" for ext in IMAGE_EXTENSIONS)
# Widest the empty state gets, in px
EMPTY_WIDTH = 640
# Milliseconds after the last keystroke before the text is split into sentences
ANALYSE_DELAY = 400
# Sentences not timed for the speaking rate after a speed change: the player
# still has chunks queued that were made at the old speed
SPEED_SETTLE_SENTENCES = 10
# Milliseconds between checks of the word being spoken
WORD_TICK = 40
# Milliseconds between updates of the time bar while reading
CLOCK_TICK = 250
# Milliseconds a speed must hold before the queued audio is made again
SPEED_REGENERATE_DELAY = 500
# The app icon, made by the logo work; used when present
LOGO = ASSETS / "logo.svg"


@dataclass(frozen=True)
class Analysis:
    """The text split into sentences, with each sentence's place in the text"""

    revision: int
    # The nltk language it was split for
    language: str
    sentences: list[str]
    spans: list[tuple[int, int] | None]
    starts: list[int]
    lengths: list[int]
    # The text it was made from
    text: str = ""


class Bridge(QObject):
    """Signals worker threads emit; Qt queues them to the window's thread"""

    sentence = Signal(int, int, object)
    finished = Signal(int, str)
    ocr_on_cpu = Signal(int)
    export_progress = Signal(int, int, int)
    export_done = Signal(int, str, str)
    loaded = Signal(object)
    load_failed = Signal(str)
    language_loaded = Signal(str, str)
    analysed = Signal(int, object)
    ocr_done = Signal(int, str, str, str)


def load_fonts() -> list[str]:
    """Register the bundled fonts, return their families"""
    families: list[str] = []
    if not FONT_DIR.is_dir():
        return families
    for path in sorted(FONT_DIR.iterdir()):
        if path.suffix.lower() in (".ttf", ".otf"):
            font_id = QFontDatabase.addApplicationFont(str(path))
            if font_id != -1:
                families.extend(QFontDatabase.applicationFontFamilies(font_id))
    return families


def focus_kind(widget: QWidget | None) -> str:
    """What the focused widget does with plain keys, for single_key_action"""
    if isinstance(widget, QLineEdit):
        return "text"
    if isinstance(widget, QTextEdit):
        return "other" if widget.isReadOnly() else "text"
    if isinstance(widget, QComboBox):
        return "text" if widget.isEditable() else "list"
    if isinstance(widget, QAbstractSlider):
        return "slider"
    if isinstance(widget, QAbstractItemView):
        return "list"
    if isinstance(widget, QAbstractButton):
        return "button"
    return "other"


def key_name(event) -> str | None:
    """Name of a key press for SINGLE_KEYS, None with Ctrl, Alt or Meta held"""
    held = event.modifiers() & (
        Qt.KeyboardModifier.ControlModifier
        | Qt.KeyboardModifier.AltModifier
        | Qt.KeyboardModifier.MetaModifier
    )
    # [ and ] need AltGr or Shift on some layouts, so they go by the typed text
    if event.text() in ("[", "]"):
        return event.text()
    if held:
        return None
    names = {
        Qt.Key.Key_Space: "Space",
        Qt.Key.Key_Left: "Left",
        Qt.Key.Key_Right: "Right",
        Qt.Key.Key_S: "S",
        Qt.Key.Key_E: "E",
        Qt.Key.Key_V: "V",
        Qt.Key.Key_F: "F",
    }
    if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
        return None
    return names.get(event.key())


class MainWindow(QMainWindow):
    """The reading window"""

    def __init__(self, args, prefs: QSettings, fonts: tuple[str, str], player=None):
        super().__init__()
        self.args = args
        self.prefs = prefs
        self.ui_font, self.reading_font = fonts
        self.bridge = Bridge()
        self.icons = Icons()
        self.player = player
        self.language = args.language
        self.voice = args.voice
        self.speed = args.speed
        self.device_label = ""
        self.loading = False
        # Playback sessions: signals from an older token are stale and dropped
        self.token = 0
        # Set to stop the current session; made on this thread under the token
        self.session_stop = threading.Event()
        self.session_active = False
        self.worker: threading.Thread | None = None
        # The session reads sentences from offset on; its indexes count from 0
        self.offset = 0
        self.current: int | None = None
        # Set when the reader scrolls away from the voice while it reads
        self.scrolled_away = False
        self.editing_session = False
        self.text_revision = 0
        self.analysis: Analysis | None = None
        self.analysis_job = 0
        # A start waiting for the text to be split: (character position or
        # None, sentence index used without a position, paused, first word's
        # position or None)
        self.pending_start: tuple[int | None, int, bool, int | None] | None = None
        # Where the session's first sentence starts, when a word was clicked
        self.start_char: int | None = None
        # The chunk being played: its words' (start, end) times and the
        # (start, end) of the shown word each of them is
        self.chunk: tuple[list, list] | None = None
        # First shown word of each (sentence, part) chunk, for the next part
        self.part_words: dict[tuple[int, int], int] = {}
        # Seconds at 1× of each chunk heard, by sentence and part, for the map
        self.chunk_times: dict[int, dict[int, float]] = {}
        self.map_key = None
        # Each sentence's seconds at 1×, as the time bar and map lay them out
        self.weights: list[float] = []
        # (sentence, ChunkInfo) of the chunk being played, for the time bar
        self.playing_chunk: tuple[int, object] | None = None
        # The real speaking rate, timed from sentence to sentence; rate_mark is
        # (sentence, monotonic time, speed) of the sentence being timed
        self.rate = SpeakingRate()
        self.rate_mark: tuple[int, float, float] | None = None
        # Sentences still to skip after a speed change: chunks made at the old
        # speed are still queued
        self.rate_settle = 0
        self.ocr_token = 0
        self.reader = OcrReader(self.language)
        # Set when the image being read moved to the CPU
        self.ocr_on_cpu = False
        # Set when the image is read on the CPU since an earlier one filled the GPU
        self.ocr_cpu_before = False
        self.export_token = 0
        self.export_stop: threading.Event | None = None
        self.export_thread: threading.Thread | None = None
        self.doc_name = "New text"
        self.quitting = False
        self.play_icons: dict = {}
        # Long waits under way, by kind, with their labels; the spinner shows the last
        self.waits: dict[str, str] = {}

        self.theme_choice = args.theme or prefs.value("theme", "evening")
        if self.theme_choice not in THEME_CHOICES:
            self.theme_choice = "evening"
        size = prefs.value("text_size", DEFAULT_TEXT_SIZE)
        self.text_size = size if size in TEXT_SIZES else DEFAULT_TEXT_SIZE
        self.fade = prefs.value("fade", True, type=bool)
        self.follow_voice = prefs.value("follow", True, type=bool)
        mode = prefs.value("map_mode", DEFAULT_MAP_MODE)
        self.map_mode = mode if mode in MAP_MODES else DEFAULT_MAP_MODE

        self.setWindowTitle(TITLE)
        self.resize(*WINDOW_SIZE)
        self.setMinimumSize(*MIN_WINDOW_SIZE)
        self.setAcceptDrops(True)
        # Made before build(), whose first refresh may start it
        self.clock_timer = QTimer(self)
        self.clock_timer.setInterval(CLOCK_TICK)
        self.clock_timer.timeout.connect(self.update_clock)
        self.build()
        self.connect_signals()
        self.add_shortcuts()
        self.apply_theme()
        self.pane.fade = self.fade
        motion = getattr(QGuiApplication.styleHints(), "accessibility", None)
        if motion is not None and hasattr(Qt, "MotionPreference"):
            reduced = motion().motionPreference() == Qt.MotionPreference.ReducedMotion
            self.pane.animate = not reduced
            self.spinner.animate = not reduced
        self.analyse_timer = QTimer(self)
        self.analyse_timer.setSingleShot(True)
        self.analyse_timer.setInterval(ANALYSE_DELAY)
        self.analyse_timer.timeout.connect(self.analyse)
        self.word_timer = QTimer(self)
        self.word_timer.setInterval(WORD_TICK)
        self.word_timer.timeout.connect(self.tick_word)
        self.speed_timer = QTimer(self)
        self.speed_timer.setSingleShot(True)
        self.speed_timer.setInterval(SPEED_REGENERATE_DELAY)
        self.speed_timer.timeout.connect(self.regenerate)
        self.update_empty_state()
        self.refresh()
        self.set_status("Ready", "muted")
        if self.player is not None:
            self.on_loaded(self.player)
        # The caret waits in the pane, so typing works at once
        self.pane.setFocus()

    # ----- Building -----

    def build(self) -> None:
        root = QWidget()
        root.setObjectName("Window")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.stack = QStackedWidget()
        reading = QWidget()
        reading_layout = QVBoxLayout(reading)
        reading_layout.setContentsMargins(0, 0, 0, 0)
        reading_layout.setSpacing(0)
        reading_layout.addWidget(self.build_header())
        reading_layout.addWidget(self.build_pane(), 1)
        reading_layout.addWidget(self.build_dock())
        self.stack.addWidget(reading)
        self.settings = SettingsView(self)
        self.settings.back.connect(self.close_settings)
        self.stack.addWidget(self.settings)
        layout.addWidget(self.stack, 1)
        layout.addWidget(self.build_status())

        self.scrim = Scrim(root)
        self.scrim.hide()
        self.scrim.clicked.connect(self.close_sheet)
        self.sheet = VoiceSheet(self.icons, root)
        self.sheet.hide()
        shadow(self.sheet, 48, 0)

    def build_header(self) -> QWidget:
        header = QWidget()
        header.setObjectName("Header")
        header.setFixedHeight(56)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(24, 0, 16, 0)
        layout.setSpacing(12)
        self.mark = QLabel()
        self.mark.setFixedSize(22, 22)
        layout.addWidget(self.mark)
        layout.addSpacing(-3)
        layout.addWidget(label("kokorodoki", "AppName"))
        rule = QFrame()
        rule.setObjectName("Rule")
        rule.setFixedSize(1, 20)
        layout.addWidget(rule)
        doc = QHBoxLayout()
        doc.setSpacing(6)
        book = QLabel()
        self.icons.set(book, "book", "muted", 15)
        doc.addWidget(book)
        self.doc_label = label(self.doc_name, "DocName")
        doc.addWidget(self.doc_label)
        layout.addLayout(doc)
        layout.addStretch()

        self.chip = LayoutButton()
        self.chip.setObjectName("VoiceChip")
        self.chip.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chip.setToolTip("Voice, language and engine (V)")
        chip_layout = QHBoxLayout(self.chip)
        chip_layout.setContentsMargins(5, 5, 10, 5)
        chip_layout.setSpacing(10)
        self.chip_avatar = Avatar(30)
        chip_layout.addWidget(self.chip_avatar)
        who = QVBoxLayout()
        who.setSpacing(0)
        self.chip_name = label("", "ChipName")
        self.chip_engine = label("", "ChipEngine")
        who.addWidget(self.chip_name)
        who.addWidget(self.chip_engine)
        chip_layout.addLayout(who)
        chevron = QLabel()
        self.icons.set(chevron, "down", "ink", 15)
        chip_layout.addWidget(chevron)
        transparent(self.chip_name, self.chip_engine, chevron)
        layout.addWidget(self.chip)

        self.settings_button = tool_button("Settings (Ctrl+,)")
        self.icons.set(self.settings_button, "gear", "muted")
        layout.addWidget(self.settings_button)
        return header

    def build_pane(self) -> QWidget:
        self.pane = ReadingPane()
        self.pane.setAccessibleName("Text to read")
        self.empty = ClickArea(self.pane)
        self.empty.setObjectName("EmptyState")
        empty_layout = QVBoxLayout(self.empty)
        empty_layout.setContentsMargins(6, 0, 0, 0)
        empty_layout.setSpacing(0)
        title = label(EMPTY_TITLE, "EmptyTitle")
        title.setWordWrap(True)
        lead = label(EMPTY_LEAD, "EmptyLead")
        lead.setWordWrap(True)
        lead.setMaximumWidth(460)
        transparent(title, lead)
        empty_layout.addWidget(title)
        empty_layout.addSpacing(12)
        empty_layout.addWidget(lead)
        empty_layout.addSpacing(24)
        actions = QHBoxLayout()
        actions.setSpacing(10)
        for icon, text, keys, slot, primary in (
            ("paste", "Paste text", "Ctrl+Shift+V", self.paste_text, True),
            ("open", "Open a file", "Ctrl+O", self.choose_file, False),
            ("image", "Read an image", "Ctrl+Shift+O", self.choose_image, False),
        ):
            actions.addWidget(self.action_button(icon, text, keys, slot, primary))
        actions.addStretch()
        empty_layout.addLayout(actions)
        empty_layout.addSpacing(24)
        drop = QFrame()
        drop.setObjectName("DropHint")
        drop_layout = QHBoxLayout(drop)
        drop_layout.setContentsMargins(18, 18, 18, 18)
        drop_layout.setSpacing(12)
        drop_icon = QLabel()
        self.icons.set(drop_icon, "open", "muted")
        drop_layout.addWidget(drop_icon)
        drop_text = label(
            "Or drop a .txt, .md or .srt file, or a PNG or JPEG, anywhere on this window.",
            role="muted",
        )
        drop_text.setWordWrap(True)
        drop_layout.addWidget(drop_text, 1)
        transparent(drop, drop_icon, drop_text)
        empty_layout.addWidget(drop)
        empty_layout.addStretch()
        # A click on the empty state puts the caret in the pane
        self.empty.clicked.connect(self.pane.setFocus)

        self.pill = QPushButton(self.pane)
        self.pill.setObjectName("Pill")
        self.pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pill.setToolTip("Back to the current sentence (F)")
        # A click leaves the focus where it was; hiding a focused pill would
        # hand the focus on to the next button
        self.pill.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.icons.set(self.pill, "follow", "on-pill", 15)
        self.pill.hide()
        shadow(self.pill, 32, 8)
        self.pane_hint = label("", "PaneHint")
        self.pane_hint.setParent(self.pane)
        self.pane_hint.hide()
        self.spinner = Spinner(self.pane)
        self.pane.resized.connect(self.place_pane_overlays)
        return self.pane

    def action_button(self, icon: str, text: str, keys: str, slot, primary: bool):
        """A button with an icon, a label and its shortcut in a quieter tone"""
        button = LayoutButton()
        button.setToolTip(f"{text} ({keys})")
        button.setAccessibleName(text)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setProperty("layout", True)
        if primary:
            button.setProperty("kind", "primary")
        row = QHBoxLayout(button)
        row.setContentsMargins(14, 0, 14, 0)
        row.setSpacing(8)
        mark = QLabel()
        self.icons.set(mark, icon, "on-accent" if primary else "ink", 15)
        name = label(text, "ButtonTextPrimary" if primary else "ButtonText")
        hint = label(keys, "ButtonKeysPrimary" if primary else "ButtonKeys")
        transparent(mark, name, hint)
        row.addWidget(mark)
        row.addWidget(name)
        row.addWidget(hint)
        button.clicked.connect(slot)
        return button

    def place_pane_overlays(self) -> None:
        """Keep the empty state, pill and hint in place as the pane resizes"""
        viewport = self.pane.viewport().geometry()
        margin = ReadingPane.MARGIN
        # Starts where the caret is; may run wider than the column for its buttons
        left = viewport.x() + margin
        self.empty.setGeometry(
            left,
            viewport.y() + margin,
            max(100, min(EMPTY_WIDTH, self.pane.width() - left - 24)),
            max(100, viewport.height() - margin),
        )
        self.pill.adjustSize()
        self.pill.move(
            (self.pane.width() - self.pill.width()) // 2,
            self.pane.height() - self.pill.height() - 18,
        )
        self.pane_hint.adjustSize()
        self.pane_hint.move(self.pane.width() - self.pane_hint.width() - 20, 10)
        self.spinner.setGeometry(self.pane.rect())
        if self.following() and self.current is not None:
            self.pane.follow(animate=False)

    def build_dock(self) -> QWidget:
        dock = QWidget()
        dock.setObjectName("Dock")
        layout = QVBoxLayout(dock)
        layout.setContentsMargins(24, 12, 24, 12)
        layout.setSpacing(10)
        map_row = QWidget()
        map_layout = QHBoxLayout(map_row)
        map_layout.setContentsMargins(0, 0, 0, 0)
        map_layout.setSpacing(16)
        self.elapsed = label("00:00", "Clock")
        map_layout.addWidget(self.elapsed)
        self.time_bar = TimeBar()
        self.time_bar.setAccessibleName("Time bar")
        map_layout.addWidget(self.time_bar, 1)
        self.total = label("00:00", "ClockTotal")
        map_layout.addWidget(self.total)
        self.map = SentenceMap()
        self.map.setAccessibleName("Sentence map")
        map_layout.addWidget(self.map, 1)
        self.where = label("", "Where")
        self.where.setTextFormat(Qt.TextFormat.RichText)
        map_layout.addWidget(self.where)
        self.map_row = map_row
        layout.addWidget(map_row)
        self.banner = Banner()
        self.banner.hide()
        layout.addWidget(self.banner)

        controls = QGridLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setColumnStretch(0, 1)
        controls.setColumnStretch(2, 1)
        left = QHBoxLayout()
        left.setSpacing(8)
        self.open_button = QPushButton("Open")
        self.open_button.setToolTip("Open a text file, subtitles or an image (Ctrl+O)")
        self.icons.set(self.open_button, "open", "ink", 15)
        menu = QMenu(self.open_button)
        menu.addAction("Open a file…\tCtrl+O", self.choose_file)
        menu.addAction("Read text from an image…\tCtrl+Shift+O", self.choose_image)
        menu.addAction("Paste and replace\tCtrl+Shift+V", self.paste_text)
        menu.addSeparator()
        menu.addAction("Save the audio…\tCtrl+S", self.save_audio)
        self.open_button.setMenu(menu)
        left.addWidget(self.open_button)
        self.paste_button = tool_button("Paste and replace the text (Ctrl+Shift+V)")
        self.icons.set(self.paste_button, "paste", "muted")
        self.paste_button.clicked.connect(self.paste_text)
        left.addWidget(self.paste_button)
        self.save_button = tool_button("Save the audio as a WAV file (Ctrl+S)")
        self.save_button.setAccessibleName("Save the audio")
        self.icons.set(self.save_button, "save", "muted")
        self.save_button.clicked.connect(self.save_audio)
        left.addWidget(self.save_button)
        left.addStretch()
        controls.addLayout(left, 0, 0)

        transport = QHBoxLayout()
        transport.setSpacing(10)
        self.back_button = tool_button("Back one sentence (←)", "transport")
        self.icons.set(self.back_button, "prev", "ink")
        self.play_button = tool_button("Play (Space)")
        self.play_button.setObjectName("Play")
        self.next_button = tool_button("Next sentence (→)", "transport")
        self.icons.set(self.next_button, "next", "ink")
        self.stop_button = tool_button("Stop and go back to the start (S)", "transport")
        self.icons.set(self.stop_button, "stop", "ink", 15)
        transport.addWidget(self.back_button)
        transport.addSpacing(6)
        self.play_button.setIconSize(QSize(22, 22))
        transport.addWidget(self.play_button)
        transport.addSpacing(6)
        transport.addWidget(self.next_button)
        transport.addWidget(self.stop_button)
        controls.addLayout(transport, 0, 1)

        right = QHBoxLayout()
        right.setSpacing(10)
        right.addStretch()
        right.addWidget(label("Speed", role="muted"))
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(round(MIN_SPEED * 10), round(MAX_SPEED * 10))
        self.speed_slider.setValue(round(self.speed * 10))
        self.speed_slider.setFixedWidth(112)
        self.speed_slider.setPageStep(1)
        self.speed_slider.setAccessibleName("Speed")
        self.speed_slider.setToolTip("Speed ([ and ])")
        right.addWidget(self.speed_slider)
        self.speed_value = label(format_speed(self.speed), "SpeedValue")
        self.speed_value.setFixedWidth(40)
        self.speed_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        right.addWidget(self.speed_value)
        controls.addLayout(right, 0, 2)
        layout.addLayout(controls)
        return dock

    def build_status(self) -> QWidget:
        status = QWidget()
        status.setObjectName("StatusLine")
        status.setFixedHeight(30)
        layout = QHBoxLayout(status)
        layout.setContentsMargins(24, 0, 24, 0)
        layout.setSpacing(8)
        self.dot = Dot()
        layout.addWidget(self.dot)
        self.status_text = label("", "StatusText")
        layout.addWidget(self.status_text, 1)
        chip = QLabel()
        self.icons.set(chip, "chip", "muted", 15)
        layout.addWidget(chip)
        self.status_engine = label("Kokoro", "StatusEngine")
        layout.addWidget(self.status_engine)
        return status

    def connect_signals(self) -> None:
        bridge = self.bridge
        bridge.sentence.connect(self.on_sentence)
        bridge.finished.connect(self.on_finished)
        bridge.loaded.connect(self.on_loaded)
        bridge.load_failed.connect(self.on_load_failed)
        bridge.language_loaded.connect(self.on_language_loaded)
        bridge.analysed.connect(self.on_analysed)
        bridge.ocr_done.connect(self.on_ocr_done)
        bridge.ocr_on_cpu.connect(self.on_ocr_on_cpu)
        bridge.export_progress.connect(self.on_export_progress)
        bridge.export_done.connect(self.on_export_done)
        self.pane.textChanged.connect(self.on_text_changed)
        self.pane.clicked_at.connect(self.on_text_clicked)
        self.pane.user_scrolled.connect(self.on_user_scrolled)
        self.map.jump.connect(self.jump_to)
        self.time_bar.seek.connect(self.seek_time)
        self.pill.clicked.connect(self.follow_again)
        self.play_button.clicked.connect(self.play_pause)
        self.back_button.clicked.connect(self.back_sentence)
        self.next_button.clicked.connect(self.next_sentence)
        self.stop_button.clicked.connect(lambda: self.stop("Stopped"))
        self.speed_slider.valueChanged.connect(lambda value: self.set_speed(value / 10))
        self.chip.clicked.connect(self.toggle_sheet)
        self.settings_button.clicked.connect(self.open_settings)
        self.sheet.voice_chosen.connect(self.change_voice)
        self.sheet.language_chosen.connect(self.change_language)
        self.sheet.close_requested.connect(self.close_sheet)
        hints = QGuiApplication.styleHints()
        hints.colorSchemeChanged.connect(lambda scheme: self.apply_theme())
        QApplication.instance().installEventFilter(self)

    def add_shortcuts(self) -> None:
        """Shortcuts with Ctrl; single keys go through eventFilter"""
        for keys, slot in (
            ("Ctrl+O", self.choose_file),
            ("Ctrl+Shift+O", self.choose_image),
            ("Ctrl+Shift+V", self.paste_text),
            ("Ctrl+S", self.save_audio),
            ("Ctrl+,", self.open_settings),
            ("Ctrl+Shift+L", self.switch_theme),
            ("Ctrl+Q", self.close),
        ):
            action = QAction(self)
            action.setShortcut(QKeySequence(keys))
            action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            action.triggered.connect(slot)
            self.addAction(action)

    # ----- Theme and appearance -----

    def system_dark(self) -> bool | None:
        scheme = QGuiApplication.styleHints().colorScheme()
        if scheme == Qt.ColorScheme.Dark:
            return True
        if scheme == Qt.ColorScheme.Light:
            return False
        return None

    def apply_theme(self) -> None:
        """Draw everything in the chosen theme"""
        theme = resolve_theme(self.theme_choice, self.system_dark())
        TOKENS.clear()
        TOKENS.update(THEMES[theme])
        app = QApplication.instance()
        app.setStyleSheet(build_stylesheet(TOKENS, self.ui_font, self.reading_font))
        set_palette(app)
        self.icons.redraw()
        self.mark.setPixmap(mark_pixmap(22))
        self.settings.about_mark.setPixmap(mark_pixmap(56))
        self.banner.refresh_icon()
        self.pane.refresh_highlight()
        for card_key, card in self.settings.theme_cards.items():
            card.setChecked(card_key == self.theme_choice)
        # The app style sheet's QWidget font rule just reset the reading font
        self.pane.set_reading_font(self.reading_font, TEXT_SIZES[self.text_size])
        for widget in self.findChildren(QWidget):
            widget.update()
        self.refresh()

    def set_theme_choice(self, choice: str) -> None:
        self.theme_choice = choice
        self.prefs.setValue("theme", choice)
        self.apply_theme()

    def switch_theme(self) -> None:
        """Ctrl+Shift+L: Evening <-> Morning"""
        current = resolve_theme(self.theme_choice, self.system_dark())
        self.set_theme_choice(other_theme(current))

    def set_text_size(self, size: str) -> None:
        self.text_size = size
        self.prefs.setValue("text_size", size)
        self.pane.set_reading_font(self.reading_font, TEXT_SIZES[size])
        self.settings.text_size_hint.setText(
            f"Reading text only, {TEXT_SIZES[size]} px"
        )
        if self.following() and self.current is not None:
            self.pane.follow(animate=False)

    def set_fade(self, fade: bool) -> None:
        self.fade = fade
        self.prefs.setValue("fade", fade)
        self.pane.fade = fade
        self.pane.refresh_highlight()

    def set_follow(self, follow: bool) -> None:
        self.follow_voice = follow
        self.prefs.setValue("follow", follow)
        self.follow_again()

    # ----- State -----

    def state(self) -> str:
        """idle, playing or paused; whether playback is held comes from the player"""
        if not self.session_active or self.player is None:
            return "idle"
        return "paused" if self.player.paused else "playing"

    def can_play(self) -> bool:
        return self.player is not None and not self.loading and not self.empty_text()

    def empty_text(self) -> bool:
        return self.pane.document().isEmpty()

    def set_status(self, text: str, tone: str = "muted") -> None:
        self.status_text.setText(text)
        self.dot.set_tone(tone)

    def refresh(self) -> None:
        """Bring the controls in line with the state"""
        state = self.state()
        playable = self.can_play()
        playing = state == "playing"
        self.play_button.setEnabled(playable or state != "idle")
        tip = "Pause (Space)" if playing else "Play (Space)"
        self.play_button.setToolTip(tip)
        self.play_button.setAccessibleName(tip.split(" (")[0])
        self.play_button.setIcon(self.play_icon("pause" if playing else "play"))
        active = state != "idle"
        for button in (self.back_button, self.next_button, self.stop_button):
            button.setEnabled(active)
        self.chip_avatar.set_loading(self.loading)
        self.update_pane_mode()
        self.update_progress()
        self.update_chip()
        self.pill.setVisible(active and self.scrolled_away and self.current is not None)
        if self.pill.isVisible():
            self.pill.setText(f"Back to sentence {self.current + 1}")
            self.pill.adjustSize()
            self.pill.move(
                (self.pane.width() - self.pill.width()) // 2,
                self.pane.height() - self.pill.height() - 18,
            )

    def play_icon(self, name: str):
        """The play or pause icon, made once per theme (refresh runs per keystroke)"""
        key = (name, TOKENS["accent"])
        if key not in self.play_icons:
            icon = svg_icon(name, "on-accent", 22)
            # Its fill turns to line when disabled, so the icon goes muted
            disabled = svg_icon("play", "muted", 22).pixmap(22, 22)
            icon.addPixmap(disabled, icon.Mode.Disabled)
            self.play_icons[key] = icon
        return self.play_icons[key]

    def update_pane_mode(self) -> None:
        """Locked while a session reads it, unless E unlocked it"""
        locked = self.session_active and not self.editing_session
        if self.pane.isReadOnly() != locked:
            self.pane.setReadOnly(locked)
        self.pane.viewport().setCursor(
            Qt.CursorShape.PointingHandCursor if locked else Qt.CursorShape.IBeamCursor
        )
        hint = ""
        if self.editing_session:
            hint = "Editing. Esc to stop"
        elif self.state() == "paused":
            hint = "Press E to edit"
        self.pane_hint.setText(hint)
        self.pane_hint.setVisible(bool(hint))
        self.pane_hint.adjustSize()
        self.pane_hint.move(self.pane.width() - self.pane_hint.width() - 20, 10)

    def update_progress(self) -> None:
        analysis = self.analysis
        lengths = analysis.lengths if analysis is not None else []
        if self.empty_text():
            lengths = []
        rate = round(self.rate.rate, 1)
        key = (id(lengths), len(lengths), self.map_mode, rate, self.timed_count())
        if key != self.map_key:
            self.map_key = key
            durations = {
                index: sum(parts.values()) for index, parts in self.chunk_times.items()
            }
            self.weights = sentence_weights(lengths, durations, rate)
            self.map.set_lengths(sentence_weights(lengths, durations, rate, True))
        timed = self.map_mode == "time"
        for widget in (self.elapsed, self.time_bar, self.total):
            widget.setVisible(timed)
        self.map.setVisible(not timed)
        self.where.setVisible(not timed)
        self.update_clock()
        if timed and self.state() == "playing":
            self.clock_timer.start()
        else:
            self.clock_timer.stop()
        self.map.set_current(self.current if self.session_active else None)
        if not lengths and not self.empty_text():
            self.where.setText("")
            return
        index = self.current if self.session_active else None
        paused = self.state() == "paused"
        bold, rest = progress_text(index, lengths, self.speed, paused, self.rate.rate)
        ink = TOKENS["ink"]
        self.where.setText(
            f'<span style="color:{ink};font-weight:600">{bold}</span>{rest}'
        )

    def update_chip(self) -> None:
        name = voice_name(self.voice)
        self.chip_avatar.set_voice(name[:1], avatar_colours(self.voice))
        self.chip_name.setText(name)
        language = get_language_map().get(self.language, self.language)
        self.chip_engine.setText(f"Kokoro, {language}")
        if self.chip.property("open") != self.sheet.isVisible():
            self.chip.setProperty("open", self.sheet.isVisible())
            self.chip.style().unpolish(self.chip)
            self.chip.style().polish(self.chip)
        engine = "Kokoro"
        if self.device_label:
            engine = f"Kokoro on {self.device_label}"
        self.status_engine.setText(engine)

    def elapsed_seconds(self) -> float:
        """Seconds at 1× from the start of the text to what is heard now"""
        index = self.current
        if not self.session_active or index is None or not self.weights:
            return 0.0
        within = 0.0
        chunk = self.playing_chunk
        if chunk is not None and chunk[0] == index:
            info = chunk[1]
            parts = self.chunk_times.get(index, {})
            within = sum(time for part, time in parts.items() if part < info.part)
            position_of = getattr(self.player, "chunk_position", None)
            position = position_of() if position_of is not None else None
            if position is not None:
                within += position * info.speed
        return time_at(self.weights, index, within)

    def update_clock(self) -> None:
        """Elapsed and total time on each side of the time bar"""
        if self.map_mode != "time":
            return
        speed = max(self.speed, 0.1)
        total = sum(self.weights) if not self.empty_text() else 0.0
        elapsed = min(self.elapsed_seconds(), total)
        self.elapsed.setText(format_clock(elapsed / speed))
        self.total.setText(format_clock(total / speed))
        self.time_bar.set_progress(elapsed / total if total > 0 else 0.0, total / speed)

    def seek_time(self, fraction: float) -> None:
        """Read from the word at a point of the time bar"""
        point = seek_point(self.weights, fraction * sum(self.weights))
        if point is None or self.analysis is None:
            return
        index, share = point
        start_char = None
        span = self.analysis.spans[index] if index < len(self.analysis.spans) else None
        if span is not None and share > 0:
            words = word_spans(self.analysis.text, *span)
            target = span[0] + share * (span[1] - span[0])
            word = max(0, bisect_right([start for start, _ in words], target) - 1)
            if word > 0:
                start_char = words[word][0]
        self.jump_to(index, None, start_char)

    def timed_count(self) -> int:
        """How many chunks were timed, so the map knows when to lay out again"""
        return sum(len(parts) for parts in self.chunk_times.values())

    def set_map_mode(self, mode: str) -> None:
        self.map_mode = mode
        self.prefs.setValue("map_mode", mode)
        self.update_progress()

    def busy(self, kind: str, text: str) -> None:
        """Show the spinner over the text for a long wait"""
        self.waits.pop(kind, None)
        self.waits[kind] = text
        self.spinner.start(text)

    def idle(self, kind: str) -> None:
        """End a long wait; the spinner goes when none is left"""
        self.waits.pop(kind, None)
        if self.waits:
            self.spinner.start(list(self.waits.values())[-1])
        else:
            self.spinner.stop()

    def set_loading(self, loading: bool, status: str = "", spin: bool = True) -> None:
        self.loading = loading
        if loading and spin:
            self.busy("load", status)
        else:
            self.idle("load")
        if status:
            self.set_status(status, "muted")
        self.refresh()
        if self.sheet.isVisible():
            self.sheet.set_state(self.language, self.voice, self.device_label, loading)

    # ----- Engine loading (worker thread) -----

    def load_engine(self) -> None:
        """Load Kokoro in a thread; only the status line says so"""
        self.hide_error()
        self.set_loading(True, "Loading Kokoro…", spin=False)
        threading.Thread(target=self._load_engine, daemon=True).start()

    def _load_engine(self) -> None:
        try:
            from kokorodoki import run

            pipeline = run.load_pipeline(self.language, self.args.device)
            from kokorodoki.player import TTSPlayer

            player = TTSPlayer(pipeline, self.language, self.voice, self.speed, False)
        except Exception as e:
            print(f"Couldn't load Kokoro: {e}")
            self.bridge.load_failed.emit(short_error(str(e) or type(e).__name__))
            return
        self.bridge.loaded.emit(player)

    def on_loaded(self, player) -> None:
        self.player = player
        try:
            gpu = player.pipeline.model.device.type == "cuda"
        except AttributeError:
            gpu = False
        self.device_label = "GPU" if gpu else "CPU"
        self.update_about()
        self.set_loading(False)
        self.set_status("Ready", "muted")
        self.analyse()

    def on_load_failed(self, error: str) -> None:
        self.set_loading(False)
        self.show_error("warn", "Couldn't load Kokoro", error, self.load_engine)
        self.set_status("The voice didn't load", "danger")

    # ----- Text and sentences -----

    def on_text_changed(self) -> None:
        if self.pane.formatting:
            return
        self.text_revision += 1
        self.analysis = None
        self.chunk_times = {}
        self.cancel_pending("Ready")
        self.update_empty_state()
        if self.session_active:
            # The text being read changed under it
            self.stop("The text changed, so reading stopped")
        if self.empty_text():
            self.set_doc_name("New text")
        self.analyse_timer.start()
        self.refresh()

    def update_empty_state(self) -> None:
        self.empty.setVisible(self.empty_text())

    def set_doc_name(self, name: str) -> None:
        self.doc_name = name
        self.doc_label.setText(name)

    def analyse(self) -> None:
        """Split the text into sentences in a thread; huge texts take a while"""
        self.analyse_timer.stop()
        if self.player is None:
            return
        text = self.pane.toPlainText()
        if not has_text(text):
            self.analysis = Analysis(self.text_revision, "", [], [], [], [])
            self.cancel_pending("Type or paste some text first")
            self.refresh()
            return
        self.analysis_job += 1
        threading.Thread(
            target=self._analyse,
            args=(
                self.analysis_job,
                self.text_revision,
                text,
                self.player.nltk_language,
            ),
            daemon=True,
        ).start()

    def _analyse(self, job: int, revision: int, text: str, language: str) -> None:
        try:
            sentences = split_text_to_sentences(text, language)
            spans = sentence_spans(text, sentences)
            result = Analysis(
                revision,
                language,
                sentences,
                spans,
                span_starts(spans),
                [len(sentence) for sentence in sentences],
                text,
            )
        except Exception as e:
            print(f"Couldn't split the text into sentences: {e}")
            result = Analysis(revision, language, [], [], [], [])
        self.bridge.analysed.emit(job, result)

    def on_analysed(self, job: int, analysis: Analysis) -> None:
        if job != self.analysis_job or analysis.revision != self.text_revision:
            return
        self.analysis = analysis
        self.refresh()
        if self.pending_start is not None:
            position, index, paused, start_char = self.pending_start
            self.pending_start = None
            if position is not None:
                # The text may have split differently (another language)
                index = sentence_at(analysis.starts, position) or 0
            span = analysis.spans[index] if index < len(analysis.spans) else None
            if start_char is not None and (span is None or start_char >= span[1]):
                start_char = None
            self._start(index, paused, start_char)

    def cancel_pending(self, status: str) -> None:
        """Forget a start waiting for the split, so it can't start later on its own"""
        if self.pending_start is None:
            return
        self.pending_start = None
        if status:
            self.set_status(status, "muted")

    def set_text(self, text: str, name: str) -> None:
        """Replace the text, e.g. from a file"""
        self.stop("")
        self.pending_start = None
        self.editing_session = False
        self.pane.set_plain_text(text)
        # A whole new text needs no typing pause before it is split
        self.analyse()
        self.pane.verticalScrollBar().setValue(0)
        self.set_doc_name(name)
        self.dismiss_error()
        self.play_button.setFocus()

    # ----- Playback -----

    def play_pause(self) -> None:
        state = self.state()
        if state == "playing":
            self.player.pause_playback()
            self.rate_mark = None
            self.set_status("Paused. Space resumes, ← → move by sentence", "muted")
        elif state == "paused":
            self.editing_session = False
            self.player.resume_playback()
            self.set_status("Reading", "ok")
        elif self.can_play():
            self.start_from(0)
        elif self.empty_text():
            self.set_status("Type or paste some text first", "muted")
        self.refresh()

    def start_from(
        self,
        index: int,
        paused: bool = False,
        position: int | None = None,
        start_char: int | None = None,
    ) -> None:
        """Read from sentence index (or the one at position), once the text is split

        start_char, inside that sentence, is the word to start from.
        """
        if not self.can_play():
            return
        analysis = self.analysis
        current = analysis is not None and analysis.revision == self.text_revision
        if current and analysis.language == self.player.nltk_language:
            self._start(index, paused, start_char)
            return
        if current and position is None and 0 < index < len(analysis.starts):
            # Kept as a place in the text: a new split may number it differently
            position = analysis.starts[index]
        self.pending_start = (position, index, paused, start_char)
        self.set_status("Preparing the text…", "muted")
        self.analyse()

    def _start(self, index: int, paused: bool, start_char: int | None = None) -> None:
        sentences = self.analysis.sentences if self.analysis else []
        if not sentences:
            self.set_status("There is nothing to read in this text", "muted")
            return
        index = max(0, min(index, len(sentences) - 1))
        reading = sentences[index:]
        span = self.analysis.spans[index]
        if (
            start_char is not None
            and span is not None
            and span[0] < start_char < span[1]
        ):
            # From the clicked word to the end of its sentence
            reading = [self.analysis.text[start_char : span[1]], *reading[1:]]
        else:
            start_char = None
        previous = self.worker
        self.end_session()
        token = self.token
        stop_event = self.session_stop
        self.session_active = True
        self.editing_session = False
        self.offset = index
        self.start_char = start_char
        self.part_words = {}
        self.playing_chunk = None
        self.clear_word()
        self.scrolled_away = False
        # Set now on the UI thread; a pause while the old playback ends is kept
        if paused:
            self.player.pause_playback()
        else:
            self.player.resume_playback()
        self.worker = threading.Thread(
            target=self._speak,
            args=(token, stop_event, previous, reading),
            daemon=True,
        )
        self.worker.start()
        self.hide_error()
        self.show_sentence(index)
        self.set_status("Paused" if paused else "Reading", "muted" if paused else "ok")
        self.refresh()

    def end_session(self) -> None:
        """Stop the current playback; signals still on their way from it are dropped"""
        self.session_stop.set()
        if self.session_active:
            self.player.stop_playback(False)
        self.token += 1
        self.session_stop = threading.Event()
        self.rate_mark = None

    def _speak(
        self,
        token: int,
        stop_event: threading.Event,
        previous: threading.Thread | None,
        sentences,
    ) -> None:
        """Worker: wait for the last playback to end, then read"""

        def on_sentence(index: int, info=None) -> None:
            if token != self.token:
                # Outdated: a Stop or a new start came first
                stop_event.set()
                return
            self.bridge.sentence.emit(token, index, info)

        error = ""
        try:
            if previous is not None:
                # Two generations must never share the pipeline; this waits off
                # the UI thread, so the window stays responsive
                previous.join()
            if stop_event.is_set():
                return
            # The session plays under stop_event, made on the UI thread, so a
            # Stop that comes before speak() starts it is never lost
            played = self.player.speak(
                sentences,
                console_mode=False,
                on_sentence=on_sentence,
                start_paused=self.player.paused,
                stop_event=stop_event,
            )
            if not played:
                error = self.player.device_error or "Playback failed"
        except Exception as e:
            error = str(e) or type(e).__name__
        finally:
            self.bridge.finished.emit(token, error)

    def on_sentence(self, token: int, index: int, info=None) -> None:
        if token != self.token:
            return
        index += self.offset
        if index != self.current:
            self.time_sentence(index)
        self.show_sentence(index)
        if info is not None:
            # A sentence read from a clicked word isn't timed whole
            if index != self.offset or self.start_char is None:
                self.chunk_times.setdefault(index, {})[info.part] = (
                    info.duration * info.speed
                )
            self.set_chunk(index, info)
        self.playing_chunk = (index, info) if info is not None else None
        self.refresh()

    def set_chunk(self, index: int, info) -> None:
        """Match the chunk's spoken words to the shown ones, for the word highlight"""
        analysis = self.analysis
        span = None
        if analysis is not None and 0 <= index < len(analysis.spans):
            span = analysis.spans[index]
        if span is None or not info.words:
            self.clear_word()
            return
        start = span[0]
        if index == self.offset and self.start_char is not None:
            start = self.start_char
        shown = word_spans(analysis.text, start, span[1])
        first = self.part_words.get((index, info.part), 0)
        spoken = [word for word, _, _ in info.words]
        matched = align_words([analysis.text[a:b] for a, b in shown], spoken, first)
        if not matched:
            self.clear_word()
            return
        self.part_words[(index, info.part + 1)] = matched[-1] + 1
        times = [(start, end) for _, start, end in info.words]
        self.chunk = (times, [shown[i] for i in matched])
        self.tick_word()
        self.word_timer.start()

    def tick_word(self) -> None:
        """Highlight the word the player is saying now"""
        if self.chunk is None or self.player is None:
            self.word_timer.stop()
            return
        position_of = getattr(self.player, "chunk_position", None)
        position = position_of() if position_of is not None else None
        if position is None:
            return
        times, spans = self.chunk
        word = timed_word(times, position)
        self.pane.set_word(spans[word if word is not None else 0])

    def clear_word(self) -> None:
        self.chunk = None
        self.word_timer.stop()
        self.pane.set_word(None)

    def time_sentence(self, index: int) -> None:
        """Learn the speaking rate from how long the last sentence played"""
        now = time.monotonic()
        mark = self.rate_mark
        self.rate_mark = None
        if self.state() != "playing":
            return
        if mark is not None and index == mark[0] + 1 and self.analysis is not None:
            first, started, speed = mark
            if self.rate_settle > 0:
                self.rate_settle -= 1
            elif first < len(self.analysis.lengths):
                self.rate.add(self.analysis.lengths[first], now - started, speed)
        self.rate_mark = (index, now, self.speed)

    def show_sentence(self, index: int) -> None:
        """Highlight a sentence and keep it in view"""
        self.current = index
        analysis = self.analysis
        span = None
        if analysis is not None and 0 <= index < len(analysis.spans):
            span = analysis.spans[index]
        read_end = span[0] if span else (analysis.starts[index] if analysis else 0)
        self.pane.set_highlight(span, read_end)
        if self.following() and span is not None:
            self.pane.follow()

    def on_finished(self, token: int, error: str) -> None:
        if token != self.token:
            return
        self.session_active = False
        self.editing_session = False
        last = self.current
        self.current = None
        self.playing_chunk = None
        self.clear_word()
        self.pane.set_highlight(None, 0)
        if error:
            print(f"Playback error: {error}")
            title, hint = error_banner(error)
            icon = "alert" if title.startswith("No sound") else "warn"
            self.show_error(
                icon, title, hint, lambda: self.retry_from(last or 0), "Try again"
            )
            self.set_status(
                "Couldn't open a sound device" if icon == "alert" else title, "danger"
            )
        else:
            self.set_status("Finished", "muted")
        self.refresh()

    def retry_from(self, index: int) -> None:
        self.hide_error()
        self.start_from(index)

    def stop(self, status: str = "Stopped") -> None:
        # A start waiting for the split is dropped too, also when idle
        self.cancel_pending(status)
        if not self.session_active:
            return
        self.end_session()
        self.session_active = False
        self.editing_session = False
        self.current = None
        self.clear_word()
        self.pane.set_highlight(None, 0)
        if status:
            self.set_status(status, "muted")
        self.refresh()

    def back_sentence(self) -> None:
        if self.session_active:
            self.rate_mark = None
            self.player.back_sentence()

    def next_sentence(self) -> None:
        if self.session_active:
            self.rate_mark = None
            self.player.skip_sentence()

    def jump_to(
        self, index: int, position: int | None = None, start_char: int | None = None
    ) -> None:
        """Read from a sentence (or a word in it) picked on the map or in the text"""
        if not self.can_play():
            return
        self.start_from(index, self.state() == "paused", position, start_char)

    def on_text_clicked(self, position: int) -> None:
        analysis = self.analysis
        if not self.session_active or analysis is None:
            return
        index = sentence_at(analysis.starts, position)
        if index is None:
            return
        # A click on a word reads from it; between words, from the sentence
        start_char = None
        span = analysis.spans[index]
        if span is not None and span[0] <= position < span[1]:
            words = word_spans(analysis.text, *span)
            word = word_at(words, position)
            if word is not None and word > 0:
                start_char = words[word][0]
        if start_char is not None or index != self.current:
            self.jump_to(index, position, start_char)

    def set_speed(self, speed: float) -> None:
        self.speed = round(speed, 1)
        if self.speed_slider.value() != round(self.speed * 10):
            self.speed_slider.setValue(round(self.speed * 10))
        self.speed_value.setText(format_speed(self.speed))
        if self.player is not None and self.player.change_speed(self.speed):
            # Chunks made at the old speed play first; they aren't timed
            self.rate_mark = None
            self.rate_settle = SPEED_SETTLE_SENTENCES
            if self.session_active:
                # Made again once the slider rests, not on every step
                self.speed_timer.start()
        self.update_progress()

    def following(self) -> bool:
        """Whether the view scrolls along with the voice"""
        return self.follow_voice and not self.scrolled_away

    def on_user_scrolled(self) -> None:
        if self.session_active and self.follow_voice and not self.scrolled_away:
            self.scrolled_away = True
            self.refresh()

    def follow_again(self) -> None:
        self.scrolled_away = False
        if self.current is not None:
            self.pane.follow()
        self.refresh()

    def edit_text(self) -> None:
        """E: unlock the text; reading pauses first"""
        if self.state() == "playing":
            self.player.pause_playback()
            self.rate_mark = None
        if self.session_active:
            self.editing_session = True
        self.update_pane_mode()
        self.pane.setFocus()
        self.set_status("Editing. Press Esc to use the shortcuts", "muted")
        self.refresh()

    def leave_editing(self) -> None:
        self.editing_session = False
        self.play_button.setFocus()
        self.set_status("Space plays or pauses, ← → move by sentence", "muted")
        self.refresh()

    # ----- Voice and language -----

    def toggle_sheet(self) -> None:
        if self.sheet.isVisible():
            self.close_sheet()
        else:
            self.open_sheet()

    def open_sheet(self) -> None:
        if self.stack.currentIndex() != 0:
            self.close_settings()
        self.sheet.set_state(self.language, self.voice, self.device_label, self.loading)
        self.place_sheet()
        self.scrim.show()
        self.sheet.show()
        self.scrim.raise_()
        self.sheet.raise_()
        self.sheet.search.setFocus()
        self.update_chip()

    def close_sheet(self) -> None:
        if not self.sheet.isVisible():
            return
        self.sheet.hide()
        self.scrim.hide()
        self.chip.setFocus()
        self.update_chip()

    def place_sheet(self) -> None:
        root = self.centralWidget()
        top = 56
        width = VoiceSheet.WIDTH
        self.sheet.setGeometry(root.width() - width, top, width, root.height() - top)
        self.scrim.setGeometry(0, top, root.width() - width, root.height() - top)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.sheet.isVisible():
            self.place_sheet()

    def change_voice(self, voice: str) -> None:
        if self.player is None or self.loading:
            return
        if not voice.startswith(self.language):
            # Another language's voice: its language loads in a thread first
            self.change_language(voice[0], voice)
            return
        if self.player.change_voice(voice, self.args.device):
            self.voice = self.player.voice
            self.regenerate()
            self.set_status(f"Voice set to {voice_name(voice)}", "muted")
            self.sheet.set_state(self.language, self.voice, self.device_label, False)
            self.refresh()

    def regenerate(self) -> None:
        """Read on with the current voice and speed after the chunk playing"""
        self.speed_timer.stop()
        if self.session_active and self.player is not None:
            regenerate = getattr(self.player, "regenerate", None)
            if regenerate is not None:
                regenerate()

    def change_language(self, code: str, voice: str | None = None) -> None:
        if self.player is None or self.loading or code == self.language:
            return
        name = get_language_map()[code]
        self.set_loading(True, f"Loading {name}…")
        threading.Thread(
            target=self._load_language, args=(code, voice), daemon=True
        ).start()

    def _load_language(self, code: str, voice: str | None = None) -> None:
        try:
            self.player.change_language(code, self.args.device, voice)
            self.reader.set_language(code)
        except Exception as e:
            self.bridge.language_loaded.emit(code, str(e) or type(e).__name__)
            return
        self.bridge.language_loaded.emit(code, "")

    def on_language_loaded(self, code: str, error: str) -> None:
        name = get_language_map()[code]
        if error:
            print(f"Couldn't load {name}: {error}")
            self.set_loading(False)
            self.show_error(
                "warn",
                f"Couldn't load {name}",
                short_error(error),
                lambda: self.change_language(code),
                "Retry",
            )
            self.set_status(f"Couldn't load {name}", "danger")
            self.sheet.set_state(self.language, self.voice, self.device_label, False)
            return
        self.language = self.player.language
        self.voice = self.player.voice
        # A "Couldn't load" banner from an earlier try is out of date now
        self.hide_error()
        self.set_loading(False, f"Language set to {name}")
        # Read on in the new language and voice from the next sentence
        self.regenerate()
        # Sentences split differently in another language
        if not self.session_active:
            self.analysis = None
            self.analyse()

    # ----- Opening text, images and the clipboard -----

    def choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open a text file, subtitles or an image",
            "",
            f"Text and images ({TEXT_FILTER} {IMAGE_FILTER});;"
            f"Text ({TEXT_FILTER});;Images ({IMAGE_FILTER});;All files (*)",
        )
        if path:
            self.open_path(path)

    def choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Read text from an image", "", f"Images ({IMAGE_FILTER})"
        )
        if path:
            self.read_image(path, os.path.basename(path))

    def open_path(self, path: str) -> None:
        name = os.path.basename(path)
        if is_image_file(path):
            self.read_image(path, name)
            return
        try:
            if is_subtitle_file(path):
                # Only the subtitles are read, not their numbers and timestamps;
                # their line breaks are layout, so each is one line
                text = "\n\n".join(
                    " ".join(entry.text.split()) for entry in parse_srt_file(path)
                )
            else:
                with open(path, encoding="utf-8-sig") as file:
                    text = file.read()
        except UnicodeDecodeError:
            self.show_error(
                "warn", f"Couldn't open {name}", "It isn't a UTF-8 text file.", None
            )
            return
        except OSError as e:
            print(f"Couldn't open {path}: {e}")
            self.show_error("warn", f"Couldn't open {name}", short_error(str(e)), None)
            return
        self.set_text(text, name)
        self.set_status(f"Opened {name}", "muted")

    def read_image(self, source: str | bytes, name: str) -> None:
        """Read the text of an image (OCR) in a thread"""
        self.ocr_token += 1
        self.ocr_on_cpu = False
        self.ocr_cpu_before = not self.reader.gpu
        # A new image is a new text: an old warning or error is out of date
        self.dismiss_error()
        where = " on the CPU" if self.ocr_cpu_before else ""
        self.busy("ocr", f"Reading the image{where}…")
        self.set_status(f"Finding text in {name}…", "muted")
        threading.Thread(
            target=self._read_image, args=(self.ocr_token, source, name), daemon=True
        ).start()

    def _read_image(self, token: int, source: str | bytes, name: str) -> None:
        try:
            # Read here, not by easyocr: OpenCV can't open non-ASCII paths on Windows
            data = source if isinstance(source, bytes) else Path(source).read_bytes()
            reason = check_image(data)
            if reason is not None:
                self.bridge.ocr_done.emit(token, name, "", reason)
                return
            # Called from this thread, so it only emits
            text = ocr_text(
                self.reader.readtext(
                    data, on_cpu=lambda: self.bridge.ocr_on_cpu.emit(token)
                )
            )
            self.bridge.ocr_done.emit(token, name, text, "")
        except Exception as e:
            print(f"Couldn't read {name}: {e}")
            self.bridge.ocr_done.emit(token, name, "", str(e) or type(e).__name__)

    def on_ocr_done(self, token: int, name: str, text: str, error: str) -> None:
        if token != self.ocr_token:
            return
        self.idle("ocr")
        if error:
            self.show_error("warn", f"Couldn't read {name}", short_error(error), None)
            self.set_status(f"Couldn't read {name}: {short_error(error)}", "danger")
        elif not has_text(text):
            self.show_error(
                "warn",
                f"No text found in {name}",
                "Try a sharper image, or one with larger text.",
                None,
            )
            self.set_status("No text found in the image", "muted")
        else:
            # Kept only if not dismissed or timed out while reading
            warned = self.banner.isVisible() and self.banner.tone == "warn"
            self.set_text(text, name)
            note = ""
            if self.ocr_on_cpu:
                note = " (on the CPU, GPU memory full)"
            elif self.ocr_cpu_before:
                note = " (on the CPU)"
            self.set_status(f"Text found in {name}{note}", "muted")
            if warned:
                # set_text cleared it
                self.show_gpu_warning()
        self.ocr_on_cpu = False

    def on_ocr_on_cpu(self, token: int) -> None:
        if token != self.ocr_token:
            return
        self.ocr_on_cpu = True
        self.show_gpu_warning()
        if "ocr" in self.waits:
            self.busy("ocr", "Reading the image on the CPU…")
        self.set_status(
            "GPU memory full, reading the image on the CPU (slower)", "muted"
        )

    def show_gpu_warning(self) -> None:
        self.show_warning("GPU memory full", "Reading the image on the CPU, slower.")

    # ----- Saving the audio -----

    def save_audio(self) -> None:
        """Ctrl+S: save the text, read with the current voice and speed, to a WAV file"""
        if self.export_stop is not None:
            self.set_status("The audio is still being saved", "muted")
            return
        if self.player is None or self.loading or self.empty_text():
            self.set_status("Nothing to save yet", "muted")
            return
        analysis = self.analysis
        if analysis is None or analysis.revision != self.text_revision:
            self.set_status("Preparing the text, try again in a moment", "muted")
            self.analyse()
            return
        if not analysis.sentences:
            self.set_status("There is nothing to read in this text", "muted")
            return
        stem = os.path.splitext(self.doc_name)[0] or "kokorodoki"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the audio", f"{stem}.wav", "WAV audio (*.wav)"
        )
        if not path:
            return
        if not path.lower().endswith(".wav"):
            path += ".wav"
        self.export_token += 1
        self.export_stop = threading.Event()
        self.busy("save", "Saving the audio…")
        self.set_status("Saving the audio…", "muted")
        self.export_thread = threading.Thread(
            target=self._save_audio,
            args=(self.export_token, self.export_stop, list(analysis.sentences), path),
            daemon=True,
        )
        self.export_thread.start()

    def _save_audio(self, token: int, stop: threading.Event, sentences, path) -> None:
        def progress(done: int, total: int) -> None:
            self.bridge.export_progress.emit(token, done, total)

        error = ""
        try:
            saved = self.player.generate_audio_file(
                sentences, path, on_progress=progress, stop_event=stop
            )
            if not saved and not stop.is_set():
                error = self.player.export_error or "Saving failed"
        except Exception as e:
            error = str(e) or type(e).__name__
        self.bridge.export_done.emit(token, path, error)

    def on_export_progress(self, token: int, done: int, total: int) -> None:
        if token == self.export_token and total:
            text = f"Saving the audio… {round(100 * done / total)}%"
            self.set_status(text, "muted")
            if "save" in self.waits:
                self.busy("save", text)

    def on_export_done(self, token: int, path: str, error: str) -> None:
        if token != self.export_token:
            return
        self.export_stop = None
        self.idle("save")
        name = os.path.basename(path)
        if error:
            print(f"Couldn't save {path}: {error}")
            self.show_error("warn", f"Couldn't save {name}", short_error(error), None)
            self.set_status(f"Couldn't save {name}", "danger")
        else:
            self.set_status(f"Saved {name}", "ok")

    def paste_text(self) -> None:
        """Replace the text with the clipboard's text, or the text in its image"""
        mime = QApplication.clipboard().mimeData()
        if mime is not None and mime.hasText() and has_text(mime.text()):
            self.set_text(mime.text(), "Pasted text")
            self.set_status("Pasted the clipboard", "muted")
        elif mime is not None and mime.hasImage():
            buffer = QBuffer()
            buffer.open(QBuffer.OpenModeFlag.WriteOnly)
            QApplication.clipboard().image().save(buffer, "PNG")
            self.read_image(bytes(buffer.data()), "the pasted image")
        else:
            self.set_status("The clipboard has no text", "muted")

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls() and any(
            url.isLocalFile() for url in event.mimeData().urls()
        ):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                self.open_path(url.toLocalFile())
                event.acceptProposedAction()
                return

    # ----- Errors -----

    def show_error(
        self, icon: str, title: str, text: str, retry, retry_label="Try again"
    ):
        """Show an error in place of the sentence map"""
        actions = [("Dismiss", self.dismiss_error, False)]
        # Reasons from short_error start in lower case, to follow a colon
        text = text[:1].upper() + text[1:]
        if retry is not None:
            actions.append((retry_label, retry, True))
        self.map_row.hide()
        self.banner.show_message(icon, title, text, actions)

    def show_warning(self, title: str, text: str) -> None:
        """Show a warning by the sentence map; it hides after a few seconds"""
        self.map_row.show()
        self.banner.show_message(
            "warn", title, text, [("Dismiss", self.dismiss_error, False)], "warn"
        )

    def hide_error(self) -> None:
        """Hide an error banner; a warning stays"""
        if self.banner.tone != "warn":
            self.banner.hide()
        self.map_row.show()

    def dismiss_error(self) -> None:
        self.banner.hide()
        self.map_row.show()

    # ----- Settings -----

    def open_settings(self) -> None:
        self.close_sheet()
        self.settings.text_size.select(self.text_size)
        self.settings.text_size_hint.setText(
            f"Reading text only, {TEXT_SIZES[self.text_size]} px"
        )
        self.settings.fade.setChecked(self.fade)
        self.settings.follow.setChecked(self.follow_voice)
        self.settings.map_mode.select(self.map_mode)
        self.update_about()
        self.stack.setCurrentIndex(1)
        # Focus without a ring, so Esc and Tab work at once
        self.settings.setFocus()

    def close_settings(self) -> None:
        self.stack.setCurrentIndex(0)
        self.play_button.setFocus()

    def version_details(self) -> dict[str, str]:
        import PySide6

        running = f"{platform.system()}, Python {platform.python_version()}, "
        running += f"PySide6 {PySide6.__version__}"
        torch = sys.modules.get("torch")
        cuda = getattr(getattr(torch, "version", None), "cuda", None)
        if self.device_label == "GPU" and cuda:
            running += f", CUDA {cuda}"
        engine = "Kokoro 82M"
        if self.device_label:
            engine += f" on {self.device_label}"
        return {
            "version": get_version(),
            "engines": engine,
            "platform": running,
            "license": "GPL-3.0-or-later",
        }

    def update_about(self) -> None:
        for key, value in self.version_details().items():
            self.settings.facts[key].setText(value)
        badge = self.settings.device_badge
        badge.setText(self.device_label or "…")
        badge.setProperty("tone", "ok" if self.device_label == "GPU" else "")
        badge.style().unpolish(badge)
        badge.style().polish(badge)
        torch = sys.modules.get("torch")
        if self.device_label == "GPU" and torch is not None:
            try:
                name = torch.cuda.get_device_name(0)
                self.settings.device_hint.setText(f"GPU found: {name}")
            except Exception:
                pass

    def copy_version_details(self) -> None:
        details = self.version_details()
        QApplication.clipboard().setText(
            f"kokorodoki {details['version']}\n{details['engines']}\n"
            f"{details['platform']}"
        )
        self.set_status("Version details copied", "muted")

    def open_model_folder(self) -> None:
        try:
            from huggingface_hub.constants import HF_HUB_CACHE
        except ImportError:
            HF_HUB_CACHE = os.path.expanduser("~/.cache/huggingface/hub")
        folder = Path(HF_HUB_CACHE) / "models--hexgrad--Kokoro-82M"
        if not folder.is_dir():
            folder = Path(HF_HUB_CACHE)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ----- Keys -----

    def eventFilter(self, watched, event) -> bool:
        if event.type() != event.Type.KeyPress or self.quitting:
            return False
        # Keys for an open menu or a dialog (Open menu, the text's context
        # menu, a file dialog) are theirs
        if (
            QApplication.activePopupWidget() is not None
            or QApplication.activeModalWidget() is not None
        ):
            return False
        focus = QApplication.focusWidget()
        # Only the key's first stop, the focused widget of this window, counts:
        # parents see the same event again when it isn't taken
        if focus is None or watched is not focus or focus.window() is not self:
            return False
        key = event.key()
        if key == Qt.Key.Key_Escape:
            return self.escape(focus)
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and isinstance(
            focus, QAbstractButton
        ):
            focus.click()
            return True
        name = key_name(event)
        if name is None:
            return False
        action = single_key_action(name, focus_kind(focus))
        # In Settings only Space works; the other letters could surprise there
        in_settings = self.stack.currentIndex() != 0
        if action is None or (in_settings and action != "play_pause"):
            return False
        self.run_action(action)
        return True

    def escape(self, focus: QWidget) -> bool:
        if self.sheet.isVisible():
            self.close_sheet()
        elif self.stack.currentIndex() != 0:
            self.close_settings()
        elif focus is self.pane and not self.pane.isReadOnly():
            self.leave_editing()
        else:
            return False
        return True

    def run_action(self, action: str) -> None:
        if action == "play_pause":
            self.play_pause()
        elif action == "back":
            self.back_sentence()
        elif action == "next":
            self.next_sentence()
        elif action == "stop":
            self.stop("Stopped")
        elif action == "slower":
            self.set_speed(step_speed(self.speed, -0.1, MIN_SPEED, MAX_SPEED))
        elif action == "faster":
            self.set_speed(step_speed(self.speed, 0.1, MIN_SPEED, MAX_SPEED))
        elif action == "edit":
            self.edit_text()
        elif action == "voice":
            self.toggle_sheet()
        elif action == "follow":
            self.follow_again()

    # ----- Closing -----

    def stop_export(self, timeout: float | None) -> bool:
        """Stop a running export and wait for it to remove its partial file; True if it ended"""
        if self.export_stop is not None:
            self.export_stop.set()
        thread = self.export_thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def closeEvent(self, event) -> None:
        exporting = self.export_stop is not None
        if (self.session_active or exporting) and not self.quitting:
            message = (
                "Saving the audio, quit anyway?"
                if exporting
                else "Reading stops when the window closes."
            )
            answer = QMessageBox.question(
                self,
                "Quit kokorodoki?",
                message,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self.quitting = True
        if self.export_stop is not None:
            self.export_stop.set()
        if self.session_active:
            # Not waited for here: run_gui finishes the cleanup after the window
            self.end_session()
            self.session_active = False
        QApplication.instance().removeEventFilter(self)
        self.prefs.sync()
        event.accept()


def pick_fonts() -> tuple[str, str]:
    """The UI and reading font families: bundled ones first, else system fonts"""
    load_fonts()
    families = QFontDatabase.families()
    return pick_font(families, UI_FONTS), pick_font(families, READING_FONTS)


def make_app(argv: list[str] | None = None) -> QApplication:
    app = QApplication.instance() or QApplication(argv or [sys.argv[0]])
    app.setApplicationName("kokorodoki")
    app.setOrganizationName("kokorodoki")
    # The Wayland app id, so the desktop can match the window to its launcher
    app.setDesktopFileName("kokorodoki")
    app.setStyle("Fusion")
    if LOGO.is_file():
        # The window and taskbar icon
        app.setWindowIcon(QIcon(str(LOGO)))
    return app


def run_gui(args) -> int:
    """Start gui mode: the window opens at once and Kokoro loads behind it"""
    app = make_app()
    ui_font, reading_font = pick_fonts()
    font = QFont(ui_font)
    font.setPixelSize(14)
    app.setFont(font)
    window = MainWindow(args, QSettings(), (ui_font, reading_font))
    window.show()
    window.load_engine()

    # Ctrl+C in the terminal closes the window. Python handles signals only
    # when it runs, so a slow timer gives it the chance.
    def interrupt(*_) -> None:
        print("\nClosing...")
        window.quitting = True
        window.close()

    signal.signal(signal.SIGINT, interrupt)
    wake = QTimer()
    wake.timeout.connect(lambda: None)
    wake.start(250)

    code = app.exec()
    # Its partial file is removed when it ends
    if not window.stop_export(TIMEOUT):
        print("Audio still saving, exiting anyway.")
    player = window.player
    if player is not None:
        # The window is gone, so a playback that is slow to end delays only exit
        player.stop_playback(False)
        if not player.wait_until_idle(TIMEOUT):
            print("Playback still ending, exiting anyway.")
        if player.audio_player is not None:
            player.audio_player.close()
    return code
