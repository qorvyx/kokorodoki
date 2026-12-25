"""The voice sheet and the settings view, shown over or instead of the reading pane"""

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from kokorodoki.config import DEFAULT_ENGINE
from kokorodoki.engines import ENGINES as ENGINE_TABLE
from kokorodoki.gui.core import (
    ENGINES,
    MAP_MODES,
    SHORTCUTS,
    TEXT_SIZES,
    THEME_CHOICES,
    avatar_colours,
    engine_badges,
    engine_note,
    voice_groups,
    voice_name,
)
from kokorodoki.gui.widgets import (
    Avatar,
    ComboBox,
    Icons,
    RowButton,
    SearchField,
    Segmented,
    Switch,
    ThemeCard,
    label,
    tool_button,
    transparent,
)
from kokorodoki.languages import get_language_map, get_voices

# Shown in About; the cloning terms are Kyutai's, summed up
CREDITS = [
    ("Kokoro", "Kokoro 82M by hexgrad, Apache-2.0."),
    ("Paradee", "Paradee 8M by Sahil Mahendrakar, code and weights Apache-2.0."),
    (
        "Pocket TTS",
        "By Kyutai: code MIT, weights CC-BY-4.0 (arXiv 2509.06926). Its built-in "
        "voices come from CC0 and CC BY 4.0 recordings.",
    ),
    (
        "Copying a voice",
        "Kyutai's terms forbid copying a voice without the speaker's explicit and "
        "lawful consent, and presenting what it makes as real recordings of a "
        "person. Copied voices stay on this computer.",
    ),
]
SOURCE_URL = "https://github.com/qorvyx/kokorodoki"
ISSUES_URL = "https://github.com/qorvyx/kokorodoki/issues"


class VoiceSheet(QFrame):
    """Engine, language and voice, in a sheet over the right of the window"""

    voice_chosen = Signal(str)
    language_chosen = Signal(str)
    engine_chosen = Signal(str)
    add_voice_requested = Signal()
    preview_requested = Signal(str)
    delete_requested = Signal(str)
    close_requested = Signal()
    WIDTH = 392

    def __init__(self, icons: Icons, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("Sheet")
        self.setFixedWidth(self.WIDTH)
        self.icons = icons
        self.language = ""
        self.voice = ""
        self.device = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        head = QHBoxLayout()
        head.setContentsMargins(24, 16, 16, 8)
        head.addWidget(label("Voice", "SheetTitle"))
        head.addStretch()
        close = tool_button("Close (Esc)")
        icons.set(close, "x", "muted")
        close.clicked.connect(self.close_requested)
        head.addWidget(close)
        layout.addLayout(head)

        top = QFrame()
        top.setObjectName("SheetTop")
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(24, 0, 24, 12)
        top_layout.setSpacing(6)
        top_layout.addWidget(label("Engine", role="muted"))
        self.engine_id = "kokoro"
        self.can_clone = False
        # The engine being switched to, None when none is loading
        self.loading_engine: str | None = None
        self.marked_engine: str | None = None
        # The current engine's voices and languages
        self.voices = get_voices()
        self.language_codes = list(get_language_map())
        self.engine_rows: dict[str, RowButton] = {}
        self.engine_badges: dict[str, list[QLabel]] = {}
        self.engine_notes: dict[str, QLabel] = {}
        self.engine_radios: dict[str, QLabel] = {}
        engines = QButtonGroup(self)
        for engine in ENGINES:
            row = RowButton("EngineRow")
            row.setAccessibleName(f"{engine.name} engine")
            radio = QLabel()
            radio.setFixedSize(18, 18)
            icons.set(radio, "radio-off", "muted", 18)
            texts = QVBoxLayout()
            texts.setSpacing(0)
            name = label(engine.name, "RowName")
            detail = label(engine.description, "RowDetail")
            note = label("", "RowNote")
            note.setWordWrap(True)
            note.hide()
            texts.addWidget(name)
            texts.addWidget(detail)
            texts.addWidget(note)
            badges = QVBoxLayout()
            badges.setSpacing(4)
            pair = [label(""), label("")]
            for badge in pair:
                badge.setProperty("kind", "badge")
                badge.hide()
                badges.addWidget(badge, 0, Qt.AlignmentFlag.AlignRight)
            badges.addStretch()
            transparent(radio, name, detail, note, *pair)
            row.row.addWidget(radio, 0, Qt.AlignmentFlag.AlignTop)
            row.row.addLayout(texts, 1)
            row.row.addLayout(badges)
            row.clicked.connect(
                lambda _=False, engine_id=engine.id: self._engine_picked(engine_id)
            )
            engines.addButton(row)
            top_layout.addWidget(row)
            self.engine_rows[engine.id] = row
            self.engine_badges[engine.id] = pair
            self.engine_notes[engine.id] = note
            self.engine_radios[engine.id] = radio

        row2 = QGridLayout()
        row2.setHorizontalSpacing(8)
        row2.setVerticalSpacing(6)
        row2.addWidget(label("Language", role="muted"), 0, 0)
        row2.addWidget(label("Find", role="muted"), 0, 1)
        self.languages = ComboBox()
        self.languages.setAccessibleName("Language")
        for code, name in get_language_map().items():
            self.languages.addItem(name, code)
        self.languages.activated.connect(self._language_picked)
        self.search = SearchField()
        self.search.setPlaceholderText("Voice name")
        self.search.setAccessibleName("Find a voice")
        self.search.setClearButtonEnabled(True)
        icons.set(self.search, "search", "muted", SearchField.ICON)
        self.search.textChanged.connect(self.rebuild)
        row2.addWidget(self.languages, 1, 0)
        row2.addWidget(self.search, 1, 1)
        top_layout.addSpacing(6)
        top_layout.addLayout(row2)
        layout.addWidget(top)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list = QWidget()
        self.list_layout = QVBoxLayout(self.list)
        self.list_layout.setContentsMargins(12, 8, 12, 12)
        self.list_layout.setSpacing(0)
        self.scroll.setWidget(self.list)
        layout.addWidget(self.scroll, 1)
        self.voice_group = QButtonGroup(self)
        self.voice_rows: dict[str, RowButton] = {}
        self.preview_buttons: dict[str, QToolButton] = {}
        self.delete_buttons: dict[str, QToolButton] = {}

        # Engines that copy voices get "Add a voice"; the others say why not
        foot = QFrame()
        foot.setObjectName("SheetFoot")
        foot_layout = QHBoxLayout(foot)
        foot_layout.setContentsMargins(24, 12, 24, 12)
        foot_layout.setSpacing(10)
        self.foot_info = QLabel()
        icons.set(self.foot_info, "info", "muted", 15)
        self.add_button = QPushButton("Add a voice")
        self.add_button.setProperty("kind", "primary")
        icons.set(self.add_button, "plus", "on-accent", 15)
        self.add_button.clicked.connect(self.add_voice_requested)
        self.add_button.hide()
        self.foot_text = label("Kokoro has a fixed set of voices.", role="caption")
        self.foot_text.setWordWrap(True)
        foot_layout.addWidget(self.foot_info, 0, Qt.AlignmentFlag.AlignTop)
        foot_layout.addWidget(self.add_button)
        foot_layout.addWidget(self.foot_text, 1)
        layout.addWidget(foot)

    def _language_picked(self, index: int) -> None:
        code = self.languages.itemData(index)
        if code != self.language:
            self.language_chosen.emit(code)

    def _engine_picked(self, engine_id: str) -> None:
        if engine_id != self.engine_id and self.loading_engine is None:
            self.engine_chosen.emit(engine_id)
        self._mark_rows()

    def set_state(
        self,
        language: str,
        voice: str,
        device: str,
        loading: bool,
        engine_id: str = DEFAULT_ENGINE,
        voices: list[str] | None = None,
        languages: list[str] | None = None,
        installed: dict[str, bool] | None = None,
        downloaded: dict[str, bool] | None = None,
        loading_engine: str | None = None,
        status: str = "",
    ) -> None:
        """Show the current engine, its languages and voices, and the voice"""
        voices = get_voices() if voices is None else list(voices)
        languages = list(get_language_map()) if languages is None else list(languages)
        installed = installed or {}
        downloaded = downloaded or {}
        changed = (
            language != self.language
            or engine_id != self.engine_id
            or voices != self.voices
        )
        self.language, self.voice, self.device = language, voice, device
        self.engine_id, self.voices = engine_id, voices
        self.loading_engine = loading_engine
        current = next((e for e in ENGINES if e.id == engine_id), None)
        name = current.name if current is not None else engine_id
        self.can_clone = bool(current and current.can_clone)
        self.add_button.setVisible(self.can_clone)
        self.add_button.setEnabled(not loading)
        self.foot_info.setVisible(not self.can_clone)
        if self.can_clone:
            self.foot_text.setText("From a short recording of one person speaking")
        else:
            others = [e.name for e in ENGINES if e.can_clone and installed.get(e.id)]
            hint = f" To add your own voice, switch to {others[0]}." if others else ""
            self.foot_text.setText(f"{name} has a fixed set of voices.{hint}")
        for engine in ENGINES:
            row = self.engine_rows[engine.id]
            is_current = engine.id == engine_id
            for badge, text in zip(
                self.engine_badges[engine.id],
                engine_badges(engine, is_current, device) + ["", ""],
                strict=False,
            ):
                badge.setText(text)
                badge.setVisible(bool(text))
                gpu = is_current and text == "GPU"
                badge.setProperty("tone", "ok" if gpu else "")
                badge.style().unpolish(badge)
                badge.style().polish(badge)
            info = ENGINE_TABLE.get(engine.id)
            ok = installed.get(engine.id, True)
            note, tip = engine_note(
                engine.id,
                ok,
                downloaded.get(engine.id, True),
                info.download if info is not None else "",
            )
            note_label = self.engine_notes[engine.id]
            tone = ""
            if engine.id == loading_engine:
                note, tone = status or "Loading…", "busy"
            elif is_current:
                note = ""
            note_label.setText(note)
            note_label.setVisible(bool(note))
            note_label.setProperty("tone", tone)
            note_label.style().unpolish(note_label)
            note_label.style().polish(note_label)
            row.setToolTip(tip)
            row.setEnabled(
                ok and (loading_engine is None or engine.id == loading_engine)
            )
        self._mark_rows()
        if languages != self.language_codes:
            self.language_codes = languages
            names = get_language_map()
            self.languages.clear()
            for code in languages:
                self.languages.addItem(names.get(code, code), code)
        index = self.languages.findData(language)
        if index >= 0:
            self.languages.setCurrentIndex(index)
        self.languages.setEnabled(not loading)
        self.list.setEnabled(not loading)
        if changed or not self.voice_rows:
            self.rebuild()
        elif voice in self.voice_rows:
            self.voice_rows[voice].setChecked(True)

    def _mark_rows(self) -> None:
        """Check the row of the engine in use, or of the one loading"""
        marked = self.loading_engine or self.engine_id
        for row_id, row in self.engine_rows.items():
            row.setChecked(row_id == marked)
        if marked != self.marked_engine:
            # Icons.set keeps a redraw job, so only when the mark moves
            self.marked_engine = marked
            for row_id, radio in self.engine_radios.items():
                on = row_id == marked
                self.icons.set(
                    radio,
                    "radio" if on else "radio-off",
                    "accent" if on else "muted",
                    18,
                )

    def rebuild(self) -> None:
        """List the language's voices that match the search"""
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.voice_rows = {}
        self.preview_buttons = {}
        self.delete_buttons = {}
        query = self.search.text()
        groups = voice_groups(self.voices, self.language, query, self.engine_id)
        if self.can_clone and not query.strip():
            if not any(voices[0].startswith("user:") for _, voices in groups):
                language = get_language_map().get(self.language, self.language)
                self.list_layout.addWidget(label("Your voices", "GroupTitle"))
                empty = label(
                    f"None for {language} yet. Add one from a recording below.",
                    "EmptyGroup",
                )
                empty.setWordWrap(True)
                self.list_layout.addWidget(empty)
        for title, voices in groups:
            self.list_layout.addWidget(label(title, "GroupTitle"))
            for voice in voices:
                self.list_layout.addWidget(self._voice_row(voice))
        if not self.voice_rows:
            self.list_layout.addWidget(label("No voice matches", "GroupTitle"))
        self.list_layout.addStretch()

    def _voice_row(self, voice: str) -> RowButton:
        row = RowButton("VoiceRow")
        name = voice_name(voice)
        row.setAccessibleName(f"{name}, {voice}")
        avatar = Avatar(30)
        avatar.set_voice(name[:1], avatar_colours(voice))
        texts = QVBoxLayout()
        texts.setSpacing(0)
        title = label(name, "RowName")
        detail = label(voice, "RowDetail")
        texts.addWidget(title)
        texts.addWidget(detail)
        transparent(title, detail)
        row.row.addWidget(avatar)
        row.row.addLayout(texts, 1)
        if voice.startswith("user:"):
            play = tool_button(f"Hear {name}", "preview")
            self.icons.set(play, "play", "ink", 13)
            play.clicked.connect(
                lambda _=False, voice=voice: self.preview_requested.emit(voice)
            )
            delete = tool_button(f"Delete {name}", "danger")
            self.icons.set(delete, "trash", "danger", 16)
            delete.clicked.connect(
                lambda _=False, voice=voice: self.delete_requested.emit(voice)
            )
            row.row.addWidget(play)
            row.row.addWidget(delete)
            self.preview_buttons[voice] = play
            self.delete_buttons[voice] = delete
        row.setChecked(voice == self.voice)
        row.clicked.connect(lambda _=False, voice=voice: self.voice_chosen.emit(voice))
        self.voice_group.addButton(row)
        self.voice_rows[voice] = row
        return row


class SettingsView(QWidget):
    """Settings in place of the reading pane and dock: a nav and one pane"""

    back = Signal()

    def __init__(self, window):
        super().__init__()
        self.window_ = window
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        icons = window.icons
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QWidget()
        header.setObjectName("SettingsHeader")
        header.setFixedHeight(56)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 0, 16, 0)
        back = QPushButton("Back to reading")
        back.setProperty("kind", "quiet")
        back.setToolTip("Back to reading (Esc)")
        icons.set(back, "back", "muted", 15)
        back.clicked.connect(self.back)
        self.back_button = back
        header_layout.addWidget(back)
        header_layout.addStretch()
        header_layout.addWidget(label("Settings", "SettingsTitle"))
        header_layout.addStretch()
        spacer = QWidget()
        spacer.setFixedWidth(back.sizeHint().width())
        header_layout.addWidget(spacer)
        layout.addWidget(header)

        body = QWidget()
        body.setObjectName("SettingsBody")
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 1, 0, 0)
        body_layout.setSpacing(0)
        nav = QWidget()
        nav.setObjectName("SettingsNav")
        nav.setFixedWidth(208)
        nav_layout = QVBoxLayout(nav)
        nav_layout.setContentsMargins(12, 16, 12, 16)
        nav_layout.setSpacing(2)
        self.stack = QStackedWidget()
        group = QButtonGroup(self)
        self.nav_buttons: dict[str, QPushButton] = {}
        # "Your voices" joins this list with the first engine that can clone
        sections = [
            ("appearance", "Appearance", "palette", self._appearance()),
            ("playback", "Playback", "chip", self._playback()),
            ("shortcuts", "Shortcuts", "keyboard", self._shortcuts()),
            ("about", "About", "info", self._about()),
        ]
        for key, title, icon, pane in sections:
            button = QPushButton(title)
            button.setProperty("kind", "nav")
            button.setCheckable(True)
            icons.set(button, icon, "muted", 15)
            group.addButton(button)
            nav_layout.addWidget(button)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(pane)
            index = self.stack.addWidget(scroll)
            button.clicked.connect(
                lambda _=False, i=index: self.stack.setCurrentIndex(i)
            )
            self.nav_buttons[key] = button
        nav_layout.addStretch()
        body_layout.addWidget(nav)
        body_layout.addWidget(self.stack, 1)
        layout.addWidget(body, 1)
        self.show_section("appearance")

    def show_section(self, key: str) -> None:
        button = self.nav_buttons[key]
        button.setChecked(True)
        button.click()

    def _pane(self, title: str) -> tuple[QWidget, QVBoxLayout]:
        pane = QWidget()
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(32, 24, 32, 24)
        layout.setSpacing(0)
        layout.addWidget(label(title, "PaneTitle"))
        layout.addSpacing(12)
        return pane, layout

    def _row(self, layout: QVBoxLayout, title: str, hint: str, control=None) -> QLabel:
        """A setting: name and hint on the left, its control on the right"""
        row = QFrame()
        row.setObjectName("SettingRow")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 14, 0, 14)
        row_layout.setSpacing(16)
        texts = QVBoxLayout()
        texts.setSpacing(2)
        texts.addWidget(label(title, "SettingName"))
        hint_label = label(hint, role="muted")
        hint_label.setWordWrap(True)
        texts.addWidget(hint_label)
        row_layout.addLayout(texts, 1)
        if control is not None:
            row_layout.addWidget(control, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(row)
        return hint_label

    def _appearance(self) -> QWidget:
        window = self.window_
        pane, layout = self._pane("Appearance")
        self._row(layout, "Theme", "Evening is the default")
        cards = QHBoxLayout()
        cards.setContentsMargins(0, 8, 0, 12)
        cards.setSpacing(12)
        group = QButtonGroup(pane)
        self.theme_cards: dict[str, ThemeCard] = {}
        for key, title in THEME_CHOICES.items():
            card = ThemeCard(key, title)
            card.clicked.connect(lambda _=False, key=key: window.set_theme_choice(key))
            group.addButton(card)
            cards.addWidget(card)
            self.theme_cards[key] = card
        cards.addStretch()
        layout.addLayout(cards)
        self.text_size = Segmented({key: key.title() for key in TEXT_SIZES})
        self.text_size.changed.connect(window.set_text_size)
        self.text_size_hint = self._row(
            layout, "Text size", "Reading text only", self.text_size
        )
        self.fade = Switch()
        self.fade.setAccessibleName("Fade text already read")
        self.fade.toggled.connect(window.set_fade)
        self._row(
            layout,
            "Fade text already read",
            "Keeps your eyes on what comes next",
            self.fade,
        )
        self.follow = Switch()
        self.follow.setAccessibleName("Follow the voice")
        self.follow.toggled.connect(window.set_follow)
        self._row(
            layout,
            "Follow the voice",
            "Scroll so the current sentence stays in view",
            self.follow,
        )
        layout.addStretch()
        return pane

    def _playback(self) -> QWidget:
        pane, layout = self._pane("Playback")
        self.device_badge = label("…")
        self.device_badge.setProperty("kind", "badge")
        self.device_hint = self._row(
            layout,
            "Speech runs on",
            "Start with --device cpu or --device cuda to change it",
            self.device_badge,
        )
        self.map_mode = Segmented(MAP_MODES)
        self.map_mode.changed.connect(self.window_.set_map_mode)
        self._row(
            layout,
            "Progress bar",
            "A time bar like a media player's, or one segment per sentence",
            self.map_mode,
        )
        self._row(
            layout,
            "Sound output",
            "The system's default output. Change it in your system's sound settings.",
        )
        self._row(
            layout,
            "Speed when the app opens",
            "Start with --speed, for example kokorodoki --gui --speed 1.5",
        )
        folder = QPushButton("Open model folder")
        folder.clicked.connect(self.window_.open_model_folder)
        self._row(
            layout,
            "Engines",
            "Each engine downloads its model the first time it is picked, into "
            "the Hugging Face cache",
            folder,
        )
        layout.addStretch()
        return pane

    def _shortcuts(self) -> QWidget:
        pane, layout = self._pane("Shortcuts")
        for _, title, keys in SHORTCUTS:
            row = QFrame()
            row.setObjectName("SettingRow")
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 8, 0, 8)
            row_layout.addWidget(QLabel(title), 1)
            for key in keys:
                if key == "/":
                    row_layout.addWidget(label("/", role="muted"))
                    continue
                kbd = QLabel(key)
                kbd.setProperty("kind", "kbd")
                row_layout.addWidget(kbd)
            layout.addWidget(row)
        layout.addSpacing(12)
        note = label(
            "Single keys work while the text is not being edited. Esc stops editing.",
            role="muted",
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch()
        return pane

    def _about(self) -> QWidget:
        pane = QWidget()
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(32, 24, 32, 24)
        layout.setSpacing(0)
        top = QHBoxLayout()
        top.setSpacing(18)
        self.about_mark = QLabel()
        self.about_mark.setFixedSize(56, 56)
        top.addWidget(self.about_mark)
        names = QVBoxLayout()
        names.setSpacing(2)
        names.addWidget(label("kokorodoki", "PaneTitle"))
        names.addWidget(
            label("Text to speech that runs on your own computer.", role="muted")
        )
        top.addLayout(names, 1)
        layout.addLayout(top)
        layout.addSpacing(24)
        facts = QGridLayout()
        facts.setHorizontalSpacing(16)
        facts.setVerticalSpacing(10)
        self.facts: dict[str, QLabel] = {}
        rows = [
            ("Version", "version"),
            ("Engines", "engines"),
            ("Running on", "platform"),
        ]
        rows.append(("License", "license"))
        for i, (title, key) in enumerate(rows):
            name = label(title, role="muted")
            name.setFixedWidth(150)
            value = label("", "Version" if key == "version" else "")
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            facts.addWidget(name, i, 0, Qt.AlignmentFlag.AlignTop)
            facts.addWidget(value, i, 1)
            self.facts[key] = value
        layout.addLayout(facts)
        layout.addSpacing(28)
        layout.addWidget(label("Engines and their licences", "SettingName"))
        layout.addSpacing(8)
        for name, text in CREDITS:
            row = QHBoxLayout()
            row.setSpacing(16)
            title = label(name, role="muted")
            title.setFixedWidth(150)
            body = label(text)
            body.setWordWrap(True)
            body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            row.addWidget(title, 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(body, 1)
            layout.addLayout(row)
            layout.addSpacing(10)
        layout.addSpacing(14)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        source = QPushButton("Source code")
        source.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(SOURCE_URL)))
        report = QPushButton("Report a problem")
        report.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(ISSUES_URL)))
        copy = QPushButton("Copy version details")
        copy.setProperty("kind", "quiet")
        copy.clicked.connect(self.window_.copy_version_details)
        for button in (source, report, copy):
            buttons.addWidget(button)
        buttons.addStretch()
        layout.addLayout(buttons)
        layout.addStretch()
        return pane
