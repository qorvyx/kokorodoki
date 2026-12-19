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
    QVBoxLayout,
    QWidget,
)

from kokorodoki.gui.core import (
    ENGINES,
    MAP_MODES,
    SHORTCUTS,
    TEXT_SIZES,
    THEME_CHOICES,
    avatar_colours,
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

SOURCE_URL = "https://github.com/qorvyx/kokorodoki"
ISSUES_URL = "https://github.com/qorvyx/kokorodoki/issues"


class VoiceSheet(QFrame):
    """Engine, language and voice, in a sheet over the right of the window"""

    voice_chosen = Signal(str)
    language_chosen = Signal(str)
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
        self.engine_rows: dict[str, RowButton] = {}
        self.engine_badges: dict[str, QLabel] = {}
        engines = QButtonGroup(self)
        for engine in ENGINES:
            row = RowButton("EngineRow")
            row.setAccessibleName(f"{engine.name} engine")
            radio = QLabel()
            radio.setFixedSize(18, 18)
            # Only Kokoro exists yet, so it is always the chosen one
            icons.set(radio, "radio", "accent", 18)
            texts = QVBoxLayout()
            texts.setSpacing(0)
            name = label(engine.name, "RowName")
            detail = label(engine.description, "RowDetail")
            texts.addWidget(name)
            texts.addWidget(detail)
            badge = label("")
            badge.setProperty("kind", "badge")
            transparent(radio, name, detail, badge)
            row.row.addWidget(radio, 0, Qt.AlignmentFlag.AlignTop)
            row.row.addLayout(texts, 1)
            row.row.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
            engines.addButton(row)
            top_layout.addWidget(row)
            self.engine_rows[engine.id] = row
            self.engine_badges[engine.id] = badge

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

        # "Your voices" and "Add a voice" go here for engines that can clone
        # (next phase); Kokoro can't, so the footer explains instead
        foot = QFrame()
        foot.setObjectName("SheetFoot")
        foot_layout = QHBoxLayout(foot)
        foot_layout.setContentsMargins(24, 12, 24, 12)
        foot_layout.setSpacing(10)
        info = QLabel()
        icons.set(info, "info", "muted", 15)
        self.foot_text = label("Kokoro has a fixed set of voices.", role="caption")
        self.foot_text.setWordWrap(True)
        foot_layout.addWidget(info, 0, Qt.AlignmentFlag.AlignTop)
        foot_layout.addWidget(self.foot_text, 1)
        layout.addWidget(foot)

    def _language_picked(self, index: int) -> None:
        code = self.languages.itemData(index)
        if code != self.language:
            self.language_chosen.emit(code)

    def set_state(self, language: str, voice: str, device: str, loading: bool) -> None:
        """Show the current engine, language and voice"""
        changed = language != self.language
        self.language, self.voice, self.device = language, voice, device
        for engine_id, badge in self.engine_badges.items():
            badge.setText(device or "…")
            badge.setProperty("tone", "ok" if device == "GPU" else "")
            badge.style().unpolish(badge)
            badge.style().polish(badge)
            self.engine_rows[engine_id].setChecked(engine_id == "kokoro")
        index = self.languages.findData(language)
        if index >= 0:
            self.languages.setCurrentIndex(index)
        self.languages.setEnabled(not loading)
        self.list.setEnabled(not loading)
        if changed or not self.voice_rows:
            self.rebuild()
        elif voice in self.voice_rows:
            self.voice_rows[voice].setChecked(True)

    def rebuild(self) -> None:
        """List the language's voices that match the search"""
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.voice_rows = {}
        for title, voices in voice_groups(
            get_voices(), self.language, self.search.text()
        ):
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
            "Kokoro runs on",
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
            "Kokoro 82M, downloaded on first use into the Hugging Face cache",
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
        layout.addSpacing(24)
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
