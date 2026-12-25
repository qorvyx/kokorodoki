"""Qt widgets the GUI paints itself: the reading pane, sentence map, avatar, switch"""

from PySide6.QtCore import (
    QByteArray,
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPalette,
    QPen,
    QPixmap,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QButtonGroup,
    QComboBox,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionFrame,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from kokorodoki.gui.core import (
    THEMES,
    format_clock,
    map_segments,
    mix,
    reading_padding,
    segment_at,
)
from kokorodoki.gui.icons import icon_svg, mark_svg

# Tokens of the theme being drawn; the window updates it, painted widgets read it
TOKENS: dict[str, str] = dict(THEMES["evening"])


def colour(name: str) -> QColor:
    """The current theme's colour for a token, or a literal hex colour"""
    return QColor(TOKENS.get(name, name))


def svg_pixmap(svg: str, size: int, ratio: float = 2.0) -> QPixmap:
    """Render SVG text to a pixmap, drawn at ratio for sharp high-DPI screens"""
    pixmap = QPixmap(round(size * ratio), round(size * ratio))
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


def svg_icon(name: str, token: str, size: int = 18) -> QIcon:
    """A line icon in a theme colour, drawn in the line colour when disabled"""
    icon = QIcon(svg_pixmap(icon_svg(name, colour(token).name()), size))
    disabled = svg_pixmap(icon_svg(name, colour("line").name()), size)
    icon.addPixmap(disabled, QIcon.Mode.Disabled)
    return icon


def mark_pixmap(size: int) -> QPixmap:
    """The app mark in the current theme"""
    return svg_pixmap(mark_svg(TOKENS["accent"], TOKENS["on-accent"]), size)


class ReadingPane(QTextEdit):
    """The read-along text: faded read text, a rounded band and a margin marker

    The highlight is drawn over the document (extra selections and painting),
    so the text, its undo history and copy are never touched.
    """

    clicked_at = Signal(int)
    user_scrolled = Signal()
    resized = Signal()

    # Widest text column in px, document margin included
    COLUMN = 640
    # Document margin; the marker sits in it, 12 px left of the text
    MARGIN = 32
    # Current sentence's top lands this far down the view when following
    FOLLOW_AT = 0.34

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Reading")
        self.setAcceptRichText(False)
        self.setTabChangesFocus(True)
        # The window takes dropped files
        self.setAcceptDrops(False)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(self.MARGIN)
        # Line height as a multiple of the font size, as CSS line-height
        self.line_height = 1.7
        self.current: tuple[int, int] | None = None
        # The word being spoken, inside the current sentence
        self.word: tuple[int, int] | None = None
        self.read_end = 0
        self.fade = True
        # Set while formats change, so the window can ignore those textChanged
        self.formatting = False
        self.animate = True
        self._press: QPointF | None = None
        self._scroll = QPropertyAnimation(self.verticalScrollBar(), b"value", self)
        self._scroll.setDuration(220)
        self._scroll.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.verticalScrollBar().actionTriggered.connect(self._scrolled_by_user)

    def _scrolled_by_user(self, action: int) -> None:
        """Wheel, scrollbar or page keys; programmatic scrolling doesn't come here"""
        self._scroll.stop()
        self.user_scrolled.emit()

    def set_reading_font(self, family: str, pixel_size: int) -> None:
        """Set the reading font and size"""
        font = QFont(family)
        font.setPixelSize(pixel_size)
        self.setFont(font)
        self.document().setDefaultFont(font)
        self.apply_line_height()

    def apply_line_height(self) -> None:
        """Give every paragraph the reading line height (1.7)"""
        document = self.document()
        undo = document.isUndoRedoEnabled()
        self.formatting = True
        try:
            # Not an edit the user can undo; new paragraphs inherit the format
            document.setUndoRedoEnabled(False)
            cursor = QTextCursor(document)
            cursor.select(QTextCursor.SelectionType.Document)
            block = QTextBlockFormat()
            # Fixed px: Qt's proportional height scales the font's line
            # spacing, which is already about 1.35 times its size
            block.setLineHeight(
                round(self.font().pixelSize() * self.line_height),
                QTextBlockFormat.LineHeightTypes.FixedHeight.value,
            )
            cursor.mergeBlockFormat(block)
        finally:
            document.setUndoRedoEnabled(undo)
            self.formatting = False

    def set_plain_text(self, text: str) -> None:
        """Replace the text, keeping the reading format"""
        self.formatting = True
        try:
            self.setPlainText(text)
        finally:
            self.formatting = False
        self.apply_line_height()
        # setPlainText was skipped by the window's handler; signal it once
        self.textChanged.emit()

    def set_highlight(self, span: tuple[int, int] | None, read_end: int) -> None:
        """Show span as the current sentence and fade the text before read_end"""
        self.current = span
        self.read_end = read_end
        self.refresh_highlight()

    def set_word(self, span: tuple[int, int] | None) -> None:
        """Show span as the word being spoken"""
        if span != self.word:
            self.word = span
            self.viewport().update()

    def refresh_highlight(self) -> None:
        """Rebuild the extra selections, e.g. after a theme or setting change"""
        selections = []
        if self.current is not None and self.fade and self.read_end > 0:
            read = QTextEdit.ExtraSelection()
            read.cursor = QTextCursor(self.document())
            read.cursor.setPosition(self.read_end, QTextCursor.MoveMode.KeepAnchor)
            fmt = QTextCharFormat()
            fmt.setForeground(colour("read"))
            read.format = fmt
            selections.append(read)
        if self.current is not None:
            now = QTextEdit.ExtraSelection()
            now.cursor = QTextCursor(self.document())
            now.cursor.setPosition(self.current[0])
            now.cursor.setPosition(self.current[1], QTextCursor.MoveMode.KeepAnchor)
            fmt = QTextCharFormat()
            fmt.setForeground(colour("ink"))
            now.format = fmt
            selections.append(now)
        self.setExtraSelections(selections)
        self.viewport().update()

    def range_rects(self, start: int, end: int) -> list[QRectF]:
        """Viewport rects of each line of text between two positions"""
        document = self.document()
        layout = document.documentLayout()
        end = min(end, document.characterCount() - 1)
        block = document.findBlock(start)
        dx = -self.horizontalScrollBar().value()
        dy = -self.verticalScrollBar().value()
        rects = []
        while block.isValid() and block.position() < end:
            text_layout = block.layout()
            origin = layout.blockBoundingRect(block).topLeft()
            base = block.position()
            for i in range(text_layout.lineCount()):
                line = text_layout.lineAt(i)
                line_start = base + line.textStart()
                line_end = line_start + line.textLength()
                left, right = max(start, line_start), min(end, line_end)
                if left >= right:
                    continue
                x1 = line.cursorToX(left - base)[0]
                x2 = line.cursorToX(right - base)[0]
                rects.append(
                    QRectF(
                        origin.x() + x1 + dx,
                        origin.y() + line.y() + dy,
                        x2 - x1,
                        line.height(),
                    )
                )
            block = block.next()
        return rects

    def sentence_top(self) -> float | None:
        """Viewport y of the current sentence's first line"""
        if self.current is None:
            return None
        rects = self.range_rects(*self.current)
        return rects[0].top() if rects else None

    def follow(self, animate: bool = True) -> None:
        """Scroll so the current sentence sits about a third down the view"""
        top = self.sentence_top()
        if top is None:
            return
        bar = self.verticalScrollBar()
        target = round(bar.value() + top - self.viewport().height() * self.FOLLOW_AT)
        target = max(bar.minimum(), min(bar.maximum(), target))
        self._scroll.stop()
        if animate and self.animate and abs(target - bar.value()) > 2:
            self._scroll.setStartValue(bar.value())
            self._scroll.setEndValue(target)
            self._scroll.start()
        else:
            bar.setValue(target)

    def paintEvent(self, event) -> None:
        rects = self.range_rects(*self.current) if self.current else []
        if rects:
            # Under the text: the band, with rounded ends
            painter = QPainter(self.viewport())
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(colour("band"))
            for rect in rects:
                painter.drawRoundedRect(rect.adjusted(-3, -1, 3, 1), 4, 4)
            if self.word is not None:
                painter.setBrush(QColor(mix(TOKENS["accent"], TOKENS["band"], 0.38)))
                for rect in self.range_rects(*self.word):
                    painter.drawRoundedRect(rect.adjusted(-2, 1, 2, -1), 4, 4)
            painter.end()
        super().paintEvent(event)
        if rects:
            # In the margin: the accent marker level with the first line
            painter = QPainter(self.viewport())
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(colour("accent"))
            height = self.font().pixelSize() * 1.15
            middle = rects[0].center().y()
            painter.drawRoundedRect(QRectF(12, middle - height / 2, 4, height), 2, 2)
            painter.end()

    def resizeEvent(self, event) -> None:
        # Centre a column of at most COLUMN px; the scrollbar stays at the edge
        side = reading_padding(self.width(), self.COLUMN, 0)
        self.setViewportMargins(side, 0, side, 0)
        super().resizeEvent(event)
        self.resized.emit()

    def mousePressEvent(self, event) -> None:
        self._press = event.position()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        press, self._press = self._press, None
        if (
            self.isReadOnly()
            and press is not None
            and event.button() == Qt.MouseButton.LeftButton
            and (event.position() - press).manhattanLength()
            < QApplication.startDragDistance()
            and not self.textCursor().hasSelection()
        ):
            point = event.position().toPoint()
            self.clicked_at.emit(self.cursorForPosition(point).position())


class SentenceMap(QWidget):
    """One segment per sentence, as wide as its weight (time to read); click to jump"""

    jump = Signal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedHeight(16)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.lengths: list[int] = []
        self.current: int | None = None
        self._segments = []
        self._width = -1

    def set_lengths(self, lengths: list[int]) -> None:
        self.lengths = lengths
        self._width = -1
        self.setCursor(
            Qt.CursorShape.PointingHandCursor if lengths else Qt.CursorShape.ArrowCursor
        )
        self.update()

    def set_current(self, index: int | None) -> None:
        if index != self.current:
            self.current = index
            self.update()

    def segments(self):
        if self._width != self.width():
            self._segments = map_segments(self.lengths, self.width())
            self._width = self.width()
        return self._segments

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        middle = self.height() / 2
        if not self.lengths:
            empty = colour("line")
            empty.setAlphaF(0.6)
            painter.setBrush(empty)
            painter.drawRoundedRect(QRectF(0, middle - 2, self.width(), 4), 2, 2)
            return
        read = QColor(mix(TOKENS["accent"], TOKENS["line"], 0.45))
        current = self.current if self.current is not None else -1
        for segment in self.segments():
            height = 8.0
            if segment.first <= current <= segment.last:
                painter.setBrush(colour("accent"))
                height = 12.0
            elif segment.last < current:
                painter.setBrush(read)
            else:
                painter.setBrush(colour("line"))
            painter.drawRoundedRect(
                QRectF(segment.x, middle - height / 2, segment.width, height), 2, 2
            )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            index = segment_at(self.segments(), event.position().x())
            if index is not None:
                self.jump.emit(index)

    def mouseMoveEvent(self, event) -> None:
        index = segment_at(self.segments(), event.position().x())
        self.setToolTip(f"Sentence {index + 1}" if index is not None else "")


# Room at each end of the time bar for the handle
TIME_BAR_INSET = 8.0


class TimeBar(QWidget):
    """A media player's time bar: a track filled up to the handle; click or drag to seek"""

    seek = Signal(float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedHeight(20)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.fraction = 0.0
        self.total = 0.0
        self.dragging = False
        self.hover = False

    def set_progress(self, fraction: float, total: float) -> None:
        """Where playback is (0 to 1) and the total seconds; kept while dragging"""
        self.total = total
        self.setCursor(
            Qt.CursorShape.PointingHandCursor
            if total > 0
            else Qt.CursorShape.ArrowCursor
        )
        fraction = max(0.0, min(1.0, fraction))
        if not self.dragging and fraction != self.fraction:
            self.fraction = fraction
            self.update()

    def _fraction_at(self, x: float) -> float:
        inset = TIME_BAR_INSET
        span = max(1.0, self.width() - 2 * inset)
        return max(0.0, min(1.0, (x - inset) / span))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        middle = self.height() / 2
        inset = TIME_BAR_INSET
        span = self.width() - 2 * inset
        painter.setBrush(colour("line"))
        painter.drawRoundedRect(QRectF(inset, middle - 2, span, 4), 2, 2)
        if self.total <= 0:
            return
        x = inset + span * self.fraction
        painter.setBrush(colour("accent"))
        painter.drawRoundedRect(QRectF(inset, middle - 2, x - inset, 4), 2, 2)
        radius = 7.0 if self.hover or self.dragging else 6.0
        # A ring of the background keeps the handle clear of the track
        painter.setBrush(colour("ground"))
        painter.drawEllipse(QPointF(x, middle), radius + 1.5, radius + 1.5)
        painter.setBrush(colour("accent"))
        painter.drawEllipse(QPointF(x, middle), radius, radius)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.total > 0:
            self.dragging = True
            self.fraction = self._fraction_at(event.position().x())
            self.update()

    def mouseMoveEvent(self, event) -> None:
        fraction = self._fraction_at(event.position().x())
        if self.dragging:
            self.fraction = fraction
            self.update()
        if self.total > 0:
            self.setToolTip(format_clock(fraction * self.total))

    def mouseReleaseEvent(self, event) -> None:
        if self.dragging and event.button() == Qt.MouseButton.LeftButton:
            self.dragging = False
            self.fraction = self._fraction_at(event.position().x())
            self.update()
            self.seek.emit(self.fraction)

    def enterEvent(self, event) -> None:
        self.hover = True
        self.update()

    def leaveEvent(self, event) -> None:
        self.hover = False
        self.update()


class ComboBox(QComboBox):
    """A combo box whose arrow is painted in the theme (the style sheet hides Qt's)"""

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        size = 16
        x = self.width() - size - 10
        y = (self.height() - size) // 2
        token = "ink" if self.isEnabled() else "line"
        painter.drawPixmap(
            x, y, svg_pixmap(icon_svg("down", colour(token).name()), size)
        )
        painter.end()


class Avatar(QWidget):
    """A letter in a circle, or a spinner while the voice loads"""

    def __init__(self, size: int = 30, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.letter = ""
        self.colours = ("accent", "on-accent")
        self.loading = False
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._spin)

    def set_voice(self, letter: str, colours: tuple[str, str]) -> None:
        self.letter = letter
        self.colours = colours
        self.update()

    def set_loading(self, loading: bool) -> None:
        self.loading = loading
        # The timer only runs while something loads
        self._timer.start() if loading else self._timer.stop()
        self.update()

    def _spin(self) -> None:
        self._angle = (self._angle + 12) % 360
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if self.loading:
            pen = QPen(colour("line"), 3)
            painter.setPen(pen)
            painter.drawEllipse(rect.adjusted(3, 3, -3, -3))
            pen.setColor(colour("accent"))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawArc(rect.adjusted(3, 3, -3, -3), -self._angle * 16, 100 * 16)
            return
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colour(self.colours[0]))
        painter.drawEllipse(rect)
        font = QFont(self.font())
        font.setPixelSize(13)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(colour(self.colours[1]))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.letter)


class LayoutButton(QPushButton):
    """A button whose content is a layout of labels; it sizes to that layout"""

    def sizeHint(self) -> QSize:
        layout = self.layout()
        return layout.sizeHint() if layout is not None else super().sizeHint()

    def minimumSizeHint(self) -> QSize:
        layout = self.layout()
        if layout is None:
            return super().minimumSizeHint()
        return layout.minimumSize()


class Scrim(QWidget):
    """Dims what is under a sheet; a click on it closes the sheet"""

    clicked = Signal()

    def paintEvent(self, event) -> None:
        QPainter(self).fillRect(self.rect(), colour("scrim"))

    def mousePressEvent(self, event) -> None:
        self.clicked.emit()


class Spinner(QWidget):
    """A turning arc and a label over the text during long waits; lets clicks through"""

    DELAY = 300
    TICK = 16
    TURN = 900

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAccessibleName("Loading")
        self.text = ""
        self.angle = 0.0
        self.animate = True
        self.delay = QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.setInterval(self.DELAY)
        self.delay.timeout.connect(self.appear)
        self.timer = QTimer(self)
        self.timer.setInterval(self.TICK)
        self.timer.timeout.connect(self.turn)
        self.hide()

    @property
    def active(self) -> bool:
        return self.isVisible() or self.delay.isActive()

    def start(self, text: str) -> None:
        """Show text now if shown, else after a short delay"""
        self.text = text
        self.setAccessibleDescription(text)
        if self.isVisible():
            self.update()
        elif not self.delay.isActive():
            self.delay.start()

    def appear(self) -> None:
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.show()
        if self.animate:
            self.timer.start()

    def stop(self) -> None:
        self.delay.stop()
        self.timer.stop()
        self.hide()

    def turn(self) -> None:
        self.angle = (self.angle + 360 * self.TICK / self.TURN) % 360
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        veil = colour("surface")
        veil.setAlpha(150)
        painter.fillRect(self.rect(), veil)
        font = QFont(self.font())
        font.setPixelSize(15)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        width = max(painter.fontMetrics().horizontalAdvance(self.text) + 56, 180)
        card = QRectF((self.width() - width) / 2, self.height() / 2 - 60, width, 120)
        painter.setPen(QPen(colour("line"), 1))
        painter.setBrush(colour("raised"))
        painter.drawRoundedRect(card, 14, 14)
        radius = 20
        centre = QPointF(card.center().x(), card.top() + 44)
        ring = QRectF(centre.x() - radius, centre.y() - radius, 2 * radius, 2 * radius)
        pen = QPen(colour("line"), 4)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(ring)
        pen.setColor(colour("accent"))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        # Qt angles count in 1/16 degree, counter-clockwise from 3 o'clock
        painter.drawArc(ring, round(-self.angle * 16), 100 * 16)
        painter.setPen(colour("ink"))
        painter.drawText(
            QRectF(card.left(), centre.y() + radius + 12, card.width(), 24),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            self.text,
        )


class ClickArea(QWidget):
    """A plain container that reports clicks on its empty parts"""

    clicked = Signal()

    def mousePressEvent(self, event) -> None:
        self.clicked.emit()


class Dot(QWidget):
    """The status line's dot: ok while reading, muted when idle, danger on errors"""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(8, 8)
        self.tone = "muted"

    def set_tone(self, tone: str) -> None:
        self.tone = tone
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colour(self.tone))
        painter.drawEllipse(QRectF(0.5, 0.5, 7, 7))


class Switch(QAbstractButton):
    """An on/off switch"""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setFixedSize(38, 22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def sizeHint(self) -> QSize:
        return QSize(38, 22)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        track = QRectF(1, 1, 36, 20)
        if self.hasFocus():
            painter.setPen(QPen(colour("ink"), 2))
        else:
            painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colour("accent" if self.isChecked() else "line"))
        painter.drawRoundedRect(track, 10, 10)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colour("surface"))
        x = 19 if self.isChecked() else 4
        painter.drawEllipse(QRectF(x, 4, 14, 14))


class CheckBox(QAbstractButton):
    """A tick box drawn in the theme's colours"""

    SIZE = 20

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def sizeHint(self) -> QSize:
        return QSize(self.SIZE, self.SIZE)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(1.5, 1.5, self.SIZE - 3, self.SIZE - 3)
        checked = self.isChecked()
        edge = "accent" if checked or self.hasFocus() else "muted"
        painter.setPen(QPen(colour(edge), 2 if self.hasFocus() else 1.5))
        painter.setBrush(colour("accent" if checked else "surface"))
        painter.drawRoundedRect(box, 5, 5)
        if checked:
            pen = QPen(colour("on-accent"), 2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.drawPolyline(
                [QPointF(5.5, 10.5), QPointF(8.5, 13.5), QPointF(14.5, 6.5)]
            )
        painter.end()


class Segmented(QFrame):
    """A row of choices, one selected"""

    changed = Signal(str)

    def __init__(self, choices: dict[str, str], parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Segmented")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        self.group = QButtonGroup(self)
        self.buttons: dict[str, QPushButton] = {}
        for key, label in choices.items():
            button = QPushButton(label)
            button.setProperty("kind", "seg")
            button.setCheckable(True)
            button.clicked.connect(lambda _=False, key=key: self.changed.emit(key))
            self.group.addButton(button)
            layout.addWidget(button)
            self.buttons[key] = button

    def select(self, key: str) -> None:
        if key in self.buttons:
            self.buttons[key].setChecked(True)


class ThemeCard(QAbstractButton):
    """A small preview of a theme to pick it"""

    def __init__(self, theme: str, label: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.theme = theme
        self.setText(label)
        self.setCheckable(True)
        self.setFixedSize(136, 100)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(f"{label} theme")

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        swatch = QRectF(3, 3, 130, 70)
        evening, morning = THEMES["evening"], THEMES["morning"]
        painter.setPen(QPen(colour("line"), 1))
        if self.theme == "system":
            painter.setBrush(QColor(evening["surface"]))
            painter.drawRoundedRect(swatch, 10, 10)
            painter.save()
            painter.setClipRect(QRectF(swatch.center().x(), 0, 80, 80))
            painter.setBrush(QColor(morning["surface"]))
            painter.drawRoundedRect(swatch, 10, 10)
            painter.restore()
            bars = [(evening["muted"], 0.8), (evening["accent"], 0.6)]
        else:
            tokens = THEMES[self.theme]
            painter.setBrush(QColor(tokens["surface"]))
            painter.drawRoundedRect(swatch, 10, 10)
            bars = [(tokens["read"], 0.8), (tokens["band"], 0.6), (tokens["ink"], 0.7)]
        painter.setPen(Qt.PenStyle.NoPen)
        for i, (bar, width) in enumerate(bars):
            painter.setBrush(QColor(bar))
            painter.drawRoundedRect(
                QRectF(13, 13 + i * 11, (swatch.width() - 20) * width, 5), 2.5, 2.5
            )
        if self.isChecked() or self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(colour("accent"), 2))
            painter.drawRoundedRect(swatch.adjusted(-2, -2, 2, 2), 12, 12)
        font = QFont(self.font())
        font.setPixelSize(13)
        font.setWeight(
            QFont.Weight.DemiBold if self.isChecked() else QFont.Weight.Normal
        )
        painter.setFont(font)
        painter.setPen(colour("ink" if self.isChecked() else "muted"))
        painter.drawText(
            QRectF(3, 78, 130, 20),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self.text(),
        )


class Banner(QFrame):
    """An error or warning by the sentence map: icon, what happened, what to do"""

    WARNING_TIME = 6000

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Banner")
        self.setAccessibleName("Error")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 8, 12, 8)
        layout.setSpacing(12)
        self.icon = QLabel()
        self.icon.setFixedSize(20, 20)
        layout.addWidget(self.icon)
        texts = QVBoxLayout()
        texts.setSpacing(0)
        self.title = QLabel()
        self.title.setObjectName("BannerTitle")
        self.text = QLabel()
        self.text.setObjectName("BannerText")
        self.text.setWordWrap(True)
        texts.addWidget(self.title)
        texts.addWidget(self.text)
        layout.addLayout(texts, 1)
        self.actions_box = QHBoxLayout()
        self.actions_box.setSpacing(8)
        layout.addLayout(self.actions_box)
        self.icon_name = "warn"
        self.tone = "danger"
        # Warnings hide by themselves; the pointer over the banner holds them
        self.hide_timer = QTimer(self)
        self.hide_timer.setSingleShot(True)
        self.hide_timer.setInterval(self.WARNING_TIME)
        self.hide_timer.timeout.connect(self.hide)

    def show_message(
        self,
        icon: str,
        title: str,
        text: str,
        actions: list[tuple[str, object, bool]],
        tone: str = "danger",
    ) -> None:
        """Show a message with up to two (label, callback, primary) actions"""
        self.icon_name = icon
        self.tone = tone
        self.setProperty("tone", tone)
        self.setAccessibleName("Warning" if tone == "warn" else "Error")
        self.style().unpolish(self)
        self.style().polish(self)
        self.title.setText(title)
        self.text.setText(text)
        self.text.setVisible(bool(text))
        while self.actions_box.count():
            item = self.actions_box.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        for label, callback, primary in actions[:2]:
            button = QPushButton(label)
            if primary:
                button.setProperty("kind", "primary")
            button.clicked.connect(callback)
            self.actions_box.addWidget(button)
        self.refresh_icon()
        self.show()
        self.hide_timer.stop()
        if tone == "warn" and not self.underMouse():
            self.hide_timer.start()

    def enterEvent(self, event) -> None:
        self.hide_timer.stop()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if self.tone == "warn" and self.isVisible():
            self.hide_timer.start()
        super().leaveEvent(event)

    def refresh_icon(self) -> None:
        self.icon.setPixmap(svg_icon(self.icon_name, self.tone, 20).pixmap(20, 20))


def set_palette(app: QApplication) -> None:
    """Match native parts (file dialogs, menus, tooltips) to the theme"""
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: "ground",
        QPalette.ColorRole.WindowText: "ink",
        QPalette.ColorRole.Base: "surface",
        QPalette.ColorRole.AlternateBase: "raised",
        QPalette.ColorRole.Text: "ink",
        QPalette.ColorRole.Button: "raised",
        QPalette.ColorRole.ButtonText: "ink",
        QPalette.ColorRole.ToolTipBase: "ink",
        QPalette.ColorRole.ToolTipText: "surface",
        QPalette.ColorRole.Highlight: "band",
        QPalette.ColorRole.HighlightedText: "ink",
        QPalette.ColorRole.PlaceholderText: "muted",
        QPalette.ColorRole.Link: "accent",
        QPalette.ColorRole.Mid: "line",
    }
    for role, token in roles.items():
        palette.setColor(role, colour(token))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, colour("muted"))
    app.setPalette(palette)


def tool_button(tip: str, kind: str = "") -> QToolButton:
    """An icon-only button with a tooltip and an accessible name"""
    button = QToolButton()
    button.setToolTip(tip)
    button.setAccessibleName(tip.split(" (")[0])
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    if kind:
        button.setProperty("kind", kind)
    return button


def label(text: str = "", name: str = "", role: str = "") -> QLabel:
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    if role:
        widget.setProperty("role", role)
    return widget


def shadow(widget: QWidget, blur: int = 48, dy: int = 18) -> None:
    """Shadow for floating layers only (sheet, pill)"""
    effect = QGraphicsDropShadowEffect(widget)
    effect.setBlurRadius(blur)
    effect.setOffset(0, dy)
    effect.setColor(Qt.GlobalColor.black)
    color = effect.color()
    color.setAlphaF(0.35)
    effect.setColor(color)
    widget.setGraphicsEffect(effect)


def transparent(*widgets: QWidget) -> None:
    """Let clicks pass through to the button a label sits in"""
    for widget in widgets:
        widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)


class Icons:
    """Icons drawn in theme colours, redrawn when the theme changes"""

    def __init__(self):
        self.jobs: list = []

    def set(self, widget, name: str, token: str, size: int = 18) -> None:
        def draw() -> None:
            icon = svg_icon(name, token, size)
            if isinstance(widget, QLabel):
                widget.setPixmap(icon.pixmap(size, size))
            else:
                widget.setIcon(icon)
                if hasattr(widget, "setIconSize"):
                    widget.setIconSize(QSize(size, size))

        self.jobs.append(draw)
        draw()

    def redraw(self) -> None:
        for draw in self.jobs:
            draw()


class SearchField(QLineEdit):
    """A line edit with a search icon drawn at its left, centred on the text"""

    ICON = 15
    # Icon plus its gap to the text, inside the style sheet's 10 px padding
    MARGIN = ICON + 8

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.icon = QIcon()
        self.setTextMargins(self.MARGIN, 0, 0, 0)

    def setIcon(self, icon: QIcon) -> None:
        self.icon = icon
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.icon.isNull():
            return
        painter = QPainter(self)
        # Drawn where the text area starts, so it follows the style sheet padding
        option = QStyleOptionFrame()
        self.initStyleOption(option)
        area = self.style().subElementRect(
            QStyle.SubElement.SE_LineEditContents, option, self
        )
        size = self.ICON
        top = (self.height() - size) // 2
        self.icon.paint(painter, area.left(), top, size, size)
        painter.end()


class RowButton(LayoutButton):
    """A checkable list row holding its own layout of labels"""

    def __init__(self, name: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName(name)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(8, 7, 10, 7)
        self.row.setSpacing(10)
