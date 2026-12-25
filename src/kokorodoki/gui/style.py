"""The GUI's Qt style sheet, built from one theme's colour tokens

Pure string building, so it needs no Qt to import or test. Sizes follow the
design notes: controls round 10, sheets 16, chips and the play button fully.
"""

from kokorodoki.gui.core import mix

TEMPLATE = """
QWidget {{ color: {ink}; font-family: "{ui_font}"; font-size: 14px; }}
QWidget#Window, QWidget#Header, QWidget#Dock, QWidget#SettingsHeader {{
    background: {ground};
}}
QLabel {{ background: transparent; }}
QLabel[role="muted"] {{ color: {muted}; font-size: 13px; }}
QLabel[role="caption"] {{ color: {muted}; font-size: 12px; }}
QLabel[role="strong"] {{ font-weight: 700; }}
QLabel#AppName {{ font-size: 15px; font-weight: 700; }}
QLabel#DocName {{ color: {muted}; font-size: 13px; }}
QFrame#Rule {{ background: {line}; border: none; }}

QTextEdit#Reading {{
    background: {surface}; border: none;
    border-top: 1px solid {line}; border-bottom: 1px solid {line};
    selection-background-color: {band}; selection-color: {ink};
}}
QWidget#EmptyState {{ background: transparent; }}
QLabel#EmptyTitle {{ font-family: "{reading_font}"; font-size: 30px; }}
QLabel#EmptyLead {{ color: {muted}; font-size: 15px; }}
QFrame#DropHint {{ border: 1.5px dashed {line}; border-radius: 16px; }}
QLabel#PaneHint {{ color: {muted}; font-size: 12px; }}

QPushButton {{
    min-height: 36px; max-height: 36px; padding: 0 14px; border-radius: 10px;
    border: 1px solid {line}; background: transparent; color: {ink};
    font-weight: 500;
}}
QPushButton:hover {{ background: {raised}; }}
QPushButton:focus {{ border: 2px solid {accent}; }}
QPushButton:disabled {{ color: {muted}; }}
QPushButton::menu-indicator {{ width: 0; image: none; }}
QPushButton[kind="primary"] {{
    background: {accent}; color: {on_accent}; border-color: {accent}; font-weight: 700;
}}
QPushButton[kind="primary"]:hover {{ background: {accent_hover}; }}
QPushButton[kind="primary"]:focus {{ border: 2px solid {ink}; }}
QPushButton[kind="primary"]:disabled {{ background: {line}; color: {muted}; border-color: {line}; }}
QPushButton[kind="quiet"] {{ border-color: transparent; color: {muted}; }}
QPushButton[kind="quiet"]:hover {{ color: {ink}; }}
QPushButton[kind="quiet"]:focus {{ border: 2px solid {accent}; }}
QPushButton[layout="true"] {{ padding: 0; }}
QLabel#ButtonText {{ font-weight: 500; }}
QLabel#ButtonTextPrimary {{ color: {on_accent}; font-weight: 700; }}
QLabel#ButtonKeys {{ color: {muted}; font-size: 12px; }}
QLabel#ButtonKeysPrimary {{ color: {on_accent}; font-size: 12px; }}
QPushButton[kind="small"] {{ min-height: 30px; max-height: 30px; padding: 0 10px; }}

QPushButton#VoiceChip {{
    min-height: 42px; max-height: 42px; padding: 0; border-radius: 21px;
    background: {raised}; border: 1px solid {line};
}}
QPushButton#VoiceChip:hover {{ border-color: {muted}; }}
QPushButton#VoiceChip[open="true"], QPushButton#VoiceChip:focus {{ border: 1px solid {accent}; }}
QLabel#ChipName {{ font-size: 14px; font-weight: 700; }}
QLabel#ChipEngine {{ color: {muted}; font-size: 12px; }}

QToolButton {{
    border: none; border-radius: 10px; background: transparent; color: {muted};
    min-width: 36px; min-height: 36px; max-width: 36px; max-height: 36px;
}}
QToolButton:hover {{ background: {raised}; }}
QToolButton:focus {{ border: 2px solid {accent}; }}
QToolButton[kind="transport"] {{
    border-radius: 20px; min-width: 40px; min-height: 40px; max-width: 40px; max-height: 40px;
}}
QToolButton[kind="preview"] {{
    border: 1px solid {line}; border-radius: 15px;
    min-width: 30px; min-height: 30px; max-width: 30px; max-height: 30px;
}}
QToolButton#Play {{
    background: {accent}; border-radius: 28px;
    min-width: 56px; min-height: 56px; max-width: 56px; max-height: 56px;
}}
QToolButton#Play:hover {{ background: {accent_hover}; }}
QToolButton#Play:focus {{ border: 2px solid {ink}; }}
QToolButton#Play:disabled {{ background: {line}; }}

QSlider {{ min-height: 20px; background: transparent; }}
QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {line}; }}
QSlider::sub-page:horizontal {{ height: 4px; border-radius: 2px; background: {muted}; }}
QSlider::handle:horizontal {{
    width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; background: {ink};
}}
QSlider::handle:horizontal:focus {{ background: {accent}; }}
QLabel#SpeedValue {{ font-size: 14px; font-weight: 700; }}
QLabel#Where {{ color: {muted}; font-size: 13px; }}
QLabel#Clock {{ color: {ink}; font-size: 13px; }}
QLabel#ClockTotal {{ color: {muted}; font-size: 13px; }}

QWidget#StatusLine {{ background: {ground}; border-top: 1px solid {line}; }}
QLabel#StatusText, QLabel#StatusEngine {{ color: {muted}; font-size: 12px; }}

QFrame#Banner {{
    background: {danger_bg}; border: 1px solid {banner_border}; border-radius: 10px;
}}
QFrame#Banner[tone="warn"] {{ background: {warn_bg}; border-color: {warn_border}; }}
QLabel#BannerTitle {{ font-size: 14px; font-weight: 700; }}
QLabel#BannerText {{ color: {muted}; font-size: 13px; }}

QPushButton#Pill {{
    min-height: 34px; max-height: 34px; padding: 0 14px 0 10px; border-radius: 17px;
    background: {pill}; color: {on_pill}; border: none; font-size: 13px; font-weight: 600;
}}
QPushButton#Pill:hover {{ background: {pill}; }}

QWidget#Scrim {{ background: transparent; }}
QFrame#Sheet {{ background: {raised}; border: none; border-left: 1px solid {line}; }}
QLabel#SheetTitle {{ font-size: 18px; font-weight: 700; }}
QFrame#SheetTop {{ border: none; border-bottom: 1px solid {line}; }}
QFrame#SheetFoot {{ border: none; border-top: 1px solid {line}; }}
QPushButton#EngineRow, QPushButton#VoiceRow {{
    min-height: 44px; max-height: 10000px; padding: 0; text-align: left;
    border: 1px solid transparent; border-radius: 10px; background: transparent;
}}
QPushButton#EngineRow:hover, QPushButton#VoiceRow:hover {{ background: {surface}; }}
QPushButton#EngineRow:checked {{ background: {surface}; border-color: {accent}; }}
QPushButton#VoiceRow:checked {{ background: {band}; }}
QPushButton#EngineRow:focus, QPushButton#VoiceRow:focus {{ border: 2px solid {accent}; }}
QLabel#RowName {{ font-size: 14px; font-weight: 700; }}
QLabel#RowDetail {{ color: {muted}; font-size: 12px; }}
QLabel[kind="badge"] {{
    font-size: 11px; color: {muted}; border: 1px solid {line}; border-radius: 9px;
    padding: 1px 7px;
}}
QLabel[kind="badge"][tone="ok"] {{ color: {ok}; border-color: {ok_border}; }}
QLabel#GroupTitle {{ color: {muted}; font-size: 12px; padding: 10px 10px 4px 10px; }}
QLineEdit, QComboBox {{
    min-height: 34px; max-height: 34px; border-radius: 10px; border: 1px solid {line};
    background: {surface}; color: {ink}; padding: 0 10px;
    selection-background-color: {band}; selection-color: {ink};
}}
QLineEdit:focus, QComboBox:focus {{ border-color: {accent}; }}
QComboBox {{ padding-right: 32px; }}
QComboBox::drop-down {{
    subcontrol-origin: padding; subcontrol-position: center right; width: 32px;
    border: none; background: transparent;
}}
QComboBox::down-arrow {{ image: none; width: 0; height: 0; border: none; }}
QComboBox QAbstractItemView {{
    background: {raised}; border: 1px solid {line}; selection-background-color: {band};
    selection-color: {ink}; outline: none; padding: 4px;
}}

QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {line}; border-radius: 3px; min-height: 32px; }}
QScrollBar::handle:vertical:hover {{ background: {muted}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QScrollBar:horizontal {{ height: 0; }}

QWidget#SettingsBody {{ background: {surface}; border-top: 1px solid {line}; }}
QWidget#SettingsNav {{ background: {ground}; border-right: 1px solid {line}; }}
QLabel#SettingsTitle {{ font-size: 15px; font-weight: 700; }}
QPushButton[kind="nav"] {{
    border: 2px solid transparent; text-align: left; padding: 0 10px; color: {muted}; background: transparent;
}}
QPushButton[kind="nav"]:hover {{ color: {ink}; background: {raised}; }}
QPushButton[kind="nav"]:checked {{ color: {ink}; background: {raised}; font-weight: 600; }}
QPushButton[kind="nav"]:focus {{ border: 2px solid {accent}; }}
QLabel#PaneTitle {{ font-size: 20px; font-weight: 700; }}
QFrame#SettingRow {{ border: none; border-bottom: 1px solid {line}; }}
QLabel#SettingName {{ font-size: 14px; font-weight: 600; }}
QFrame#Segmented {{ border: 1px solid {line}; border-radius: 10px; }}
QPushButton[kind="seg"] {{
    min-height: 28px; max-height: 28px; padding: 0 12px; border-radius: 8px;
    border: 1px solid transparent; color: {muted}; font-size: 13px;
}}
QPushButton[kind="seg"]:checked {{
    background: {raised}; color: {ink}; font-weight: 600; border-color: {line};
}}
QPushButton[kind="seg"]:focus {{ border: 2px solid {accent}; }}
QLabel[kind="kbd"] {{
    font-size: 12px; font-weight: 600; padding: 2px 7px; border-radius: 6px;
    border: 1px solid {line}; border-bottom-width: 2px; background: {raised};
}}
QLabel#Version {{ font-weight: 600; }}

QToolTip {{
    background: {ink}; color: {surface}; border: none; padding: 4px 8px; font-size: 12px;
}}
QMenu {{
    background: {raised}; border: 1px solid {line}; border-radius: 10px; padding: 4px;
}}
QMenu::item {{ padding: 8px 14px; border-radius: 8px; color: {ink}; }}
QMenu::item:selected {{ background: {band}; }}
QMenu::separator {{ height: 1px; background: {line}; margin: 4px 8px; }}
QMessageBox, QDialog {{ background: {raised}; }}

QPushButton#EngineRow:disabled {{ background: transparent; border-color: transparent; }}
QLabel#RowName:disabled {{ color: {muted}; }}
QLabel#RowNote {{ color: {muted}; font-size: 12px; font-style: italic; }}
QLabel#RowNote[tone="busy"] {{ color: {accent}; font-style: normal; }}
QLabel#EmptyGroup {{ color: {muted}; font-size: 12px; padding: 2px 10px 8px 10px; }}
QLabel#DialogTitle {{ font-size: 20px; font-weight: 700; }}
QLabel#DialogStatus {{ color: {warn}; font-size: 13px; }}
QLabel#DialogStatus[tone="muted"] {{ color: {muted}; }}
QLabel#DialogStatus[tone="ok"] {{ color: {ok}; }}
QLabel#StepNumber {{
    border-radius: 12px; background: {band}; color: {ink}; font-size: 12px; font-weight: 700;
}}
QFrame#Clip {{ background: {surface}; border: 1px solid {line}; border-radius: 10px; }}
QFrame#Notice {{ background: {surface}; border: none; border-radius: 10px; }}
QLabel#ReadAloud {{ font-family: "{reading_font}"; font-size: 16px; }}
QLabel#Countdown {{ font-size: 14px; font-weight: 700; }}
QLabel#ConsentText {{ font-size: 14px; }}
QToolButton[kind="danger"]:hover {{ background: {danger_bg}; }}
"""


def build_stylesheet(tokens: dict[str, str], ui_font: str, reading_font: str) -> str:
    """Return the style sheet for one theme"""
    colours = {name.replace("-", "_"): value for name, value in tokens.items()}
    return TEMPLATE.format(
        **colours,
        ui_font=ui_font,
        reading_font=reading_font,
        banner_border=mix(tokens["danger"], tokens["danger-bg"], 0.35),
        warn_border=mix(tokens["warn"], tokens["warn-bg"], 0.35),
        ok_border=mix(tokens["ok"], tokens["raised"], 0.45),
    )
