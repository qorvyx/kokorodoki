"""Line icons for the GUI as SVG text, drawn on a 24 px grid like the design mockup

Kept as strings instead of files so they ship inside the wheel and the Docker
image with no package-data setup. The colour is filled in per theme.
"""

# Stroked paths; "fill" icons are filled shapes instead
ICONS = {
    "play": '<path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.4-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5z"/>',
    "pause": '<rect x="6.5" y="5" width="4" height="14" rx="1.2"/><rect x="13.5" y="5" width="4" height="14" rx="1.2"/>',
    "prev": '<path d="M6 5v14"/><path d="M18 6.2v11.6a.8.8 0 0 1-1.2.7L9 12.7a.8.8 0 0 1 0-1.4l7.8-5.8a.8.8 0 0 1 1.2.7z"/>',
    "next": '<path d="M18 5v14"/><path d="M6 6.2v11.6a.8.8 0 0 0 1.2.7L15 12.7a.8.8 0 0 0 0-1.4L7.2 5.5a.8.8 0 0 0-1.2.7z"/>',
    "stop": '<rect x="6.5" y="6.5" width="11" height="11" rx="2"/>',
    "open": '<path d="M4 19V6a1 1 0 0 1 1-1h4.5l2 2.5H19a1 1 0 0 1 1 1V10"/><path d="M4 19l2.6-7.3a1 1 0 0 1 .95-.7H21l-2.8 8H4z"/>',
    "image": '<rect x="3.5" y="4.5" width="17" height="15" rx="2"/><circle cx="9" cy="10" r="1.8"/><path d="M20.5 16l-5-5-9 8.5"/>',
    "paste": '<rect x="5" y="5" width="14" height="16" rx="2"/><path d="M9 5V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v1"/><path d="M9 11h6M9 15h4"/>',
    "gear": '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2.2"/><circle cx="9" cy="17" r="2.2"/>',
    "down": '<path d="M7 10l5 5 5-5"/>',
    "x": '<path d="M6 6l12 12M18 6L6 18"/>',
    "search": '<circle cx="11" cy="11" r="6"/><path d="M20 20l-4.5-4.5"/>',
    "alert": '<path d="M4 9v6h4l5 4V5L8 9H4z"/><path d="M17 9l4 6M21 9l-4 6"/>',
    "warn": '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17h.01"/>',
    "chip": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 3v3M15 3v3M9 18v3M15 18v3M3 9h3M3 15h3M18 9h3M18 15h3"/>',
    "back": '<path d="M15 6l-6 6 6 6"/>',
    "follow": '<path d="M12 5v14M6 13l6 6 6-6"/>',
    "palette": '<circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 0 0 16z" fill="currentColor"/>',
    "book": '<path d="M4 5.5A1.5 1.5 0 0 1 5.5 4H11v16H5.5A1.5 1.5 0 0 1 4 18.5z"/><path d="M13 4h5.5A1.5 1.5 0 0 1 20 5.5v13a1.5 1.5 0 0 1-1.5 1.5H13z"/>',
    "keyboard": '<rect x="3" y="6" width="18" height="12" rx="2"/><path d="M7 10h.01M11 10h.01M15 10h.01M7 14h10"/>',
    "radio": '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4" fill="currentColor" stroke="none"/>',
    "radio-off": '<circle cx="12" cy="12" r="8.5"/>',
    "save": '<path d="M12 4v11M7 10.5l5 5 5-5"/><path d="M5 19.5h14"/>',
    "info": '<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5M12 8h.01"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "mic": '<rect x="9" y="3.5" width="6" height="11" rx="3"/><path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v2.5"/>',
    "trash": '<path d="M5 7h14M10 7V5h4v2M7 7l1 12.5h8L17 7"/><path d="M10.5 11v5M13.5 11v5"/>',
    "shield": '<path d="M12 3.5l7 2.7v5.3c0 4.3-3 7.6-7 9-4-1.4-7-4.7-7-9V6.2z"/>',
    "wave": '<path d="M4 12h1.5M8 8v8M11.5 5v14M15 9v6M18.5 11v2M20 12h.5"/>',
    "key": '<circle cx="8" cy="15" r="3.5"/><path d="M10.5 12.5L19 4M15.5 7.5l2.5 2.5M13.5 9.5l1.5 1.5"/>',
}
FILLED = {"play", "pause"}


def icon_svg(name: str, colour: str) -> str:
    """Return an icon as a standalone SVG document in a colour"""
    body = ICONS[name].replace("currentColor", colour)
    if name in FILLED:
        style = f'fill="{colour}" stroke="none"'
    else:
        style = (
            f'fill="none" stroke="{colour}" stroke-width="1.8" '
            'stroke-linecap="round" stroke-linejoin="round"'
        )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'width="24" height="24" {style}>{body}</svg>'
    )


def mark_svg(accent: str, on_accent: str) -> str:
    """The app mark: a heartbeat line in an accent circle (kokoro = heart, doki = beat)"""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" width="32" height="32">'
        f'<circle cx="16" cy="16" r="15" fill="{accent}"/>'
        '<path d="M6.5 17h5l2.2-5.5 3.6 10 2.4-6.2 1.3 1.7h4.5" fill="none" '
        f'stroke="{on_accent}" stroke-width="2.2" stroke-linecap="round" '
        'stroke-linejoin="round"/></svg>'
    )
