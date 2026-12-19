"""The interactive console: tables, help, readline history and completion"""

import os
import platform

if platform.system() == "Windows":
    try:
        import pyreadline3 as readline
    except ImportError:
        # Only !clear_history needs it on Windows
        readline = None
else:
    import readline

from rich import box
from rich.table import Table

from kokorodoki.config import COMMANDS, HISTORY_FILE, HISTORY_LIMIT, console
from kokorodoki.languages import get_language_map, get_voices


def display_themes() -> None:
    """Display available gui themes"""
    table = Table(title="Available Themes", box=box.ROUNDED)
    table.add_column("--theme", style="cyan")
    table.add_column("Theme", style="green")

    table.add_row("evening (or 1-4)", "Evening, dark (default)")
    table.add_row("morning (or 5-7)", "Morning, light")
    table.add_row("system", "Match the system")

    console.print(table)


def display_languages() -> None:
    """Display available languages in a formatted table."""
    languages = get_language_map()
    table = Table(title="Available Languages", box=box.ROUNDED)
    table.add_column("Code", style="cyan")
    table.add_column("Language", style="green")

    for code, name in languages.items():
        table.add_row(code, name)

    console.print(table)


def display_voices(language=None) -> None:
    """Display available voices in a formatted table."""
    voices = get_voices()
    table = Table(title="Available Voices", box=box.ROUNDED)
    table.add_column("Voice ID", style="cyan")
    table.add_column("Prefix", style="yellow")

    if language not in get_language_map() and language is not None:
        console.print(f"[bold red]Error:[/] Invalid language '{language}'")
        display_languages()
        return

    for voice in voices:
        prefix, _ = voice.split("_", 1)
        if language is None or language == prefix[0]:
            prefix_desc = {
                "a": "American",
                "b": "British",
                "e": "Spanish",
                "f": "French",
                "h": "Hindi",
                "i": "Italian",
                "p": "Portuguese",
                "j": "Japanese",
                "z": "Mandarin",
            }.get(prefix[0], "Unknown")
            gender = "Female" if prefix[1] == "f" else "Male"
            table.add_row(voice, f"{prefix_desc} {gender}")

    console.print(table)


def display_status(language: str, voice: str, speed: float) -> None:
    """Display current settings."""
    console.print("[green]Currently:[/]")
    console.print(f"  Language: [cyan]{get_language_map()[language]}[/]")
    console.print(f"  Voice: [cyan]{voice}[/]")
    console.print(f"  Speed: [cyan]{speed}[/]")


def format_status(language: str, voice: str, speed: float) -> str:
    """Return current settings as a formatted string."""
    status_lines = [
        f"Current language: {get_language_map()[language]}.",
        f"Current voice: {voice}.",
        f"Current speed: {speed}.",
    ]
    return "\n".join(status_lines)


def display_help() -> None:
    """Display help information for available commands."""
    table = Table(
        title="[bold]Command Help[/bold]",
        box=box.ROUNDED,
        title_style="bold magenta",
        header_style="bold white",
    )
    table.add_column("Command", style="cyan", width=20)
    table.add_column("Description", style="green")
    table.add_column("Example", style="yellow")

    command_groups = [
        {
            "group": "Playback Control",
            "commands": [
                ("!stop, !s", "Stop current playback", "!stop"),
                ("!pause, !p", "Pause playback", "!pause"),
                ("!resume, !r", "Resume playback", "!resume"),
                ("!next, !n", "Skip to next sentence", "!next"),
                ("!back, !b", "Go to previous sentence", "!back"),
            ],
        },
        {
            "group": "Audio Settings",
            "commands": [
                ("!lang <code>", "Change language", "!lang b"),
                ("!voice <name>", "Change voice", "!voice af_bella"),
                ("!speed <value>", "Set playback speed (0.5-2.0)", "!speed 1.5"),
            ],
        },
        {
            "group": "Information",
            "commands": [
                ("!list_langs", "List available languages", "!list_langs"),
                (
                    "!list_voices",
                    "List available voices for current language",
                    "!list_voices",
                ),
                (
                    "!list_all_voices",
                    "List voices for all languages",
                    "!list_all_voices",
                ),
                ("!status", "Show current settings", "!status"),
            ],
        },
        {
            "group": "Interface",
            "commands": [
                ("!clear", "Clear the screen", "!clear"),
                ("!clear_history", "Clear command history", "!clear_history"),
                ("!verbose", "Toggle verbose mode", "!verbose"),
                ("!ctrlc", "Change the effect of Ctrl+C", "!ctrlc"),
                ("!help, !h", "Show this help message", "!help"),
                ("!quit, !q", "Exit the program", "!quit"),
            ],
        },
    ]

    for group in command_groups:
        table.add_row(
            f"[bold underline]{group['group']}[/]", "", "", style="bold green"
        )
        for cmd, desc, example in group["commands"]:
            table.add_row(cmd, desc, example)

    console.print(table)
    console.print(
        "[italic dim]Tip: Use commands with aliases (e.g., !s for !stop) for faster input.[/]\n"
    )


def clear_history() -> None:
    if readline is not None:
        readline.clear_history()
    if platform.system() != "Windows":
        try:
            readline.write_history_file(HISTORY_FILE)
        except OSError:
            pass
    console.print("[bold yellow]History cleared.[/]")


def save_history(history_off: bool) -> None:
    if platform.system() == "Windows":
        return
    if not history_off:
        try:
            readline.write_history_file(HISTORY_FILE)
        except OSError:
            console.print("[bold red]Error saving history file.[/]")


def init_history(history_off: bool) -> None:
    """Load history file and set the limit"""
    if platform.system() == "Windows":
        return
    if not history_off:
        if os.path.exists(HISTORY_FILE):
            try:
                readline.read_history_file(HISTORY_FILE)
            except OSError:
                pass
        readline.set_history_length(HISTORY_LIMIT)


def init_completer() -> None:
    if platform.system() == "Windows":
        return
    readline.parse_and_bind("tab: complete")
    readline.set_completer(completer)
    readline.set_completer_delims("")
    readline.parse_and_bind("set completion-ignore-case on")


def completer(text: str, state: int) -> str | None:
    """Auto-complete function for readline."""
    if platform.system() == "Windows":
        return None
    options = [cmd for cmd in COMMANDS if cmd.startswith(text)]
    return options[state] if state < len(options) else None
