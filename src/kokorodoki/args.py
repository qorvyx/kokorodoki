import argparse
import sys
from dataclasses import dataclass

from kokorodoki.config import (
    DEFAULT_ENGINE,
    DEFAULT_LANGUAGE,
    DEFAULT_MAX_MEMORY,
    DEFAULT_SPEED,
    DEFAULT_VOICE,
    MAX_SPEED,
    MIN_SPEED,
    PORT,
    console,
    get_version,
)
from kokorodoki.console import (
    display_engines,
    display_languages,
    display_themes,
    display_voices,
    save_history,
)
from kokorodoki.engines import (
    ENGINES,
    default_voice,
    engine_ids,
    parse_voice,
    voice_language,
)
from kokorodoki.gui.core import parse_theme
from kokorodoki.languages import get_language_map


@dataclass
class Args:
    language: str
    voice: str
    speed: float
    history_off: bool
    device: str | None
    input_text: str | None
    output_file: str | None
    all_voices: bool
    setup: bool
    daemon: bool
    port: int
    max_memory: int | None
    gui: bool
    theme: str | None
    verbose: bool
    ctrl_c_off: bool
    is_srt_file: bool
    engine: str = DEFAULT_ENGINE
    # Which of engine, language and voice were given on the command line
    chosen: frozenset[str] = frozenset()


def parse_args() -> Args:
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        prog="kokorodoki",
        description="Real-time TTS with Kokoro-82M.",
    )

    parser.add_argument(
        "--list-languages",
        "--list_languages",
        action="store_true",
        help="List available languages",
    )
    parser.add_argument(
        "--list-voices",
        "--list_voices",
        type=str,
        nargs="?",
        const=None,
        default=False,
        help="List available voices. Optionally provide a language to filter by.",
    )
    parser.add_argument(
        "--list-engines",
        "--list_engines",
        action="store_true",
        help="List the TTS engines and whether they are installed",
    )
    parser.add_argument(
        "--themes",
        action="store_true",
        help="Show the available gui themes",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Show the version and exit",
    )

    parser.add_argument(
        "--engine",
        type=str,
        default=None,
        choices=engine_ids(),
        help=f"TTS engine (default: {DEFAULT_ENGINE}; use --list-engines to list them)",
    )
    parser.add_argument(
        "--language",
        "-l",
        type=str,
        default=None,
        help=f"Initial language code (default: '{DEFAULT_LANGUAGE}' for American English)",
    )
    parser.add_argument(
        "--voice",
        "-v",
        type=str,
        default=None,
        help=(
            f"Initial voice, or engine:voice (default: '{DEFAULT_VOICE}', or the "
            "first voice of --language)"
        ),
    )
    parser.add_argument(
        "--speed",
        "-s",
        type=float,
        default=DEFAULT_SPEED,
        help=f"Initial speed (default: {DEFAULT_SPEED}, range: {MIN_SPEED}-{MAX_SPEED})",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help=(
            "Set the device for computation ('cuda' for GPU or 'cpu'). "
            "Default: Auto-selects 'cuda' if available, otherwise falls back to 'cpu'. "
            "If 'cuda' is specified but unavailable, raises an error."
        ),
    )

    parser.add_argument(
        "--history-off",
        "--history_off",
        action="store_true",
        help="Disable the saving of history",
    )
    parser.add_argument(
        "--verbose",
        "-V",
        action="store_true",
        help="Print what is being done",
    )
    parser.add_argument(
        "--ctrl_c_off",
        "-c",
        action="store_true",
        help="Make Ctrl+C not end playback",
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Read a text/file with all the available voices (only valid when --text or --file is used)",
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--text",
        "-t",
        default=None,
        type=str,
        help="Supply text",
    )
    input_group.add_argument(
        "--file",
        "-f",
        default=None,
        type=str,
        help="Supply path to a text file or SRT subtitle file (SRT files detected automatically)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output file path (only valid when --text or --file is used)",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Download the models and exit (useful for first-time setup)",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Daemon mode",
    )
    parser.add_argument(
        "--port", type=int, default=PORT, help=f"Choose a port number (default: {PORT})"
    )
    parser.add_argument(
        "--max-memory",
        "--max_memory",
        type=int,
        default=None,
        help=(
            "Daemon only: restart when idle and above this many MB, 0 disables "
            f"(default: {DEFAULT_MAX_MEMORY} on CPU, 0 on GPU)"
        ),
    )
    parser.add_argument(
        "--gui",
        "-g",
        action="store_true",
        help="Gui mode",
    )
    parser.add_argument(
        "--theme",
        type=str,
        default=None,
        help=(
            "Gui theme: evening, morning or system; the old numbers 1-4 open "
            "evening and 5-7 morning (default: the last one picked, else evening; "
            "use --themes to list them)"
        ),
    )

    args = parser.parse_args()

    if args.version:
        print(f"kokorodoki {get_version()}")
        sys.exit(0)

    # Display lists if requested
    if args.list_languages:
        display_languages()
        sys.exit(0)

    if args.list_engines:
        display_engines()
        sys.exit(0)

    if args.list_voices is not False:
        display_voices(args.list_voices, args.engine or DEFAULT_ENGINE)
        sys.exit(0)

    if args.themes:
        display_themes()
        sys.exit(0)

    # Validate modes
    selected_mode = sum(
        [args.gui, args.daemon, (args.text is not None or args.file is not None)]
    )
    if selected_mode not in (0, 1):
        console.print(
            "[bold red]Error:[/] Only one mode (Console, GUI, Daemon, or CLI) can be selected."
        )
        sys.exit(1)
    if args.theme is not None and not args.gui:
        console.print(
            "[bold yellow]Warning:[/] Invalid use of --theme without --gui or -g"
        )
    if selected_mode == 1 and (args.verbose or args.ctrl_c_off or args.history_off):
        console.print(
            "[bold yellow]Warning:[/] Invalid use of verbose, ctrl_c_off, or history_off with mode other than Console."
        )
    if args.port != PORT and not args.daemon:
        console.print("[bold yellow]Warning:[/] Invalid use of --port without --daemon")
    if args.max_memory is not None and not args.daemon:
        console.print(
            "[bold yellow]Warning:[/] Invalid use of --max-memory without --daemon"
        )

    # Validate inputs
    languages = get_language_map()
    chosen = frozenset(
        name
        for name, value in (
            ("engine", args.engine),
            ("language", args.language),
            ("voice", args.voice),
        )
        if value is not None
    )
    if args.language is None:
        args.language = DEFAULT_LANGUAGE

    if args.language not in languages:
        console.print(f"[bold red]Error:[/] Invalid language '{args.language}'")
        display_languages()
        sys.exit(1)

    engine = args.engine or DEFAULT_ENGINE
    if args.voice is not None:
        voice_engine, args.voice = parse_voice(args.voice, engine)
        if args.engine is not None and voice_engine != args.engine:
            console.print(
                f"[bold red]Error:[/] Voice '{voice_engine}:{args.voice}' is not a "
                f"{ENGINES[args.engine].name} voice"
            )
            sys.exit(1)
        engine = voice_engine
    info = ENGINES[engine]

    if args.language not in info.languages:
        console.print(
            f"[bold red]Error:[/] {info.name} doesn't read {languages[args.language]}"
        )
        display_engines()
        sys.exit(1)

    # Without --voice, use a voice made for the chosen language
    if args.voice is None:
        args.voice = default_voice(engine, args.language)

    voice_lang = voice_language(engine, args.voice, args.language)
    if voice_lang is None:
        console.print(f"[bold red]Error:[/] Invalid {info.name} voice '{args.voice}'")
        display_voices(engine_id=engine)
        sys.exit(1)
    if not args.all and voice_lang != args.language:
        console.print(
            f"[bold red]Error:[/] Voice '{args.voice}' is not made for language '{languages[args.language]}'"
        )
        display_voices(engine_id=engine)
        sys.exit(1)

    if not MIN_SPEED <= args.speed <= MAX_SPEED:
        console.print(
            f"[bold red]Error:[/] Speed must be between {MIN_SPEED} and {MAX_SPEED}"
        )
        sys.exit(1)

    if args.theme is not None:
        theme = parse_theme(args.theme)
        if theme is None:
            console.print(f"[bold red]Error:[/] Invalid theme '{args.theme}'")
            display_themes()
            sys.exit(1)
        args.theme = theme

    if args.max_memory is not None and args.max_memory < 0:
        console.print("[bold red]Error:[/] --max-memory can't be negative")
        sys.exit(1)

    if not 0 <= args.port <= 65535:
        console.print(
            f"[bold red]Error:[/] Port {args.port} is out of valid range (0-65535)."
        )
        sys.exit(1)

    if args.output is not None and not args.output.endswith(".wav"):
        console.print("[bold red]Error:[/] The output file name should end with .wav")
        sys.exit(1)

    # Validate that output or all isn't used without input
    if args.output is not None and args.all:
        console.print("[bold red]Error:[/] --output/-o can't be used with --all")
        sys.exit(1)
    if args.output is not None and args.text is None and args.file is None:
        console.print(
            "[bold red]Error:[/] --output/-o can only be used with --text or --file"
        )
        sys.exit(1)
    if args.all and args.text is None and args.file is None:
        console.print(
            "[bold red]Error:[/] --all can only be used with --text or --file"
        )
        sys.exit(1)

    # Handle input
    input_text = None
    is_srt_file = False
    if args.file is not None:
        if not args.file.strip():
            console.print("[bold red]Error:[/] File path cannot be empty")
            sys.exit(1)

        # Check if it's an SRT file based on extension
        is_srt_file = args.file.lower().endswith(".srt")

        # Validate SRT files can't be used with --all
        if is_srt_file and args.all:
            console.print("[bold red]Error:[/] --all cannot be used with SRT files")
            sys.exit(1)

        try:
            # Validate file exists and is readable
            with open(args.file, encoding="utf-8") as f:
                if is_srt_file:
                    # Just validate SRT file is readable, don't load content
                    f.read()
                    input_text = args.file  # Store file path for SRT files
                else:
                    # Load content for text files
                    input_text = f.read()
        except Exception as e:
            file_type = "SRT file" if is_srt_file else "file"
            console.print(f"[bold red]Error reading {file_type}:[/] {e}")
            sys.exit(1)
    elif args.text is not None:
        if not args.text.strip():
            console.print("[bold red]Error:[/] Text cannot be empty")
            sys.exit(1)
        input_text = args.text

    return Args(
        args.language,
        args.voice,
        args.speed,
        args.history_off,
        args.device,
        input_text,
        args.output,
        args.all,
        args.setup,
        args.daemon,
        args.port,
        args.max_memory,
        args.gui,
        args.theme,
        args.verbose,
        args.ctrl_c_off,
        is_srt_file,
        engine,
        chosen,
    )


def get_input(history_off: bool, prompt="> ") -> str:
    user_input = input(prompt).strip()
    save_history(history_off)
    return user_input
