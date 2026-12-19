import argparse
import math
import os
import platform
import socket
import subprocess
import sys
from enum import Enum

if platform.system() == "Windows":
    try:
        import pyperclip
    except ImportError:
        pyperclip = None

from kokorodoki.config import (
    DEFAULT_LANGUAGE,
    HOST,
    MAX_SPEED,
    MIN_SPEED,
    PORT,
    get_version,
)
from kokorodoki.console import display_languages, display_voices
from kokorodoki.languages import get_language_map, get_voices
from kokorodoki.protocol import message_limit


class Action(Enum):
    NONE = 0
    STOP = 1
    PAUSE = 2
    RESUME = 3
    NEXT = 4
    BACK = 5
    EXIT = 6


ACTION_MAPPING = {
    "stop": Action.STOP,
    "pause": Action.PAUSE,
    "resume": Action.RESUME,
    "next": Action.NEXT,
    "back": Action.BACK,
    "exit": Action.EXIT,
}

ACTION_COMMANDS = {
    Action.EXIT: "!exit",
    Action.STOP: "!stop",
    Action.PAUSE: "!pause",
    Action.RESUME: "!resume",
    Action.NEXT: "!next",
    Action.BACK: "!back",
}


def read_wayland_clipboard():
    try:
        types = subprocess.check_output(
            ["wl-paste", "--list-types"], text=True
        ).splitlines()

        if "image/png" in types:
            return subprocess.check_output(["wl-paste", "--type", "image/png"])

        if any(t.startswith("text/plain") for t in types):
            return subprocess.check_output(["wl-paste"], text=True)

        return None

    except subprocess.CalledProcessError as e:
        print(f"Error reading clipboard: {e}")
        return None
    except FileNotFoundError:
        print("Error: wl-paste is not installed. Please install wl-clipboard.")
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None


def read_x11_clipboard():
    try:
        types = subprocess.check_output(
            ["xclip", "-selection", "clipboard", "-t", "TARGETS", "-o"],
            text=True,
        ).splitlines()

        if "image/png" in types:
            return subprocess.check_output(
                ["xclip", "-selection", "clipboard", "-t", "image/png", "-o"]
            )

        if "UTF8_STRING" in types or "STRING" in types:
            return subprocess.check_output(
                ["xclip", "-selection", "clipboard", "-o"], text=True
            )

        return None

    except subprocess.CalledProcessError as e:
        print(f"Error reading clipboard: {e}")
        return None
    except FileNotFoundError:
        print("Error: xclip is not installed. Please install it first.")
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None


def read_wayland_selection():
    try:
        return subprocess.check_output(["wl-paste", "--primary"], text=True)
    except subprocess.CalledProcessError as e:
        print(f"Error reading clipboard: {e}")
        return None
    except FileNotFoundError:
        print("Error: wl-paste is not installed. Please install wl-clipboard.")
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None


def read_x11_selection():
    try:
        return subprocess.check_output(
            ["xclip", "-selection", "primary", "-out"], text=True
        )
    except subprocess.CalledProcessError as e:
        print(f"Error reading clipboard: {e}")
        return None
    except FileNotFoundError:
        print("Error: xclip is not installed. Please install it first.")
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None


def get_text(clipboard: bool) -> str | bytes | None:
    """Get selected text or clipboard content"""

    if platform.system() == "Windows":
        # On Windows use pyperclip
        if pyperclip is None:
            print("Error: pyperclip is not installed. Please install it first.")
            return None
        try:
            return pyperclip.paste()
        except pyperclip.PyperclipException as e:
            print(f"Error reading clipboard on Windows: {e}")
            return None

    is_wayland = os.environ.get("WAYLAND_DISPLAY") is not None

    if is_wayland:
        if clipboard:
            return read_wayland_clipboard()
        return read_wayland_selection()
    else:
        if clipboard:
            return read_x11_clipboard()
        return read_x11_selection()


def format_mb(size: int) -> str:
    """Return a byte count in MB, rounded up to 0.1 so it never reads as the limit"""
    return f"{math.ceil(size / 100_000) / 10:g} MB"


def message_size_error(message: bytes) -> str | None:
    """Why the daemon would refuse message for its size, None if it fits"""
    limit = message_limit(message[:6])
    if len(message) <= limit:
        return None
    kind = "Image is too large" if message.startswith(b"IMAGE:") else "Text is too long"
    return f"{kind} to send ({format_mb(len(message))}, limit {format_mb(limit)})"


def send_message(message: bytes) -> None:
    """Send one message to the daemon, exiting with an error if it is too large"""
    error = message_size_error(message)
    if error is not None:
        print(f"Error: {error}")
        sys.exit(1)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client_socket:
        client_socket.connect((HOST, PORT))
        client_socket.sendall(message)


def send_text(clipboard: bool) -> None:
    """Send selected text or clipboard content"""
    content = get_text(clipboard)
    if isinstance(content, bytes):
        send_message(b"IMAGE:" + content)
    elif content is not None:
        send_message(b"TEXT:" + content.encode())


def send_action(action: str) -> None:
    """Send action"""
    send_message(action.encode())


def settings_commands(
    speed: float | None, language: str | None, voice: str | None, status: bool
) -> list[str]:
    """Return the daemon commands for the requested changes, in the order to run them"""
    commands = []
    if language is not None:
        commands.append(f"!lang {language}")
    if speed is not None:
        commands.append(f"!speed {speed}")
    if voice is not None:
        commands.append(f"!voice {voice}")
    if status:
        commands.append("!status")
    return commands


def parse_args() -> tuple[Action, float | None, str | None, str | None, bool, bool]:
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description="Interact with kokorodoki daemon",
    )

    global PORT

    parser.add_argument(
        "--clipboard",
        "-c",
        action="store_true",
        help="Get text and images from clipboard",
    )
    parser.add_argument(
        "--port", type=int, default=PORT, help=f"Choose a port number (default: {PORT})"
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Show the version and exit",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Get current settings",
    )
    parser.add_argument(
        "--language",
        "-l",
        type=str,
        help=f"Change language ('{DEFAULT_LANGUAGE}' for American English)",
    )
    parser.add_argument(
        "--voice",
        "-v",
        type=str,
        help="Change voice",
    )
    parser.add_argument(
        "--speed",
        "-s",
        type=float,
        help=f"Change speed (range: {MIN_SPEED}-{MAX_SPEED})",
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
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--stop",
        action="store_true",
        help="Stop reading",
    )
    input_group.add_argument(
        "--pause",
        action="store_true",
        help="Pause reading",
    )
    input_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume reading",
    )
    input_group.add_argument(
        "--next",
        action="store_true",
        help="Skip a sentence",
    )
    input_group.add_argument(
        "--back",
        action="store_true",
        help="Back one sentence",
    )
    input_group.add_argument(
        "--exit",
        action="store_true",
        help="Stop reading and shut the daemon down",
    )

    args = parser.parse_args()

    if args.version:
        print(f"kokorodoki {get_version()}")
        sys.exit(0)

    if args.list_languages:
        display_languages()
        sys.exit(0)

    if args.list_voices is not False:
        display_voices(args.list_voices)
        sys.exit(0)

    languages = get_language_map()
    voices = get_voices()

    if args.language is None and args.voice is not None:
        args.language = args.voice[0]
    elif args.language is not None and args.language not in languages:
        print(f"Error: Invalid language '{args.language}'")
        display_languages()
        sys.exit(1)

    if args.voice is not None:
        if args.voice not in voices:
            print(f"Error: Invalid voice '{args.voice}'")
            display_voices()
            sys.exit(1)
        if not args.voice.startswith(args.language):
            print(
                f"Error: Voice '{args.voice}' is not made for language '{get_language_map()[args.language]}'"
            )
            display_voices()
            sys.exit(1)

    if args.speed is not None and not MIN_SPEED <= args.speed <= MAX_SPEED:
        print(f"Error: Speed must be between {MIN_SPEED} and {MAX_SPEED}")
        sys.exit(1)

    action = next(
        (ACTION_MAPPING[flag] for flag in ACTION_MAPPING if getattr(args, flag, False)),
        Action.NONE,
    )

    PORT = args.port
    return (action, args.speed, args.language, args.voice, args.status, args.clipboard)


def send(
    action: Action,
    speed: float | None,
    language: str | None,
    voice: str | None,
    status: bool,
    clipboard: bool,
) -> None:
    "Send commands or clipboard."
    if action in ACTION_COMMANDS:
        send_action(ACTION_COMMANDS[action])
        return

    commands = settings_commands(speed, language, voice, status)
    if not commands:
        send_text(clipboard)
        return

    # One message, so the daemon runs them in this order
    send_action("\n".join(commands))


def main():
    """Main entry point."""
    args = parse_args()
    try:
        send(*args)
    except ConnectionRefusedError:
        print(f"Error: No kokorodoki daemon is listening on {HOST}:{PORT}.")
        print("Start it with: kokorodoki --daemon")
        sys.exit(1)
    except OSError as e:
        print(f"Error: Sending to the daemon on {HOST}:{PORT} failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
