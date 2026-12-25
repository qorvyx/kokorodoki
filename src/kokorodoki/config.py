import os
import platform
from pathlib import Path

from rich.console import Console

SAMPLE_RATE = 24000  # Kokoro-82M sample rate
MIN_SPEED = 0.5
MAX_SPEED = 2.0
DEFAULT_SPEED = 1.2
DEFAULT_LANGUAGE = "a"
DEFAULT_VOICE = "af_heart"
DEFAULT_ENGINE = "kokoro"
REPO_ID = "hexgrad/Kokoro-82M"
HISTORY_FILE = ".kokorodoki_history"
HISTORY_LIMIT = 1024
PROMPT = "> "
TIMEOUT = 5

COMMANDS = [
    "!engine",
    "!lang",
    "!voice",
    "!clone",
    "!speed",
    "!stop",
    "!pause",
    "!resume",
    "!next",
    "!back",
    "!status",
    "!list_engines",
    "!list_langs",
    "!list_voices",
    "!list_all_voices",
    "!clear",
    "!clear_history",
    "!verbose",
    "!help",
    "!quit",
    "!ctrlc",
]
HOST = "127.0.0.1"
# The daemon only listens locally; containers that publish the port set
# KOKORODOKI_HOST=0.0.0.0.
BIND_HOST = os.environ.get("KOKORODOKI_HOST", HOST)
PORT = 5600
# MB above which an idle CPU daemon restarts itself (0 disables)
DEFAULT_MAX_MEMORY = 3000
# Seconds the daemon waits for a client to send before dropping it.
CLIENT_TIMEOUT = 5
# Seconds a client has to send its whole message
CLIENT_DEADLINE = 30
# Clients read at once; more are dropped until one finishes
MAX_CLIENTS = 8
# Client messages waiting to be handled; more are dropped until some are
MAX_QUEUED_MESSAGES = 16
# Largest message the daemon reads, by payload type
MAX_TEXT_BYTES = 2_000_000
MAX_IMAGE_BYTES = 20_000_000
# Largest image the daemon OCRs; decoding takes a few bytes per pixel
MAX_IMAGE_PIXELS = 40_000_000
TITLE = "kokorodoki"
WINDOW_SIZE = (900, 640)
MIN_WINDOW_SIZE = (640, 480)
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif")

console = Console()


def user_data_dir() -> str:
    """The user data folder: $XDG_DATA_HOME (~/.local/share) on Linux, %LOCALAPPDATA% on Windows"""
    if platform.system() == "Windows":
        return os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local")
    return os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")


def get_version() -> str:
    """Return the kokorodoki version from package metadata or pyproject.toml"""
    # Imported here: importlib.metadata alone adds ~40 ms to every startup
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("kokorodoki")
    except PackageNotFoundError:
        # Running from source without installing (the Docker image does this)
        import tomllib

        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        try:
            with open(pyproject, "rb") as f:
                return tomllib.load(f)["project"]["version"]
        except (OSError, KeyError, tomllib.TOMLDecodeError):
            return "unknown"
