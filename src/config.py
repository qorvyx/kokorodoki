import os
from pathlib import Path

from rich.console import Console

SAMPLE_RATE = 24000  # Kokoro-82M sample rate
MIN_SPEED = 0.5
MAX_SPEED = 2.0
DEFAULT_SPEED = 1.2
DEFAULT_LANGUAGE = "a"
DEFAULT_VOICE = "af_heart"
REPO_ID = "hexgrad/Kokoro-82M"
HISTORY_FILE = ".kokorodoki_history"
HISTORY_LIMIT = 1024
PROMPT = "> "
TIMEOUT = 5

COMMANDS = [
    "!lang",
    "!voice",
    "!speed",
    "!stop",
    "!pause",
    "!resume",
    "!next",
    "!back",
    "!status",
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
TITLE = "KokoroDoki"
WINDOW_SIZE = "900x680"
MIN_WINDOW_SIZE = (640, 480)
DEFAULT_THEME = 1
# Installed fonts are picked at runtime, first match wins
UI_FONTS = ["Inter", "Segoe UI", "Cantarell", "Noto Sans", "DejaVu Sans"]
READING_FONTS = ["Noto Serif", "Georgia", "DejaVu Serif"]
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif")

console = Console()


def get_version() -> str:
    """Return the kokorodoki version from package metadata or pyproject.toml"""
    # Imported here: importlib.metadata alone adds ~40 ms to every startup
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("kokorodoki")
    except PackageNotFoundError:
        # Running from source without installing (the Docker image does this)
        import tomllib

        pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
        try:
            with open(pyproject, "rb") as f:
                return tomllib.load(f)["project"]["version"]
        except (OSError, KeyError, tomllib.TOMLDecodeError):
            return "unknown"


def __getattr__(name: str) -> str:
    """Compute VERSION only when something imports it (the GUI)"""
    if name == "VERSION":
        return f"v{get_version()}"
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
