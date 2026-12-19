import ctypes
import errno
import gc
import io
import os
import platform
import queue
import re
import socket
import sys
import threading
import time
from dataclasses import dataclass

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

from config import (
    CLIENT_DEADLINE,
    COMMANDS,
    HISTORY_FILE,
    HISTORY_LIMIT,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    MAX_TEXT_BYTES,
    console,
)


class MessageTooLarge(Exception):
    """A client message passed its size limit"""


def message_limit(head: bytes) -> int:
    """Return the size limit in bytes of a message starting with head"""
    return MAX_IMAGE_BYTES if head.startswith(b"IMAGE:") else MAX_TEXT_BYTES


def read_client_message(
    conn: socket.socket, timeout: float, deadline: float = CLIENT_DEADLINE
) -> bytes | None:
    """Read one message until the client closes; None if it is silent or too slow

    Raises MessageTooLarge once the message passes its size limit
    """
    end = time.monotonic() + deadline
    chunks = []
    size = 0
    head = b""
    try:
        while True:
            remaining = end - time.monotonic()
            if remaining <= 0:
                return None
            conn.settimeout(min(timeout, remaining))
            chunk = conn.recv(65536)
            if not chunk:
                break
            if len(head) < 6:
                head = (head + chunk)[:6]
            size += len(chunk)
            limit = message_limit(head)
            if size > limit:
                raise MessageTooLarge(f"over {limit} bytes")
            chunks.append(chunk)
    except TimeoutError:
        return None
    return b"".join(chunks)


def check_image(data: bytes, max_pixels: int = MAX_IMAGE_PIXELS) -> str | None:
    """Why an image can't be read safely, None if it can be OCR'd"""
    from PIL import Image

    try:
        # Only the header is read here, not the pixels
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    except Exception as e:
        return f"unreadable image ({e})"
    if width * height > max_pixels:
        return f"{width}x{height} image is above {max_pixels} pixels"
    return None


# accept() errors meaning the listening socket itself is unusable; any other
# error is about one connection or a passing shortage (errno values, then
# Windows WSAEBADF, WSAEINVAL and WSAENOTSOCK)
FATAL_ACCEPT_ERRORS = {
    errno.EBADF,
    errno.EINVAL,
    errno.ENOTSOCK,
    10009,
    10022,
    10038,
}


def is_transient_accept_error(e: OSError) -> bool:
    """Whether the daemon can keep accepting after this accept() error"""
    return e.errno not in FATAL_ACCEPT_ERRORS


# Lets put_if_room check and put as one step
_put_if_room_lock = threading.Lock()


def put_if_room(messages: queue.Queue, item, limit: int) -> bool:
    """Put item unless messages holds limit items already; False if dropped"""
    # Only these puts are bounded, so other items can never be lost or wait
    with _put_if_room_lock:
        if messages.qsize() >= limit:
            return False
        messages.put(item)
        return True


def is_address_in_use(e: BaseException) -> bool:
    """Whether a bind failed because the port is taken (Linux or Windows)"""
    return isinstance(e, OSError) and (
        e.errno in (errno.EADDRINUSE, 10048) or getattr(e, "winerror", None) == 10048
    )


def is_client_message(data: bytes) -> bool:
    """Whether data looks like a client payload: TEXT:, IMAGE: or plain text"""
    if data.startswith((b"TEXT:", b"IMAGE:")):
        return True
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return bool(text.strip()) and all(c.isprintable() or c.isspace() for c in text)


def is_command_message(data: bytes) -> bool:
    """Whether data is a bare !command; TEXT:/IMAGE: payloads are always read aloud"""
    if data.startswith((b"TEXT:", b"IMAGE:")):
        return False
    return data.decode(errors="replace").startswith("!")


def is_spoken_text(data: bytes) -> bool:
    """Whether data is text read aloud now, which outdates any image being read"""
    return not data.startswith(b"IMAGE:") and not is_command_message(data)


def run_command_lines(text: str, handle) -> None:
    """Run handle(cmd, arg) for each command line; one failing doesn't stop the rest"""
    for line in text.splitlines():
        parts = line.split(maxsplit=1)
        if not parts:
            continue
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""
        print(f"Received {line.strip()}")
        try:
            handle(cmd, arg)
        except Exception as e:
            print(f"Error running {line.strip()}: {e}")


def get_language_map() -> dict[str, str]:
    """Return the available languages"""
    return {
        "a": "American English",
        "b": "British English",
        "e": "Spanish",
        "f": "French",
        "h": "Hindi",
        "i": "Italian",
        "p": "Brazilian Portuguese",
        "j": "Japanese",
        "z": "Mandarin Chinese",
    }


def get_easyocr_language_map() -> dict[str, str]:
    """Return the available languages for EasyOCR"""
    return {
        "a": "en",
        "b": "en",
        "e": "es",
        "f": "fr",
        "h": "hi",
        "i": "it",
        "p": "pt",
        "j": "ja",
        "z": "ch_sim",
    }


def get_easyocr_languages(language_code: str) -> list[str]:
    """Return the EasyOCR languages for a language code"""
    lang = get_easyocr_language_map().get(language_code)
    return [lang] if lang else []


def ocr_needs_load(loaded: list[str] | None, wanted: list[str]) -> bool:
    """Whether the OCR reader must be (re)built for the wanted languages"""
    return loaded != wanted


class OcrReader:
    """EasyOCR reader loaded on first use, rebuilt only when its languages change"""

    def __init__(self, language_code: str):
        self.languages = get_easyocr_languages(language_code)
        self._loaded: list[str] | None = None
        # Turned off for good after the GPU ran out of memory
        self.gpu = True
        # Called when a read moves to the CPU, e.g. to tell the user
        self.on_cpu = None
        self._reader = None
        # Held only briefly, so set_language never waits for a load
        self._lock = threading.Lock()
        # One load at a time, so two readers are never built at once
        self._load_lock = threading.Lock()
        # One read at a time, so two images don't double the memory used
        self._read_lock = threading.Lock()

    def set_language(self, language_code: str) -> None:
        """Use a new language, loaded on the next read"""
        languages = get_easyocr_languages(language_code)
        with self._lock:
            self.languages = languages

    def load(self):
        """Load the reader if needed and return it"""
        with self._load_lock:
            with self._lock:
                wanted = self.languages
                if not ocr_needs_load(self._loaded, wanted):
                    return self._reader
                # Drop the old reader first, so two are never held at once
                self._reader = self._loaded = None
            import easyocr

            # Built outside the short lock; if the language changed meanwhile,
            # the next read rebuilds it
            reader = easyocr.Reader(wanted, gpu=self.gpu)
            with self._lock:
                self._reader = reader
                self._loaded = wanted
            return reader

    def readtext(self, image, on_cpu=None) -> list:
        """Read text from an image path or bytes, on the CPU if the GPU is out of memory

        on_cpu, else self.on_cpu, is called when this read moves to the CPU.
        """
        with self._read_lock:
            try:
                return self.load().readtext(image)
            except Exception as e:
                if not self.gpu or not is_cuda_oom(e):
                    raise
            console.print("[yellow]OCR ran out of GPU memory, reading on the CPU[/]")
            on_cpu = on_cpu or self.on_cpu
            if on_cpu is not None:
                on_cpu()
            with self._lock:
                self.gpu = False
                self._reader = self._loaded = None
            free_cuda_cache()
            return self.load().readtext(image)


def is_cuda_oom(error: BaseException) -> bool:
    """Whether an error is torch running out of GPU memory"""
    return type(error).__name__ == "OutOfMemoryError" or "out of memory" in str(error)


def free_cuda_cache() -> None:
    """Hand cached GPU memory back, if torch is loaded"""
    gc.collect()
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# Pieces this short and this unsure are usually specks, not text
OCR_SPECK_LENGTH = 3
OCR_SPECK_CONFIDENCE = 0.3
# A short, unsure piece less than this share of its line's height is a mark
# read as text, e.g. a closing quote read as "9)"
OCR_MARK_HEIGHT = 0.5
OCR_MARK_CONFIDENCE = 0.5
# A gap between two lines this many line heights tall starts a paragraph
OCR_PARAGRAPH_GAP = 0.8


def ocr_text(results: list) -> str:
    """Rebuild lines and paragraphs from easyocr's (box, text, confidence) results"""
    pieces = []
    for corners, text, confidence in results:
        text = (text or "").strip()
        if not text:
            continue
        if len(text) <= OCR_SPECK_LENGTH and confidence < OCR_SPECK_CONFIDENCE:
            continue
        ys = [point[1] for point in corners]
        left = min(point[0] for point in corners)
        pieces.append((min(ys), max(ys), left, text, confidence))
    pieces.sort()
    # Pieces whose middle falls inside a line's height join that line
    lines: list[list] = []
    for top, bottom, left, text, confidence in pieces:
        middle = (top + bottom) / 2
        line = lines[-1] if lines else None
        piece = (left, text, bottom - top, confidence)
        if line is not None and line[0] <= middle <= line[1]:
            line[0], line[1] = min(line[0], top), max(line[1], bottom)
            line[2].append(piece)
        else:
            lines.append([top, bottom, [piece]])
    out = ""
    previous = None
    for top, bottom, words in lines:
        tallest = max(height for _, _, height, _ in words)
        text = " ".join(
            word
            for _, word, height, confidence in sorted(words)
            if not (
                len(words) > 1
                and len(word) <= OCR_SPECK_LENGTH
                and confidence < OCR_MARK_CONFIDENCE
                and height < OCR_MARK_HEIGHT * tallest
            )
        )
        if previous is not None:
            height = max(1.0, previous[1] - previous[0])
            out += "\n\n" if top - previous[1] > OCR_PARAGRAPH_GAP * height else "\n"
        out += text
        previous = (top, bottom)
    return out


@dataclass(frozen=True)
class OcrResult:
    """Text an OCR job found, tagged with the generation it started in"""

    generation: int
    text: str


class OcrJob:
    """The OCR jobs of the daemon: one running, and the newest image waiting

    A new image, stop, exit and newer text bump the generation, so a result
    that comes back afterwards is dropped instead of cutting into newer input.
    """

    def __init__(self):
        self.generation = 0
        self.thread: threading.Thread | None = None
        # (generation, target, args) of the image read once the running job ends
        self.pending: tuple | None = None
        self._lock = threading.Lock()

    def busy(self) -> bool:
        """Whether a job is running or waiting"""
        with self._lock:
            return self.thread is not None or self.pending is not None

    def submit(self, target, *args) -> None:
        """Run target(generation, *args) now, or once the running job ends

        The running job's result becomes outdated and an image still waiting
        is replaced, so the newest image always wins.
        """
        with self._lock:
            self.generation += 1
            job = (self.generation, target, args)
            if self.thread is None:
                self._start(job)
            else:
                self.pending = job

    def cancel(self) -> None:
        """Make the running job's result outdated and drop the waiting one"""
        with self._lock:
            self.generation += 1
            self.pending = None

    def is_current(self, result: OcrResult) -> bool:
        """Whether nothing newer came since the job of result started"""
        return result.generation == self.generation

    def _start(self, job: tuple) -> None:
        """Start a job in a thread; called with the lock held"""
        thread = threading.Thread(target=self._run, args=(job,), daemon=True)
        self.thread = thread
        try:
            thread.start()
        except RuntimeError:
            self.thread = None
            raise

    def _run(self, job: tuple) -> None:
        """Run a job, then the one waiting, if any"""
        generation, target, args = job
        try:
            target(generation, *args)
        except Exception as e:
            print(f"Error reading image: {e}")
        finally:
            with self._lock:
                job, self.pending = self.pending, None
                self.thread = None
                if job is not None:
                    try:
                        self._start(job)
                    except RuntimeError as e:
                        print(f"Dropped image: {e}")


def parse_rss_mb(status: str) -> float | None:
    """Return VmRSS in MB from a /proc/<pid>/status text"""
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) / 1024
    return None


def get_rss_mb() -> float | None:
    """Return this process's resident memory in MB, None if unknown"""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            return parse_rss_mb(f.read())
    except OSError:
        return None


def over_memory_limit(rss_mb: float | None, limit_mb: int) -> bool:
    """Whether rss is known and above a limit; a limit of 0 disables it"""
    return limit_mb > 0 and rss_mb is not None and rss_mb > limit_mb


def restart_argv(argv: list[str], language: str, voice: str, speed: float) -> list[str]:
    """Return argv with the current language, voice and speed, for a restart"""
    options = {"--language", "-l", "--voice", "-v", "--speed", "-s"}
    kept = []
    skip_value = False
    for arg in argv:
        if skip_value:
            skip_value = False
        elif arg in options:
            skip_value = True
        elif arg.split("=", 1)[0] not in options:
            kept.append(arg)
    return [*kept, "--language", language, "--voice", voice, "--speed", str(speed)]


_malloc_trim = None


def release_memory() -> None:
    """Give freed memory back to the OS (glibc only, no-op elsewhere)"""
    global _malloc_trim
    gc.collect()
    if platform.system() != "Linux":
        return
    if _malloc_trim is None:
        try:
            _malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim
        except (OSError, AttributeError):
            # Not glibc (e.g. musl)
            _malloc_trim = False
    if _malloc_trim:
        _malloc_trim(0)


def get_voices() -> list[str]:
    """Return the available voices"""
    return [
        "af_alloy",
        "af_aoede",
        "af_bella",
        "af_heart",
        "af_jessica",
        "af_kore",
        "af_nicole",
        "af_nova",
        "af_river",
        "af_sarah",
        "af_sky",
        "am_adam",
        "am_echo",
        "am_eric",
        "am_fenrir",
        "am_liam",
        "am_michael",
        "am_onyx",
        "am_puck",
        "am_santa",
        "bf_alice",
        "bf_emma",
        "bf_isabella",
        "bf_lily",
        "bm_daniel",
        "bm_fable",
        "bm_george",
        "bm_lewis",
        "ef_dora",
        "em_alex",
        "em_santa",
        "ff_siwis",
        "hf_alpha",
        "hf_beta",
        "hm_omega",
        "hm_psi",
        "if_sara",
        "im_nicola",
        "jf_alpha",
        "jf_gongitsune",
        "jf_nezumi",
        "jf_tebukuro",
        "jm_kumo",
        "pf_dora",
        "pm_alex",
        "pm_santa",
        "zf_xiaobei",
        "zf_xiaoni",
        "zf_xiaoxiao",
        "zf_xiaoyi",
        "zm_yunjian",
        "zm_yunxi",
        "zm_yunxia",
        "zm_yunyang",
    ]


def get_default_voice(language: str, default: str) -> str:
    """Return default if it suits the language, else the language's first voice"""
    if default.startswith(language):
        return default
    return next(voice for voice in get_voices() if voice.startswith(language))


def display_themes() -> None:
    """Display available gui themes"""
    table = Table(title="Available Themes", box=box.ROUNDED)
    table.add_column("--theme", style="cyan")
    table.add_column("Theme", style="green")

    table.add_row("evening (or 1-4)", "Evening, dark (default)")
    table.add_row("morning (or 5-7)", "Morning, light")
    table.add_row("system", "Match the system")

    console.print(table)


def get_nltk_language_map() -> dict[str, str]:
    """Return available languages in nltk"""
    return {
        "a": "english",
        "b": "english",
        "e": "spanish",
        "f": "french",
        "i": "italian",
        "p": "portuguese",
    }


def get_nltk_language(language_code: str) -> str:
    return next(
        (
            lang
            for code, lang in get_nltk_language_map().items()
            if code == language_code
        ),
        "english",
    )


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


def split_by_words(chunk: str, max_len: int) -> list[str]:
    """Split a chunk into smaller chunks by words, ensuring each is <= max_len"""

    if len(chunk) <= max_len:
        return [chunk]

    chunks = []
    current_chunk = ""

    words = chunk.split(" ")
    for word in words:
        if len(current_chunk) + len(word) + (1 if current_chunk else 0) > max_len:
            if current_chunk:
                chunks.append(current_chunk)
            # If word itself is too long
            while len(word) > max_len:
                chunks.append(word[:max_len])
                word = word[max_len:]
            current_chunk = word
        else:
            current_chunk += (" " if current_chunk else "") + word
    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def split_long_sentence(sentence: str, max_len=350, min_len=50) -> list[str]:
    """Split a sentence into chunks of <= max_len"""
    if len(sentence) <= max_len:
        return [sentence]

    chunks = []

    # Split by newline
    chunk = sentence
    if len(chunk) <= max_len:
        chunks.append(chunk)
    else:
        # Split after "[,;]\s" or a CJK comma
        split_points = [m.end() for m in re.finditer(r"[,;]\s|[、，；]", chunk)]
        if split_points:
            last_pos = 0
            for next_pos in split_points:
                segment = chunk[last_pos:next_pos]
                if len(segment) > max_len:
                    # For too long segments
                    chunks.extend(split_by_words(segment, max_len))
                elif len(segment) < min_len and last_pos > 0:
                    # Merge short segment with previous chunk
                    chunks[-1] += segment
                else:
                    chunks.append(segment)
                last_pos = next_pos
            # Handle remaining text
            if last_pos < len(chunk):
                chunks.extend(split_by_words(chunk[last_pos:], max_len))
        else:
            chunks.extend(split_by_words(chunk, max_len))

    for i, chunk in enumerate(chunks):
        if len(chunk) > max_len:
            chunks[i : i + 1] = split_by_words(chunk, max_len)
    return [chunk for chunk in chunks if chunk]


# Sentence ends that nltk's punkt models don't know (Japanese, Mandarin, Hindi).
NON_LATIN_SENTENCE_END = re.compile(r"(?<=[。！？।॥])")

# Max sentence length in characters. Text without spaces (Japanese, Mandarin)
# packs several phonemes into each character, and Kokoro drops whatever goes
# past 510 phonemes, so it gets a smaller limit.
MAX_SENTENCE_LEN = 350
MAX_SENTENCE_LEN_NO_SPACES = 100


@dataclass(frozen=True)
class ChunkInfo:
    """What the player knows of an audio chunk besides its sentence"""

    # Chunk number within its sentence
    part: int
    # (word, start, end) in seconds from the chunk's start
    words: list
    duration: float
    speed: float
    # The generation that made it (see TTSPlayer.regenerate)
    generation: int = 0
    # The voice that read it
    voice: str = ""
    # Its first word's index in the sentence's spoken words, and its word count
    first_word: int = 0
    word_count: int = 0


def chunk_words(
    graphemes: str, tokens, duration: float, offset: float = 0.0
) -> list[tuple[str, float, float]]:
    """Each spoken word of a chunk with its start and end in seconds

    Kokoro times English tokens (start_ts, end_ts); offset is the silence
    trimmed from the chunk's start. Without timing (other languages) the times
    are shared out by characters over the chunk's duration.
    """
    words: list[tuple[str, float, float]] = []
    timed = 0
    text = ""
    start = end = None
    for token in tokens or []:
        token_start = getattr(token, "start_ts", None)
        token_end = getattr(token, "end_ts", None)
        if token_start is not None and token_end is not None:
            timed += 1
            if start is None:
                start = token_start
            end = token_end
        text += token.text
        if token.whitespace and text.strip():
            words.append((text, start, end))
            text, start, end = "", None, None
    if text.strip():
        words.append((text, start, end))
    if words and timed * 2 >= len(tokens):
        out = []
        last = 0.0
        for word, start, end in words:
            # An untimed token starts where the last timed one ended
            start = last if start is None else min(duration, max(0.0, start - offset))
            end = start if end is None else min(duration, max(start, end - offset))
            out.append((word.strip(), float(start), float(end)))
            last = end
        return out
    parts = graphemes.split()
    total = sum(len(part) + 1 for part in parts)
    out = []
    at = 0
    for part in parts:
        start = duration * at / total
        at += len(part) + 1
        out.append((part, start, duration * at / total))
    return out


# Punctuation that ends a sentence somewhere in a paragraph
SENTENCE_PUNCTUATION = re.compile(r"[.!?…。！？।॥]")
# A word broken over two lines with a hyphen, e.g. "my-\nself"
HYPHEN_BREAK = re.compile(r"(?<=\w)-[ \t]*\r?\n[ \t]*(?=\w)")
HYPHEN_END = re.compile(r"\w-[ \t]*\r?\n$")
PARAGRAPH_BREAK = re.compile(r"\r?\n[ \t]*\r?\n")
# In a block without sentence punctuation, lines read like list items when
# most have at most LIST_WORDS words, or when most start like an item
# (capital, bullet or number) and are shorter than LIST_SHARE of the widest
LIST_WORDS = 3
LIST_SHARE = 0.6
LIST_START = re.compile(r"[-*•·–—\d]|[^\W\d_]", re.UNICODE)
# A paragraph's first line this much shorter than the widest is a heading
HEADING_SHARE = 0.6
# Lines ending like this carry on
CONTINUES = (",", "-", "–", "—", "(", ":", ";")


def is_list_block(lines: list[str]) -> bool:
    """Whether a paragraph's lines are list items rather than wrapped prose"""
    if len(lines) < 2 or SENTENCE_PUNCTUATION.search("".join(lines)):
        return False
    lines = [line.strip() for line in lines]
    most = len(lines) // 2 + 1
    if sum(len(line.split()) <= LIST_WORDS for line in lines) >= most:
        return True
    widest = max(len(line) for line in lines)
    starts = sum(
        LIST_START.match(line) is not None and not line[0].islower() for line in lines
    )
    short = sum(len(line) < LIST_SHARE * widest for line in lines)
    return starts >= most and short >= most


def is_heading(lines: list[str]) -> bool:
    """Whether a paragraph's first line is a short title over its text"""
    if len(lines) < 2:
        return False
    first, after = lines[0].strip(), lines[1].strip()
    widest = max(len(line.strip()) for line in lines)
    return (
        len(first) < HEADING_SHARE * widest
        and not first.endswith(CONTINUES)
        and SENTENCE_PUNCTUATION.search(first) is None
        and after[:1].isupper()
    )


def paragraph_blocks(text: str) -> list[str]:
    """Split text at blank lines only"""
    return [block.strip() for block in PARAGRAPH_BREAK.split(text) if block.strip()]


def line_blocks(text: str) -> list[str]:
    """Split text where its line breaks end sentences, keeping the text as it is

    Blank lines always do. Single line breaks are wrapped prose and joined,
    except in list-like paragraphs (mostly short lines, no sentence
    punctuation) and after a paragraph's heading line.
    """
    blocks = []
    for paragraph in PARAGRAPH_BREAK.split(text):
        lines = paragraph.splitlines(keepends=True)
        # Hyphenated breaks are joined first, so they never split a block
        joined: list[str] = []
        for line in lines:
            if (
                joined
                and HYPHEN_END.search(joined[-1])
                and line.lstrip(" \t")[:1].isalnum()
            ):
                joined[-1] += line
            else:
                joined.append(line)
        joined = [line for line in joined if line.strip()]
        if is_list_block(joined):
            blocks.extend(joined)
        elif is_heading(joined):
            blocks.append(joined[0])
            blocks.append("".join(joined[1:]))
        else:
            blocks.append("".join(joined))
    return [block.strip() for block in blocks if block.strip()]


def spoken_text(sentence: str) -> str:
    """A sentence as it is spoken: hyphenated line breaks joined, one line"""
    # The hyphen is kept: "well-known" must stay so, and "my-self" reads fine
    return " ".join(HYPHEN_BREAK.sub("-", sentence).split())


def split_text_to_sentences(text: str, language: str, lines: bool = True) -> list[str]:
    """Tokenize text into sentences, which are found in text as they are

    With lines False, single line breaks never end a sentence (subtitles).
    """
    # Imported here, so the client doesn't load nltk
    from nltk import sent_tokenize

    sentences = [
        part.strip()
        for block in (line_blocks(text) if lines else paragraph_blocks(text))
        for sentence in sent_tokenize(block, language=language)
        for part in NON_LATIN_SENTENCE_END.split(sentence)
        if part.strip()
    ]

    new_sentences = []
    for sentence in sentences:
        max_len = MAX_SENTENCE_LEN if " " in sentence else MAX_SENTENCE_LEN_NO_SPACES
        if len(sentence) > max_len:
            new_sentences.extend(split_long_sentence(sentence, max_len=max_len))
        else:
            new_sentences.extend([sentence])

    return new_sentences


@dataclass
class SRTEntry:
    """Represents a single SRT subtitle entry"""

    index: int
    start_time: float  # in seconds
    end_time: float  # in seconds
    text: str


def parse_srt_timestamp(timestamp: str) -> float:
    """Parse SRT timestamp format (HH:MM:SS,mmm) to seconds"""
    # Replace comma with dot for milliseconds
    timestamp = timestamp.replace(",", ".")
    parts = timestamp.split(":")
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds_ms = float(parts[2])

    return hours * 3600 + minutes * 60 + seconds_ms


def parse_srt_file(file_path: str) -> list[SRTEntry]:
    """Parse an SRT subtitle file and return a list of SRTEntry objects"""
    entries = []

    with open(file_path, encoding="utf-8-sig") as f:
        content = f.read().strip()

    # Split by double newlines to separate entries
    blocks = re.split(r"\n\s*\n", content)

    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue

        try:
            # Parse index
            index = int(lines[0])

            # Parse timestamp line
            timestamp_line = lines[1]
            timestamp_match = re.match(
                r"(\d+:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d+:\d{2}:\d{2}[,.]\d{3})",
                timestamp_line,
            )
            if not timestamp_match:
                continue

            start_time = parse_srt_timestamp(timestamp_match.group(1))
            end_time = parse_srt_timestamp(timestamp_match.group(2))
            if end_time < start_time:
                console.print(
                    f"[yellow]Skipping SRT entry {index}: it ends before it starts[/]"
                )
                continue

            # Join text lines (in case subtitle spans multiple lines)
            text = "\n".join(lines[2:]).strip()

            entries.append(SRTEntry(index, start_time, end_time, text))

        except (ValueError, IndexError):
            # Skip malformed entries
            continue

    return entries
