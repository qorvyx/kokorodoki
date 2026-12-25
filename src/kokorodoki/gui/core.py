"""GUI logic that needs no Qt: themes, sentence offsets, progress, shortcuts, voices

Kept free of Qt and of heavy imports so it can be unit-tested and imported by the
command line (--themes) without loading the GUI toolkit.
"""

import math
import os
import re
from bisect import bisect_right
from dataclasses import dataclass

from kokorodoki.config import IMAGE_EXTENSIONS
from kokorodoki.ocr import is_oom_text

# Colour tokens per theme (see the design notes). All solid hex values, so Qt
# never has to blend them; "map-read" is accent mixed 45% into line.
THEMES: dict[str, dict[str, str]] = {
    "evening": {
        "ground": "#15201E",
        "surface": "#1B2826",
        "raised": "#233431",
        "line": "#2E423E",
        "ink": "#E4ECE8",
        "muted": "#93A6A0",
        "read": "#7F938D",
        "accent": "#B7A8FF",
        "accent-hover": "#C9BEFF",
        "on-accent": "#17142E",
        "band": "#3A4251",
        "danger": "#FF9C8F",
        "danger-bg": "#3A2624",
        "warn": "#F2C46D",
        "warn-bg": "#36301F",
        "ok": "#86D3A5",
        "scrim": "#9E080E0D",
        "pill": "#E4ECE8",
        "on-pill": "#1B2826",
    },
    "morning": {
        "ground": "#E9EEEB",
        "surface": "#FAFBFA",
        "raised": "#FFFFFF",
        "line": "#D3DCD7",
        "ink": "#17221E",
        "muted": "#5A6B65",
        "read": "#6E7E78",
        "accent": "#5B4BD6",
        "accent-hover": "#4C3CC4",
        "on-accent": "#FFFFFF",
        "band": "#E4E1F7",
        "danger": "#B3261E",
        "danger-bg": "#FBE9E7",
        "warn": "#8A5A00",
        "warn-bg": "#FCF3DF",
        "ok": "#1E7A4C",
        "scrim": "#5217221E",
        "pill": "#17221E",
        "on-pill": "#FAFBFA",
    },
}
DEFAULT_THEME = "evening"
# Choices offered in Settings, in order; "system" follows the desktop
THEME_CHOICES = {
    "evening": "Evening",
    "morning": "Morning",
    "system": "Match the system",
}
# Letter avatars cycle through these (background, text)
AVATAR_COLOURS = [
    ("accent", "on-accent"),
    ("#7FC4B4", "#102320"),
    ("#E8C27A", "#2A1E08"),
]

# Reading text sizes in px, as offered in Settings
TEXT_SIZES = {"small": 16, "medium": 19, "large": 22, "larger": 26}
DEFAULT_TEXT_SIZE = "medium"

# Bundled fonts come first; the rest are common system fonts per platform
READING_FONTS = [
    "Literata",
    "Noto Serif",
    "Georgia",
    "DejaVu Serif",
    "Liberation Serif",
]
UI_FONTS = [
    "Atkinson Hyperlegible Next",
    "Atkinson Hyperlegible",
    "Inter",
    "Segoe UI",
    "Cantarell",
    "Noto Sans",
    "DejaVu Sans",
]

# Rough Kokoro speaking rate at 1×, used for "about N min left" until the
# real rate is learned from playback (SpeakingRate)
CHARS_PER_SECOND = 15.0
# SpeakingRate trusts its estimate after this many characters were timed
RATE_MIN_CHARS = 300
# How much each timed sentence moves the estimate, weighted by its length
RATE_SMOOTHING = 0.25
# Timed sentences outside these rates at 1× are dropped (waits, skips)
RATE_LIMITS = (4.0, 40.0)
# A miss in sentence_spans moves the next search this close to where it expected
# the sentence to end, so later sentences are still found
MISS_SLACK = 64
# The progress bar under the text, as offered in Settings: a media player's
# time bar, or one segment per sentence
MAP_MODES = {"time": "Time bar", "sentences": "Sentence segments"}
DEFAULT_MAP_MODE = "time"
# Above this many sentences the sentence map shows groups of sentences
MAX_MAP_SEGMENTS = 300


@dataclass(frozen=True)
class Engine:
    """A speech engine the voice sheet can offer"""

    id: str
    name: str
    description: str
    # Engines that can copy a voice get "Your voices" and "Add a voice"
    can_clone: bool = False
    # Where it runs when it isn't the one loaded ("" when it depends)
    device: str = ""


# The one list of engines; the voice sheet and About read it
ENGINES = [
    Engine("kokoro", "Kokoro", "Most natural voices, 9 languages"),
    Engine("paradee", "Paradee", "Tiny and fast, 5 languages", device="CPU"),
    Engine("pocket", "Pocket TTS", "Expressive voices, 7 languages", True),
]
# Hugging Face repos each engine downloads, to tell whether it ever ran here
ENGINE_REPOS = {
    "kokoro": ("hexgrad/Kokoro-82M",),
    "paradee": ("sahilmahendrakar/Paradee-8M-v1.3",),
    "pocket": ("kyutai/pocket-tts", "kyutai/pocket-tts-without-voice-cloning"),
}
SPEED_TIP = "Speed ([ and ])"
STRETCH_TIP = "Speed ([ and ]). Stretched; may sound a little less natural above 1.5×"
# What "Add a voice" asks the user to agree to, word for word from the design
CONSENT_TEXT = (
    "I am this person, or I have their clear permission to copy their voice. "
    "I will not use it to pretend to be someone, or to make recordings that look "
    "real. (Kyutai's terms for Pocket TTS forbid cloning without consent.)"
)
# A recording must be this long; it stops by itself at the most
RECORD_MIN_SECONDS = 10
RECORD_MAX_SECONDS = 30
# Read aloud while recording; Pocket's languages, English for the rest
READ_ALOUD = {
    "a": (
        "The morning train was late again, so I walked along the river instead. "
        "The water was calm, a few boats were tied up by the bridge, and somebody "
        "was playing a guitar on a bench. I stopped to listen for a while, then "
        "bought a coffee and read the news until the next train came."
    ),
    "f": (
        "Le train du matin avait encore du retard, alors j'ai marché le long de la "
        "rivière. L'eau était calme, quelques bateaux étaient amarrés près du pont, "
        "et quelqu'un jouait de la guitare sur un banc. Je me suis arrêté pour "
        "écouter, puis j'ai pris un café en attendant le train suivant."
    ),
    "e": (
        "El tren de la mañana volvió a llegar tarde, así que caminé junto al río. "
        "El agua estaba tranquila, había algunas barcas atadas cerca del puente y "
        "alguien tocaba la guitarra en un banco. Me quedé escuchando un rato y "
        "luego tomé un café mientras esperaba el siguiente tren."
    ),
    "de": (
        "Der Zug am Morgen hatte wieder Verspätung, also bin ich am Fluss entlang "
        "gegangen. Das Wasser war ruhig, ein paar Boote lagen an der Brücke, und "
        "jemand spielte auf einer Bank Gitarre. Ich blieb eine Weile stehen und "
        "trank dann einen Kaffee, bis der nächste Zug kam."
    ),
    "i": (
        "Il treno del mattino era di nuovo in ritardo, così ho camminato lungo il "
        "fiume. L'acqua era calma, alcune barche erano legate vicino al ponte e "
        "qualcuno suonava la chitarra su una panchina. Mi sono fermato ad "
        "ascoltare, poi ho preso un caffè aspettando il treno successivo."
    ),
    "p": (
        "O comboio da manhã voltou a atrasar, por isso caminhei ao longo do rio. "
        "A água estava calma, alguns barcos estavam presos perto da ponte e alguém "
        "tocava guitarra num banco. Parei para ouvir um pouco e depois tomei um "
        "café enquanto esperava pelo comboio seguinte."
    ),
    "nl": (
        "De ochtendtrein was weer te laat, dus ik liep langs de rivier. Het water "
        "was rustig, er lagen een paar boten bij de brug en iemand speelde gitaar "
        "op een bankje. Ik bleef even luisteren en dronk daarna een koffie tot de "
        "volgende trein kwam."
    ),
}
# A new voice says this once it is made, and the play button says it again
SAMPLE_TEXT = {
    "a": "Hello, this is how I sound now. Shall we read something together?",
    "b": "Hello, this is how I sound now. Shall we read something together?",
    "f": "Bonjour, voici ma nouvelle voix. On lit quelque chose ensemble ?",
    "e": "Hola, así suena mi nueva voz. ¿Leemos algo juntos?",
    "de": "Hallo, so klingt meine neue Stimme. Wollen wir etwas zusammen lesen?",
    "i": "Ciao, questa è la mia nuova voce. Leggiamo qualcosa insieme?",
    "p": "Olá, esta é a minha nova voz. Vamos ler alguma coisa juntos?",
    "nl": "Hallo, zo klinkt mijn nieuwe stem. Zullen we samen iets lezen?",
}


def read_aloud_text(language: str) -> str:
    """The passage to read while recording, English when the language has none"""
    if language == "b":
        language = "a"
    return READ_ALOUD.get(language, READ_ALOUD["a"])


def sample_text(language: str) -> str:
    return SAMPLE_TEXT.get(language, SAMPLE_TEXT["a"])


def engine_note(
    engine_id: str, installed: bool, downloaded: bool, download: str
) -> tuple[str, str]:
    """The second line of an engine row and its tooltip: not installed, or the first download"""
    if not installed:
        # Imported here: the registry only when the sheet is shown
        from kokorodoki.engines import install_commands

        source, tool = install_commands(engine_id)
        return (
            "Not installed",
            f"Install it, then restart:\n{source}  (source checkout)\n{tool}",
        )
    if not downloaded and download:
        return f"Downloads {download} the first time", ""
    return "", ""


def engine_badges(engine: Engine, current: bool, device: str) -> list[str]:
    """Badges of an engine row: where it runs, and whether it copies voices"""
    where = (device or "…") if current else engine.device
    badges = [where] if where else []
    if engine.can_clone:
        badges.append("Copies a voice")
    return badges


def start_settings(
    saved: dict[str, str],
    engine_id: str,
    language: str,
    voice: str,
    chosen: frozenset[str] | set[str] = frozenset(),
    installed=None,
) -> tuple[str, str, str]:
    """(engine, language, voice) to start the GUI with: the command line, then the saved ones

    saved holds "engine", "language/<engine>" and "voice/<engine>". A saved
    engine that isn't installed (or unknown) gives Kokoro; a saved language
    or voice the engine can't use gives its default.
    """
    from kokorodoki.config import DEFAULT_ENGINE
    from kokorodoki.engines import ENGINES as REGISTRY
    from kokorodoki.engines import default_voice, is_installed, voice_language

    installed = installed or is_installed
    if not ({"engine", "voice"} & set(chosen)):
        wanted = saved.get("engine") or engine_id
        if wanted not in REGISTRY or not installed(wanted):
            wanted = DEFAULT_ENGINE
        if "language" in chosen and language not in REGISTRY[wanted].languages:
            # A language asked for on the command line beats the saved engine
            wanted = engine_id
        if wanted != engine_id:
            engine_id = wanted
            voice = ""
    if not ({"language", "voice"} & set(chosen)):
        language = saved.get(f"language/{engine_id}") or language
    if "voice" not in chosen:
        voice = saved.get(f"voice/{engine_id}") or voice
    info = REGISTRY[engine_id]
    if language not in info.languages:
        language = info.languages[0]
    if voice_language(engine_id, voice, language) != language:
        voice = default_voice(engine_id, language) or ""
    return engine_id, language, voice


def engine_settings(
    saved: dict[str, str], engine_id: str, language: str
) -> tuple[str, str | None]:
    """The language and voice to switch an engine to: its saved ones, else the current language"""
    from kokorodoki.engines import ENGINES as REGISTRY
    from kokorodoki.engines import default_voice, voice_language

    info = REGISTRY[engine_id]
    wanted = saved.get(f"language/{engine_id}") or language
    if wanted not in info.languages:
        wanted = language if language in info.languages else info.languages[0]
    voice = saved.get(f"voice/{engine_id}")
    if not voice or voice_language(engine_id, voice, wanted) != wanted:
        voice = default_voice(engine_id, wanted)
    return wanted, voice


def parse_theme(value: str | int | None) -> str | None:
    """Return the theme for a --theme value (1-7 or a name), None if unknown"""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text.isdigit():
        number = int(text)
        # Old numbers keep working: 1-4 were dark themes, 5-7 light ones
        if 1 <= number <= 4:
            return "evening"
        if 5 <= number <= 7:
            return "morning"
        return None
    return text if text in THEME_CHOICES else None


def resolve_theme(choice: str, system_dark: bool | None) -> str:
    """Return the theme to draw for a choice; "system" follows the desktop"""
    if choice == "system":
        if system_dark is None:
            return DEFAULT_THEME
        return "evening" if system_dark else "morning"
    return choice if choice in THEMES else DEFAULT_THEME


def other_theme(theme: str) -> str:
    """The theme Ctrl+Shift+L switches to"""
    return "morning" if theme == "evening" else "evening"


def mix(colour: str, other: str, amount: float) -> str:
    """Mix amount (0-1) of colour into other, as a solid hex colour"""
    a = [int(colour[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(other[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(
        f"{round(x * amount + y * (1 - amount)):02X}" for x, y in zip(a, b, strict=True)
    )


def pick_font(available: list[str] | tuple[str, ...], preferred: list[str]) -> str:
    """Return the first preferred font family that is installed, else the last one"""
    installed = {family.lower(): family for family in available}
    for family in preferred:
        if family.lower() in installed:
            return installed[family.lower()]
    return preferred[-1]


def has_text(text: str) -> bool:
    """Whether the reading pane holds something to read"""
    return bool(text.strip())


def is_image_file(path: str) -> bool:
    """Whether a path looks like an image to OCR"""
    return os.path.splitext(path.lower())[1] in IMAGE_EXTENSIONS


def is_subtitle_file(path: str) -> bool:
    """Whether a path is an .srt file, whose text is read without timestamps"""
    return path.lower().endswith(".srt")


def format_speed(speed: float) -> str:
    """Format a speed for the gui, e.g. 1.2×"""
    return f"{round(speed, 2):g}×"


def reading_padding(width: int, measure: int, minimum: int) -> int:
    """Return the side padding that keeps the reading text near its measure"""
    return max(minimum, (width - measure) // 2)


def _loose_find(
    text: str, sentence: str, start: int, end: int
) -> tuple[int, int] | None:
    """Find sentence in text[start:end] where any run of spaces may differ"""
    words = sentence.split()
    if not words:
        return None
    first = text.find(words[0], start, end)
    while first != -1:
        pos = first + len(words[0])
        for word in words[1:]:
            # Only whitespace may sit between two words
            gap = pos
            while gap < end and text[gap].isspace():
                gap += 1
            if gap == pos or not text.startswith(word, gap):
                break
            pos = gap + len(word)
        else:
            return first, pos
        first = text.find(words[0], first + 1, end)
    return None


def sentence_spans(text: str, sentences: list[str]) -> list[tuple[int, int] | None]:
    """Return each sentence's (start, end) offsets in text, None where not found

    Sentences come from split_text_to_sentences, in order, so each search starts
    where the last one ended and only looks a bounded distance ahead: the whole
    text is walked about once however many sentences there are.
    """
    spans: list[tuple[int, int] | None] = []
    size = len(text)
    pos = 0
    for sentence in sentences:
        # Whitespace the splitter dropped between sentences can be any length
        while pos < size and text[pos].isspace():
            pos += 1
        end = min(size, pos + 2 * len(sentence) + 256)
        start = text.find(sentence, pos, end)
        if start != -1:
            span = (start, start + len(sentence))
        else:
            span = _loose_find(text, sentence, pos, end)
        spans.append(span)
        if span is not None:
            pos = span[1]
        else:
            # Changed by the splitter (e.g. quotes): carry on near where it
            # should have ended, so one miss doesn't lose the rest
            pos = min(size, pos + max(0, len(sentence) - MISS_SLACK))
    return spans


def span_starts(spans: list[tuple[int, int] | None]) -> list[int]:
    """Start offset per sentence for sentence_at; a missing span takes the last start"""
    starts = []
    last = 0
    for span in spans:
        if span is not None:
            last = span[0]
        starts.append(last)
    return starts


def sentence_at(starts: list[int], position: int) -> int | None:
    """Index of the sentence a character position falls in, None before the first"""
    index = bisect_right(starts, position) - 1
    return index if index >= 0 else None


# A word as shown, one broken over two lines with a hyphen counted whole
WORD = re.compile(r"(?:\S*\w-[ \t]*\r?\n[ \t]*)*\S+")
# Display words a spoken word may skip ahead to when they don't line up
WORD_LOOKAHEAD = 4


def word_spans(
    text: str, start: int = 0, end: int | None = None
) -> list[tuple[int, int]]:
    """(start, end) of each word of text[start:end]"""
    end = len(text) if end is None else end
    return [match.span() for match in WORD.finditer(text, start, end)]


def word_at(spans: list[tuple[int, int]], position: int) -> int | None:
    """Index of the word a character position falls in, None between words"""
    index = bisect_right([span[0] for span in spans], position) - 1
    if index >= 0 and position < spans[index][1]:
        return index
    return None


def word_key(word: str) -> str:
    """A word reduced to its letters and digits, to compare shown and spoken words"""
    return "".join(ch for ch in word.lower() if ch.isalnum())


def align_words(shown: list[str], spoken: list[str], start: int = 0) -> list[int]:
    """Index in shown of each spoken word, matching from start in order

    The speech engine may split or spell words differently, so a spoken word
    that doesn't match the next shown one looks a few words ahead, else takes
    the next one.
    """
    keys = [word_key(word) for word in shown]
    out = []
    pos = start
    for word in spoken:
        if not keys:
            break
        if pos >= len(keys):
            out.append(len(keys) - 1)
            continue
        key = word_key(word)
        if not key:
            # Punctuation read as a pause: stays on the word before it
            out.append(max(start, pos - 1))
            continue
        for ahead in range(pos, min(len(keys), pos + WORD_LOOKAHEAD)):
            shown_key = keys[ahead]
            if shown_key and (shown_key.startswith(key) or key.startswith(shown_key)):
                pos = ahead
                break
        out.append(pos)
        pos += 1
    return out


def timed_word(times: list[tuple[float, float]], seconds: float) -> int | None:
    """Index of the word being spoken at seconds into a chunk, None before the first"""
    index = bisect_right([start for start, _ in times], seconds) - 1
    return index if index >= 0 else None


def sentence_weights(
    lengths: list[int],
    durations: dict[int, float],
    rate: float = CHARS_PER_SECOND,
    equal: bool = False,
) -> list[float]:
    """Each sentence's share of the sentence map: its time at 1×, or 1 each if equal

    durations holds the seconds at 1× of sentences already made; the others
    are estimated from their length at rate characters per second.
    """
    if equal:
        return [1.0] * len(lengths)
    return [
        durations.get(index, length / max(rate, 0.1))
        for index, length in enumerate(lengths)
    ]


class SentenceTimes:
    """The seconds at 1× of the chunks heard, by sentence and part, for the time bar

    Each sentence keeps the chunks of its latest reading only: a new session
    or generation drops its parts from the first one it makes again, so
    chunks made by another engine, speed or chunking never add up. A sentence
    not heard to its end counts its timed chunks plus an estimate of the rest.
    """

    def __init__(self):
        self.parts: dict[int, dict[int, float]] = {}
        # (session, generation) that last timed each sentence
        self.runs: dict[int, tuple[int, int]] = {}
        # Spoken words of each sentence covered by its timed chunks
        self.ends: dict[int, int] = {}
        # Sentences heard to their end
        self.whole: set[int] = set()
        # Sentences whose chunks covered every spoken word, and those of them
        # already counted by the speaking rate
        self.complete: set[int] = set()
        self.counted: set[int] = set()
        # Bumped on every change, so the layout knows when to redo the weights
        self.version = 0

    def reset(self) -> None:
        """Forget every timing (another text, split or engine)"""
        self.__init__()

    def add(
        self,
        index: int,
        part: int,
        seconds: float,
        run: tuple[int, int],
        end_word: int = 0,
        words: int = 0,
    ) -> None:
        """Time a chunk of sentence index; words is the sentence's spoken word count"""
        times = self.parts.setdefault(index, {})
        if run > self.runs.get(index, (-1, -1)):
            for old in [old for old in times if old >= part]:
                del times[old]
            self.runs[index] = run
            self.whole.discard(index)
            self.complete.discard(index)
            self.counted.discard(index)
            self.ends[index] = 0
        times[part] = seconds
        end = max(self.ends.get(index, 0), end_word)
        self.ends[index] = end
        if words and end >= words:
            self.whole.add(index)
            self.complete.add(index)
        self.version += 1

    def heard(self, index: int) -> float | None:
        """Seconds at 1× of sentence index if all its chunks were timed, once per reading"""
        if index not in self.complete or index in self.counted:
            return None
        self.counted.add(index)
        return sum(self.parts[index].values())

    def finish(self, index: int) -> None:
        """Mark sentence index as heard to its end"""
        if index in self.parts and index not in self.whole:
            self.whole.add(index)
            self.version += 1

    def durations(
        self, lengths: list[int], words: list[int], rate: float
    ) -> dict[int, float]:
        """Seconds at 1× of each timed sentence; lengths and words are per sentence"""
        result = {}
        for index, times in self.parts.items():
            timed = sum(times.values())
            if index in self.whole or index >= len(lengths):
                result[index] = timed
                continue
            estimate = lengths[index] / max(rate, 0.1)
            total = words[index] if index < len(words) else 0
            share = min(1.0, self.ends.get(index, 0) / total) if total else 0.0
            if share > 0:
                result[index] = timed + estimate * (1 - share)
            else:
                result[index] = max(timed, estimate)
        return result


def format_clock(seconds: float) -> str:
    """A time as a media player shows it: 00:05, or 1:02:03 past an hour"""
    total = max(0, round(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def time_at(weights: list[float], index: int, within: float = 0.0) -> float:
    """Seconds from the start to within seconds into sentence index"""
    if not weights:
        return 0.0
    index = max(0, min(index, len(weights) - 1))
    return sum(weights[:index]) + max(0.0, min(within, weights[index]))


def seek_point(weights: list[float], seconds: float) -> tuple[int, float] | None:
    """The sentence at seconds from the start, and how far into it (0 to 1)"""
    if not weights:
        return None
    at = 0.0
    for index, weight in enumerate(weights):
        if seconds < at + weight or index == len(weights) - 1:
            share = (seconds - at) / weight if weight > 0 else 0.0
            return index, max(0.0, min(1.0, share))
        at += weight
    return None


def short_error(error: str, limit: int = 80) -> str:
    """A short, plain reason for an error, without technical detail"""
    text = (error or "").strip()
    lower = text.lower()
    if is_oom_text(lower):
        return "out of memory"
    if "no space left" in lower:
        return "the disk is full"
    if "permission denied" in lower:
        return "permission denied"
    if "no such file" in lower:
        return "the file wasn't found"
    if "codec can't decode" in lower:
        return "it isn't a UTF-8 text file"
    first = text.splitlines()[0] if text else "something went wrong"
    # Drop an exception's prefix such as "RuntimeError: " or "Generation error: "
    first = re.sub(r"^[\w .]*(Error|Exception|error):\s*", "", first) or first
    if len(first) > limit:
        first = first[: limit - 1].rstrip() + "…"
    return first


def format_duration(seconds: float) -> str:
    """Return a rough, friendly duration such as "about 3 min" """
    if seconds < 60:
        return "less than a minute"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"about {minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"about {hours} h {minutes} min" if minutes else f"about {hours} h"


def seconds_left(
    lengths: list[int], index: int, speed: float, rate: float = CHARS_PER_SECOND
) -> float:
    """Estimated seconds to read the sentences from index to the end

    rate is the speaking rate at 1×, in characters per second.
    """
    remaining = sum(lengths[max(0, index) :])
    return remaining / (rate * max(speed, 0.1))


class SpeakingRate:
    """The voice's speaking rate at 1×, learned from the sentences it played"""

    def __init__(self):
        self.learned = CHARS_PER_SECOND
        self.timed_chars = 0

    def add(self, chars: int, seconds: float, speed: float) -> bool:
        """Count a sentence of chars that played for seconds; False if dropped"""
        if chars <= 0 or seconds <= 0 or speed <= 0:
            return False
        sample = chars / seconds / speed
        low, high = RATE_LIMITS
        if not low <= sample <= high:
            return False
        # Long sentences time better than short ones (pauses, chunk gaps)
        weight = min(1.0, RATE_SMOOTHING * chars / 100)
        if self.timed_chars == 0:
            self.learned = sample
        else:
            self.learned += weight * (sample - self.learned)
        self.timed_chars += chars
        return True

    @property
    def rate(self) -> float:
        """Characters per second at 1×; the rough constant until enough was timed"""
        if self.timed_chars < RATE_MIN_CHARS:
            return CHARS_PER_SECOND
        return self.learned


def progress_text(
    index: int | None,
    lengths: list[int],
    speed: float,
    paused: bool = False,
    rate: float = CHARS_PER_SECOND,
) -> tuple[str, str]:
    """Return the progress label as (bold part, rest)

    index is the sentence being read, None when nothing is being read; rate is
    the speaking rate at 1× in characters per second.
    """
    total = len(lengths)
    if total == 0:
        return "", "No text yet"
    if index is None:
        count = f"{total} sentence{'' if total == 1 else 's'}"
        return count, f", {format_duration(seconds_left(lengths, 0, speed, rate))}"
    index = max(0, min(index, total - 1))
    if paused:
        rest = f" of {total}, paused"
    else:
        left = format_duration(seconds_left(lengths, index, speed, rate))
        rest = f" of {total}, {left} left"
    return f"Sentence {index + 1}", rest


@dataclass(frozen=True)
class Segment:
    """One segment of the sentence map: sentences first..last, drawn at x with width"""

    first: int
    last: int
    x: float
    width: float


def map_segments(
    lengths: list[float],
    width: float,
    gap: float = 2.0,
    minimum: float = 3.0,
    max_segments: int = MAX_MAP_SEGMENTS,
) -> list[Segment]:
    """Lay out the sentence map: widths follow sentence weights, groups past max_segments"""
    if not lengths or width <= 0:
        return []
    per_group = math.ceil(len(lengths) / max_segments)
    groups = [
        (first, min(first + per_group, len(lengths)) - 1)
        for first in range(0, len(lengths), per_group)
    ]
    weights = [max(1e-6, sum(lengths[first : last + 1])) for first, last in groups]
    gaps = gap * (len(groups) - 1)
    # Every segment gets at least minimum; the rest is shared by length
    spare = max(0.0, width - gaps - minimum * len(groups))
    total = sum(weights)
    segments = []
    x = 0.0
    for (first, last), weight in zip(groups, weights, strict=True):
        w = minimum + spare * weight / total
        segments.append(Segment(first, last, x, w))
        x += w + gap
    return segments


def segment_at(segments: list[Segment], x: float) -> int | None:
    """First sentence of the segment at x (a click on a gap takes the next one)"""
    for segment in segments:
        if x <= segment.x + segment.width:
            return segment.first
    return segments[-1].first if segments else None


# Keys that work without Ctrl only while the text is not being edited
SINGLE_KEYS = {
    "Space": "play_pause",
    "Left": "back",
    "Right": "next",
    "S": "stop",
    "[": "slower",
    "]": "faster",
    "E": "edit",
    "V": "voice",
    "F": "follow",
}
# Arrow keys stay with widgets that use them
ARROW_WIDGETS = {"slider", "list"}

# Shown in Settings and used for tooltips: (action, label, keys)
SHORTCUTS = [
    ("play_pause", "Play or pause", ("Space",)),
    ("back_next", "Back or next sentence", ("←", "→")),
    ("stop", "Stop", ("S",)),
    ("speed", "Slower or faster", ("[", "]")),
    ("open", "Open a file", ("Ctrl", "O")),
    ("open_image", "Read text from an image", ("Ctrl", "Shift", "O")),
    ("paste", "Paste and replace the text", ("Ctrl", "Shift", "V")),
    ("save", "Save the audio as a WAV file", ("Ctrl", "S")),
    ("edit", "Edit the text, or stop editing", ("E", "/", "Esc")),
    ("voice", "Choose a voice", ("V",)),
    ("follow", "Back to the current sentence", ("F",)),
    ("settings", "Settings", ("Ctrl", ",")),
    ("theme", "Switch between Evening and Morning", ("Ctrl", "Shift", "L")),
    ("quit", "Quit", ("Ctrl", "Q")),
]


def single_key_action(key: str, focus: str) -> str | None:
    """Return the action of an unmodified key, None if it belongs to the focused widget

    focus is "text" while text is being edited (the reading pane when editable,
    a search box), "button" for a focused button (Space presses it), "slider" or
    "list" for widgets that use the arrows, else "other".
    """
    if focus == "text":
        return None
    if key == "Space" and focus == "button":
        return None
    if key in ("Left", "Right") and focus in ARROW_WIDGETS:
        return None
    return SINGLE_KEYS.get(key)


def step_speed(speed: float, step: float, low: float, high: float) -> float:
    """Return speed moved by step, kept in range and on the 0.1 grid"""
    return round(min(high, max(low, speed + step)), 1)


# Kokoro-style ids: language letter, f or m, then the name (af_heart)
KOKORO_VOICE = re.compile(r"^[a-z][fm]_")


def voice_name(voice: str) -> str:
    """Friendly name of a voice id, e.g. af_heart -> Heart, user:grand_pa -> Grand Pa"""
    if voice.startswith("user:"):
        name = voice.removeprefix("user:")
    elif KOKORO_VOICE.match(voice):
        name = voice.split("_", 1)[-1]
    else:
        name = voice
    return name.replace("_", " ").title()


def voice_groups(
    voices: list[str], language: str, query: str = "", engine_id: str = "kokoro"
) -> list[tuple[str, list[str]]]:
    """An engine's voices that read a language, by female, male, other and the user's"""
    # Imported here: the registry reads the voice store for cloned voices
    from kokorodoki.engines import voice_languages

    query = query.strip().lower()
    matches = [
        voice
        for voice in voices
        if (not query or query in voice.lower() or query in voice_name(voice).lower())
        and language in voice_languages(engine_id, voice)
    ]
    users = [voice for voice in matches if voice.startswith("user:")]
    built_in = [voice for voice in matches if voice not in users]
    kokoro_style = [voice for voice in built_in if KOKORO_VOICE.match(voice)]
    groups = []
    if users:
        groups.append((f"Your voices, {len(users)}", users))
    for code, title in (("f", "Female voices"), ("m", "Male voices")):
        members = [voice for voice in kokoro_style if voice[1:2] == code]
        if members:
            groups.append((f"{title}, {len(members)}", members))
    others = [voice for voice in built_in if voice not in kokoro_style]
    if others:
        groups.append((f"Other voices, {len(others)}", others))
    return groups


def avatar_colours(voice: str) -> tuple[str, str]:
    """Background and letter colour (tokens or hex) for a voice's avatar"""
    return AVATAR_COLOURS[sum(map(ord, voice)) % len(AVATAR_COLOURS)]


def error_banner(error: str) -> tuple[str, str]:
    """Title and short hint for a playback error from the player"""
    if error.startswith("No audio output device") or "audio output" in error:
        return (
            "No sound output found",
            "Plug in headphones or speakers, then try again.",
        )
    reason = short_error(error)
    return "Couldn't read the text aloud", reason[:1].upper() + reason[1:] + "."
