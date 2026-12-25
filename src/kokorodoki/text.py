"""Text splitting into sentences and chunks, and word timings of a chunk"""

import os
import re
from dataclasses import dataclass

from kokorodoki.config import user_data_dir


def nltk_data_dir() -> str | None:
    """Return the folder kokorodoki keeps nltk data in, or None to use nltk's own choice

    NLTK_DATA wins when set. Otherwise the data goes in the user data folder instead
    of nltk's default ~/nltk_data: $XDG_DATA_HOME/nltk_data (~/.local/share/nltk_data)
    on Linux, %LOCALAPPDATA%\\nltk_data on Windows.
    """
    if os.environ.get("NLTK_DATA"):
        return None
    return os.path.join(user_data_dir(), "nltk_data")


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
    return estimate_words(graphemes, duration)


def estimate_words(text: str, duration: float) -> list[tuple[str, float, float]]:
    """Each word of a chunk with times shared out by characters over its duration"""
    parts = text.split()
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
