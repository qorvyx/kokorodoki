"""Line-aware sentence splitting, spoken text and word timing (no nltk data)"""

import sys
import types

from kokorodoki.text import (
    chunk_words,
    line_blocks,
    split_text_to_sentences,
    spoken_text,
)


def test_blank_lines_always_end_a_sentence():
    assert line_blocks("One line\nwith no end\n\nNext part.") == [
        "One line",
        "with no end",
        "Next part.",
    ]


def test_unpunctuated_lines_are_sentences():
    text = "first line of a list\nsecond line\nthird line"
    assert line_blocks(text) == ["first line of a list", "second line", "third line"]


def test_wrapped_prose_stays_whole():
    text = (
        "have sent a messenger to the Gilberta\n"
        "Company as well. It will not take long\n"
        "for Benno to arrive here with Myne."
    )
    assert line_blocks(text) == [text]


def test_a_short_line_ends_a_sentence():
    text = "Prologue\nThe story starts on a long line of text here.\nAnd goes on."
    assert line_blocks(text)[0] == "Prologue"


def test_hyphenated_words_stay_whole():
    text = "I will enter the room my-\nself and the one next to it.\nThe end of it all."
    blocks = line_blocks(text)
    assert "my-\nself" in blocks[0]
    assert spoken_text(blocks[0]).startswith("I will enter the room my-self and")


def test_spoken_text_is_one_line():
    assert spoken_text("A line\nand  another") == "A line and another"


def test_sentences_are_found_in_the_text(monkeypatch):
    def sent_tokenize(text, language):
        return [part for part in text.replace(". ", ".|").split("|") if part]

    monkeypatch.setitem(
        sys.modules, "nltk", types.SimpleNamespace(sent_tokenize=sent_tokenize)
    )
    text = "Title\nA first one. A second\n\nno punctuation here\nnor here"
    sentences = split_text_to_sentences(text, "english")
    assert sentences == [
        "Title",
        "A first one.",
        "A second",
        "no punctuation here",
        "nor here",
    ]
    assert all(sentence in text for sentence in sentences)


def token(text, start, end, whitespace=" "):
    return types.SimpleNamespace(
        text=text, start_ts=start, end_ts=end, whitespace=whitespace
    )


def test_chunk_words_use_kokoro_timing():
    tokens = [
        token("Hello", 0.5, 0.9, ""),
        token(",", 0.9, 1.0),
        token("world", 1.0, 1.5, ""),
        token("!", 1.5, 1.6, ""),
    ]
    # 0.25 s of silence was trimmed from the start
    words = chunk_words("Hello, world!", tokens, 2.0, 0.25)
    assert words == [("Hello,", 0.25, 0.75), ("world!", 0.75, 1.35)]


def test_chunk_words_are_estimated_without_timing():
    words = chunk_words("ab abcd", None, 8.0)
    assert [word for word, _, _ in words] == ["ab", "abcd"]
    assert words[0][1] == 0 and words[1][1] == 3.0 and words[1][2] == 8.0


def test_wrapped_ocr_prose_is_one_flow():
    # Lines of varying length, a short one mid-paragraph and no final period
    text = (
        "for Benno to arrive here with Myne.\n"
        "Let us be as ready for them as we can.\n"
        "I will enter grandfather's room my-\n"
        'self." Freida touched the thin chain\n'
        "keys. One was the key to her\n"
        "grandfather's room and one was the\n"
        "key to the safe within it"
    )
    assert line_blocks(text) == [text]


def test_a_notes_list_is_read_line_by_line():
    text = "buy milk\ncall the plumber about the sink\nfix bike\nemail Sam"
    assert line_blocks(text) == [
        "buy milk",
        "call the plumber about the sink",
        "fix bike",
        "email Sam",
    ]


def test_long_unpunctuated_wrapped_lines_stay_together():
    text = (
        "that hung from her neck at all times and\n"
        "pulled it up so that both keys could be seen\n"
        "by everyone"
    )
    assert line_blocks(text) == [text]


def test_a_hyphen_at_a_line_break_is_kept():
    assert spoken_text("a well-\nknown fact") == "a well-known fact"
    assert spoken_text("Jean-\n  Paul came") == "Jean-Paul came"


def test_narrow_wrapped_prose_stays_whole():
    text = (
        "I went to the store to buy some\n"
        "milk and eggs and bread for\n"
        "breakfast\n"
        "but they were out"
    )
    assert line_blocks(text) == [text]


def test_a_short_notes_list_is_read_line_by_line():
    lines = ["Model or what", "En vids", "Chess", "manga", "Hardcore history"]
    assert line_blocks("\n".join(lines)) == lines


def test_short_capitalised_lines_are_a_list():
    lines = [
        "Groceries for the weekend trip to the lake",
        "Sunscreen and two hats",
        "Bread and some cheese",
        "- Matches for the fire",
        "2 bottles of cold water",
    ]
    assert line_blocks("\n".join(lines)) == lines


def test_subtitle_lines_are_never_split(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "nltk",
        types.SimpleNamespace(sent_tokenize=lambda text, language: [text]),
    )
    text = "Hello there\nHow are you"
    assert split_text_to_sentences(text, "english", lines=False) == [text]
    assert split_text_to_sentences(text, "english") == ["Hello there", "How are you"]
