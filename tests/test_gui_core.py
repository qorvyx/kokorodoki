import time

import pytest

from kokorodoki.gui.core import (
    CHARS_PER_SECOND,
    ENGINES,
    SHORTCUTS,
    SINGLE_KEYS,
    THEMES,
    SpeakingRate,
    format_clock,
    format_duration,
    format_speed,
    has_text,
    is_image_file,
    is_subtitle_file,
    map_segments,
    mix,
    other_theme,
    parse_theme,
    pick_font,
    progress_text,
    reading_padding,
    resolve_theme,
    seek_point,
    segment_at,
    sentence_at,
    sentence_spans,
    single_key_action,
    span_starts,
    step_speed,
    time_at,
    voice_groups,
    voice_name,
)
from kokorodoki.gui.style import build_stylesheet


def test_old_theme_numbers_map_to_evening_and_morning():
    assert [parse_theme(n) for n in range(1, 5)] == ["evening"] * 4
    assert [parse_theme(str(n)) for n in range(5, 8)] == ["morning"] * 3
    assert parse_theme(0) is None and parse_theme(8) is None


def test_theme_names():
    assert parse_theme("Evening") == "evening"
    assert parse_theme(" system ") == "system"
    assert parse_theme("dark") is None
    assert parse_theme(None) is None


def test_system_theme_follows_the_desktop():
    assert resolve_theme("system", True) == "evening"
    assert resolve_theme("system", False) == "morning"
    assert resolve_theme("system", None) == "evening"
    assert resolve_theme("morning", True) == "morning"
    assert other_theme("evening") == "morning" and other_theme("morning") == "evening"


def test_themes_share_tokens_and_build_a_stylesheet():
    assert THEMES["evening"].keys() == THEMES["morning"].keys()
    sheet = build_stylesheet(THEMES["morning"], "Inter", "Noto Serif")
    assert THEMES["morning"]["accent"] in sheet
    assert "{" in sheet and "{{" not in sheet


def test_mix_matches_the_design():
    assert mix("#B7A8FF", "#2E423E", 1) == "#B7A8FF"
    assert mix("#B7A8FF", "#2E423E", 0) == "#2E423E"
    assert mix("#FFFFFF", "#000000", 0.5) == "#808080"


def test_sentence_spans_point_into_the_text():
    text = "One two.  Three four!\n\nFive."
    sentences = ["One two.", "Three four!", "Five."]
    spans = sentence_spans(text, sentences)
    assert [text[a:b] for a, b in spans] == sentences


def test_sentence_spans_repeated_sentences_keep_order():
    text = "Yes. No. Yes. No."
    spans = sentence_spans(text, ["Yes.", "No.", "Yes.", "No."])
    assert spans == [(0, 4), (5, 8), (9, 13), (14, 17)]


def test_sentence_spans_allow_changed_whitespace():
    # The long-sentence splitter joins words with one space
    text = "a long line\nwith a break, and more"
    spans = sentence_spans(text, ["a long line with a break,", "and more"])
    assert spans[0] == (0, 25)
    assert text[slice(*spans[1])] == "and more"


def test_sentence_spans_missing_sentence_keeps_alignment():
    spans = sentence_spans("First. Third.", ["First.", "Second.", "Third."])
    assert spans[1] is None
    assert spans[2] == (7, 13)
    assert span_starts(spans) == [0, 0, 7]


def test_sentence_spans_are_linear_on_big_texts():
    sentences = [f"Sentence number {i} is here." for i in range(20000)]
    text = " ".join(sentences)
    start = time.perf_counter()
    spans = sentence_spans(text, sentences)
    assert time.perf_counter() - start < 2
    assert spans[-1][1] == len(text)


def test_sentence_at():
    starts = [0, 10, 25]
    assert sentence_at(starts, 0) == 0
    assert sentence_at(starts, 12) == 1
    assert sentence_at(starts, 99) == 2
    assert sentence_at([], 3) is None


def test_progress_before_playback():
    assert progress_text(None, [], 1.0) == ("", "No text yet")
    bold, rest = progress_text(None, [150] * 12, 1.0)
    assert bold == "12 sentences" and rest == ", about 2 min"
    assert progress_text(None, [10], 1.0)[0] == "1 sentence"


def test_progress_counts_from_one_and_estimates_time_left():
    lengths = [900] * 4
    assert progress_text(0, lengths, 1.0) == ("Sentence 1", " of 4, about 4 min left")
    assert progress_text(3, lengths, 2.0) == (
        "Sentence 4",
        " of 4, less than a minute left",
    )
    assert progress_text(9, lengths, 1.0)[0] == "Sentence 4"
    assert progress_text(1, lengths, 1.0, paused=True) == (
        "Sentence 2",
        " of 4, paused",
    )


def test_format_duration():
    assert format_duration(30) == "less than a minute"
    assert format_duration(90) == "about 2 min"
    assert format_duration(3600) == "about 1 h"
    assert format_duration(3900) == "about 1 h 5 min"


def test_map_segments_follow_sentence_lengths():
    segments = map_segments([10, 30], 100, gap=2, minimum=3)
    assert [s.first for s in segments] == [0, 1]
    assert segments[1].x == pytest.approx(segments[0].width + 2)
    assert segments[1].width > segments[0].width
    assert segments[-1].x + segments[-1].width == pytest.approx(100)


def test_map_segments_keep_a_minimum_and_group_long_texts():
    segments = map_segments([1, 1000], 50, minimum=3)
    assert segments[0].width >= 3
    grouped = map_segments([5] * 1000, 600, max_segments=300)
    assert len(grouped) <= 300
    assert grouped[0].first == 0 and grouped[-1].last == 999
    assert map_segments([], 100) == []


def test_segment_at():
    segments = map_segments([10, 10], 102, gap=2, minimum=3)
    assert segment_at(segments, 5) == 0
    assert segment_at(segments, 80) == 1
    assert segment_at(segments, 500) == 1


def test_single_keys_wait_while_text_is_edited():
    for key in SINGLE_KEYS:
        assert single_key_action(key, "text") is None
        assert single_key_action(key, "other") == SINGLE_KEYS[key]


def test_space_presses_a_focused_button_and_arrows_stay_with_sliders():
    assert single_key_action("Space", "button") is None
    assert single_key_action("Right", "button") == "next"
    assert single_key_action("Left", "slider") is None
    assert single_key_action("Left", "list") is None
    assert single_key_action("S", "slider") == "stop"
    assert single_key_action("Q", "other") is None


def test_every_single_key_is_listed_in_settings():
    listed = {key for _, _, keys in SHORTCUTS for key in keys}
    for key in SINGLE_KEYS:
        assert {"Left": "←", "Right": "→"}.get(key, key) in listed


def test_step_speed():
    assert step_speed(1.2, 0.1, 0.5, 2.0) == 1.3
    assert step_speed(2.0, 0.1, 0.5, 2.0) == 2.0
    assert step_speed(0.5, -0.1, 0.5, 2.0) == 0.5


def test_voice_names_and_groups():
    assert voice_name("af_heart") == "Heart"
    assert voice_name("zm_yunxi") == "Yunxi"
    voices = ["af_heart", "af_bella", "am_adam", "bf_emma"]
    groups = voice_groups(voices, "a")
    assert groups == [
        ("Female voices, 2", ["af_heart", "af_bella"]),
        ("Male voices, 1", ["am_adam"]),
    ]
    assert voice_groups(voices, "a", "BEL") == [("Female voices, 1", ["af_bella"])]
    assert voice_groups(voices, "a", "zzz") == []


def test_engines_come_from_one_list():
    from kokorodoki.engines import ENGINES as REGISTRY

    # The same engines as the registry, in its order
    assert [engine.id for engine in ENGINES] == list(REGISTRY)
    # Cloning only where the registry has it
    assert [e.can_clone for e in ENGINES] == [i.cloning for i in REGISTRY.values()]


def test_pick_font_takes_first_installed():
    available = ["DejaVu Sans", "Cantarell", "Inter"]
    assert pick_font(available, ["Inter", "Segoe UI", "Cantarell"]) == "Inter"
    assert pick_font(["noto serif"], ["Noto Serif", "Georgia"]) == "noto serif"
    assert pick_font([], ["Georgia", "DejaVu Serif"]) == "DejaVu Serif"


def test_small_helpers():
    assert not has_text(" \n\t ") and has_text(" Hello ")
    assert is_image_file("/tmp/scan.PNG") and is_image_file("page.tif")
    assert not is_image_file("notes.txt")
    assert is_subtitle_file("Film.SRT") and not is_subtitle_file("notes.txt")
    assert format_speed(1.2) == "1.2×" and format_speed(1.0) == "1×"
    assert reading_padding(1000, 600, 28) == 200
    assert reading_padding(500, 600, 28) == 28


def test_sentence_spans_after_a_long_run_of_whitespace():
    text = "First one." + " " * 300 + "\n" * 300 + "Second one. Third one."
    sentences = ["First one.", "Second one.", "Third one."]
    spans = sentence_spans(text, sentences)
    assert [text[a:b] for a, b in spans] == sentences


def test_sentence_spans_one_changed_sentence_doesnt_lose_the_rest():
    # nltk turns "quotes" into ``quotes'', so that sentence isn't in the text
    said = 'He said "' + "word " * 60 + 'end." '
    text = said * 3 + "Then he left. The end."
    sentences = ["He said ``" + "word " * 60 + "end.''"] * 3
    sentences += ["Then he left.", "The end."]
    spans = sentence_spans(text, sentences)
    assert spans[:3] == [None, None, None]
    assert [text[a:b] for a, b in spans[3:]] == ["Then he left.", "The end."]


def test_speaking_rate_starts_from_the_rough_constant():
    rate = SpeakingRate()
    assert rate.rate == CHARS_PER_SECOND
    # Too little timed yet to trust
    assert rate.add(100, 5.0, 1.0)
    assert rate.rate == CHARS_PER_SECOND


def test_speaking_rate_learns_and_is_normalised_by_speed():
    rate = SpeakingRate()
    for _ in range(4):
        # 20 chars/s at 2× is 10 chars/s at 1×
        assert rate.add(200, 10.0, 2.0)
    assert rate.rate == pytest.approx(10.0)
    assert progress_text(0, [600], 1.0, rate=rate.rate) == (
        "Sentence 1",
        " of 1, about 1 min left",
    )


def test_speaking_rate_is_smoothed_and_drops_outliers():
    rate = SpeakingRate()
    for _ in range(4):
        rate.add(200, 10.0, 1.0)
    rate.add(200, 5.0, 1.0)
    # Moved toward the new sample, not jumped to it
    assert 20.0 < rate.rate < 40.0
    before = rate.rate
    # A skipped sentence (too fast) or a wait (too slow) isn't counted
    assert not rate.add(200, 0.5, 1.0)
    assert not rate.add(200, 120.0, 1.0)
    assert not rate.add(0, 1.0, 1.0)
    assert rate.rate == before


def test_word_spans_keep_hyphenated_words_whole():
    from kokorodoki.gui.core import word_at, word_spans

    text = "I will my-\nself go."
    spans = word_spans(text)
    assert [text[a:b] for a, b in spans] == ["I", "will", "my-\nself", "go."]
    assert word_at(spans, 3) == 1
    # Between words
    assert word_at(spans, 1) is None


def test_align_words_matches_spoken_to_shown():
    from kokorodoki.gui.core import align_words

    shown = ["“Hello,", "my-\nself", "9)", "world!"]
    assert align_words(shown, ["Hello", ",", "myself", "world", "!"]) == [0, 0, 1, 3, 3]
    # Starts from a word (a later chunk, or a clicked word)
    assert align_words(shown, ["world"], 3) == [3]


def test_timed_word():
    from kokorodoki.gui.core import timed_word

    times = [(0.0, 0.4), (0.5, 0.9)]
    assert timed_word(times, 0.45) == 0
    assert timed_word(times, 0.6) == 1
    assert timed_word([(0.2, 0.4)], 0.1) is None


def test_sentence_weights_follow_time():
    from kokorodoki.gui.core import sentence_weights

    assert sentence_weights([30, 15], {}, rate=15.0) == [2.0, 1.0]
    # A sentence already heard counts with its real time
    assert sentence_weights([30, 15], {0: 5.0}, rate=15.0) == [5.0, 1.0]
    assert sentence_weights([30, 15], {0: 5.0}, equal=True) == [1.0, 1.0]


def test_sentence_times_keep_only_the_latest_reading():
    from kokorodoki.gui.core import SentenceTimes

    times = SentenceTimes()
    # Pocket: four streamed chunks, then Paradee reads it again in one
    for part in range(4):
        times.add(0, part, 3.0, (1, 0), 5 * (part + 1), 20)
    assert times.durations([300], [20], 15.0) == {0: 12.0}
    times.add(0, 0, 11.0, (2, 0), 20, 20)
    assert times.parts == {0: {0: 11.0}}
    assert times.durations([300], [20], 15.0) == {0: 11.0}
    # A new generation mid-sentence (speed change) drops the parts after it
    times.add(0, 1, 2.0, (2, 1), 20, 20)
    assert times.parts == {0: {0: 11.0, 1: 2.0}}


def test_sentence_times_estimate_the_rest_of_a_sentence():
    from kokorodoki.gui.core import SentenceTimes

    times = SentenceTimes()
    times.add(0, 0, 2.0, (1, 0), 5, 20)
    # A quarter heard in 2 s; the rest is estimated from 300 chars at 15/s
    assert times.durations([300], [20], 15.0) == {0: 2.0 + 20.0 * 0.75}
    times.finish(0)
    assert times.durations([300], [20], 15.0) == {0: 2.0}
    # Without word counts: never less than the estimate until it ends
    times.add(1, 0, 1.0, (1, 0))
    assert times.durations([300, 30], [20, 0], 15.0)[1] == 2.0
    times.reset()
    assert times.durations([300], [20], 15.0) == {}


def test_sentence_times_give_a_whole_sentence_to_the_rate_once():
    from kokorodoki.gui.core import SentenceTimes

    times = SentenceTimes()
    times.add(0, 0, 1.0, (1, 0), 2, 4)
    assert times.heard(0) is None
    times.add(0, 1, 1.5, (1, 0), 4, 4)
    assert times.heard(0) == 2.5
    assert times.heard(0) is None
    # Ended by a skip, not by its words: not a full reading
    times.add(1, 0, 1.0, (1, 0), 1, 4)
    times.finish(1)
    assert times.heard(1) is None


def test_short_error_has_no_details():
    from kokorodoki.gui.core import error_banner, short_error

    oom = "CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 3.8 GiB total)\nTrace"
    assert short_error(oom) == "out of memory"
    assert short_error("CUBLAS_STATUS_ALLOC_FAILED") == "out of memory"
    assert short_error("RuntimeError: the model broke") == "the model broke"
    assert len(short_error("x" * 500)) <= 80
    assert "\n" not in short_error("first\nsecond")
    assert error_banner("Generation error: boom") == (
        "Couldn't read the text aloud",
        "Boom.",
    )


def test_format_clock():
    assert format_clock(5.4) == "00:05"
    assert format_clock(75) == "01:15"
    assert format_clock(3723) == "1:02:03"
    assert format_clock(-1) == "00:00"


def test_time_at_and_seek_point_agree():
    weights = [2.0, 4.0, 4.0]
    assert time_at(weights, 1, 1.0) == 3.0
    # Within a sentence is capped at its length
    assert time_at(weights, 0, 9.0) == 2.0
    assert seek_point(weights, 3.0) == (1, 0.25)
    assert seek_point(weights, 0.0) == (0, 0.0)
    assert seek_point(weights, 99.0) == (2, 1.0)
    assert seek_point([], 1.0) is None
