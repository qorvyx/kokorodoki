import numpy as np

from kokorodoki.audio import trim_bounds


def tone(n, amplitude=0.5):
    return amplitude * np.sin(np.arange(n) * 0.05).astype(np.float32)


def test_silence_around_a_tone_is_trimmed_to_whole_hops():
    audio = np.concatenate([np.zeros(10000), tone(20000), np.zeros(10000)])
    # Frames of 2048 centred every 512 samples: the first and last touching the tone
    assert trim_bounds(audio) == (18 * 512, 61 * 512)


def test_noise_far_below_the_peak_counts_as_silence():
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 1e-5, 40000)
    audio[10000:30000] += tone(20000)
    assert trim_bounds(audio) == (18 * 512, 61 * 512)


def test_noise_within_top_db_is_kept():
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 1e-2, 40000)
    audio[10000:30000] += tone(20000)
    assert trim_bounds(audio) == (0, 40000)


def test_end_is_capped_at_the_length():
    audio = np.concatenate([np.zeros(5000), tone(5100)])
    assert trim_bounds(audio) == (4096, 10100)


def test_empty_silent_and_short_clips():
    assert trim_bounds(np.zeros(0)) == (0, 0)
    assert trim_bounds(np.zeros(5000)) == (0, 5000)
    assert trim_bounds(tone(100)) == (0, 100)
