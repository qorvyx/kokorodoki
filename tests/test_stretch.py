import queue

import numpy as np
import pytest

import kokorodoki.engines.stretch as stretch_mod
import kokorodoki.player as player_mod
from kokorodoki.config import SAMPLE_RATE
from kokorodoki.engines import Chunk, Voice
from kokorodoki.player import TTSPlayer


class FakeEngine:
    """Half a second per text; supports_speed decides whether the player stretches"""

    id = "fake"
    name = "Fake"
    sample_rate = SAMPLE_RATE
    supports_cloning = False
    device = "cpu"

    def __init__(self, supports_speed, words=None):
        self.supports_speed = supports_speed
        self.words = words
        self.calls = []

    def load(self, language, on_status=None):
        pass

    def unload(self):
        pass

    def languages(self):
        return ["a"]

    def voices(self, language=None):
        return [Voice("alba", "Alba", "a")]

    def voice_language(self, voice):
        return "a" if voice == "alba" else None

    def with_language(self, language):
        return self

    def synthesize(self, text, voice, speed):
        self.calls.append(speed)
        audio = np.full(SAMPLE_RATE // 2, 0.5, dtype=np.float32)
        yield Chunk(audio, text, self.words)


@pytest.fixture
def no_trim(monkeypatch):
    monkeypatch.setattr(player_mod, "trim_bounds", lambda audio, *a: (0, len(audio)))


@pytest.mark.parametrize("rate", [0.5, 0.8, 1.2, 1.5, 2.0])
def test_stretched_length_is_length_over_rate(rate):
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(SAMPLE_RATE) * 0.1).astype(np.float32)
    out = stretch_mod.stretch(audio, rate)
    assert out.dtype == np.float32
    assert abs(len(out) - len(audio) / rate) <= 1


def test_speed_one_is_not_stretched():
    audio = np.ones(100, dtype=np.float32)
    assert stretch_mod.stretch(audio, 1.0) is audio
    assert stretch_mod.stretch(audio, 1) is audio


def fake_stretch(calls):
    def stretch(audio, speed):
        calls.append(speed)
        return np.resize(audio, int(round(len(audio) / speed)))

    return stretch


def test_prepare_stretches_and_scales_words(monkeypatch, no_trim):
    calls = []
    monkeypatch.setattr(player_mod, "stretch", fake_stretch(calls))
    engine = FakeEngine(False)
    chunk = Chunk(
        np.ones(SAMPLE_RATE, dtype=np.float32),
        "one two",
        [
            ("one", 0.0, 0.4),
            ("two", 0.5, 1.0),
        ],
    )
    audio, words = TTSPlayer._prepare(engine, chunk, 2.0)
    assert calls == [2.0]
    assert len(audio) == SAMPLE_RATE // 2
    assert words == [("one", 0.0, 0.2), ("two", 0.25, 0.5)]


def test_native_speed_engines_are_not_stretched(monkeypatch, no_trim):
    calls = []
    monkeypatch.setattr(player_mod, "stretch", fake_stretch(calls))
    engine = FakeEngine(True)
    chunk = Chunk(np.ones(SAMPLE_RATE, dtype=np.float32), "one", [("one", 0.1, 0.9)])
    audio, words = TTSPlayer._prepare(engine, chunk, 1.5)
    assert calls == []
    assert len(audio) == SAMPLE_RATE
    assert words == [("one", 0.1, 0.9)]


def test_speed_one_skips_the_stretch(monkeypatch, no_trim):
    calls = []
    monkeypatch.setattr(player_mod, "stretch", fake_stretch(calls))
    TTSPlayer._prepare(FakeEngine(False), Chunk(np.ones(10, np.float32), "x"), 1.0)
    assert calls == []


def test_estimated_words_follow_the_stretched_audio(monkeypatch, no_trim):
    monkeypatch.setattr(player_mod, "stretch", fake_stretch([]))
    chunk = Chunk(np.ones(SAMPLE_RATE, dtype=np.float32), "one two")
    _, words = TTSPlayer._prepare(FakeEngine(False), chunk, 2.0)
    assert words[-1][2] == pytest.approx(0.5)


def test_reading_and_export_use_the_stretch(monkeypatch, tmp_path, no_trim):
    calls = []
    monkeypatch.setattr(player_mod, "stretch", fake_stretch(calls))
    engine = FakeEngine(False)
    player = TTSPlayer(engine, "a", "alba", 2.0, False)
    audio_queue = queue.Queue()
    player.generate_audio(["Hello there."], audio_queue=audio_queue)
    _, audio, info = audio_queue.get_nowait()
    assert len(audio) == SAMPLE_RATE // 4
    assert info.duration == pytest.approx(0.25)
    # The engine reads at its own pace; only the audio is sped up
    assert engine.calls == [2.0]
    out = tmp_path / "out.wav"
    assert player.generate_audio_file(["Hello."], output_file=str(out))
    assert calls == [2.0, 2.0]


@pytest.mark.parametrize("rate", [0.8, 1.2, 1.5])
def test_stretch_keeps_the_loudness(rate):
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    audio = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    out = stretch_mod.stretch(audio, rate)
    rms = lambda x: float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))  # noqa: E731
    assert 20 * np.log10(rms(out) / rms(audio)) == pytest.approx(0, abs=0.5)


def test_short_input_is_stretched():
    for size in (0, 1, 10, 500):
        out = stretch_mod.stretch(np.full(size, 0.1, dtype=np.float32), 1.3)
        assert len(out) == round(size / 1.3)
        assert out.dtype == np.float32
        assert not np.isnan(out).any()


def test_speech_like_input_has_no_nan_and_keeps_its_peak():
    rng = np.random.default_rng(1)
    audio = (rng.standard_normal(SAMPLE_RATE) * 0.2).astype(np.float32)
    out = stretch_mod.stretch(audio, 1.2)
    assert np.isfinite(out).all()
    assert float(np.max(np.abs(out))) <= float(np.max(np.abs(audio))) * 1.5
