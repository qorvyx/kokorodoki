import queue
import threading
import time
import types

import numpy as np
import pytest
import soundfile as sf

import models
from models import (
    MAX_QUEUED_CHUNKS,
    TimedWriter,
    TTSPlayer,
    clear_queue,
    put_unless_stopped,
)


class FakeAudioPlayer:
    """Records the clips it is given; each clip ends at once"""

    is_playing = False

    def __init__(self, on_play=None):
        self.played = []
        self.on_play = on_play
        self.playing = True

    def acquire(self):
        pass

    def release(self):
        pass

    def open(self):
        pass

    def stop(self):
        pass

    def pause(self):
        self.playing = False

    def resume(self):
        self.playing = True

    def play(self, audio, blocking=False):
        self.played.append(audio)
        if self.on_play is not None:
            self.on_play(len(self.played))


class FakePipeline:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def __call__(self, sentence, **kwargs):
        self.calls.append((sentence, kwargs))
        if self.fail:
            raise RuntimeError("voice download failed")
        audio = types.SimpleNamespace(numpy=lambda: np.ones(10, dtype=np.float32))
        yield types.SimpleNamespace(audio=audio, graphemes=sentence)


def make_player(pipeline=None):
    player = TTSPlayer(pipeline, "a", "af_heart", 1.0, False)
    player.audio_player = FakeAudioPlayer()
    return player


def no_trim(monkeypatch):
    monkeypatch.setattr(models.librosa.effects, "trim", lambda audio, **kw: (audio, 0))


def no_nltk(monkeypatch):
    """SRT export splits each subtitle with nltk, whose data CI doesn't have"""
    monkeypatch.setattr(models, "split_text_to_sentences", lambda text, lang: [text])


def test_put_unless_stopped_gives_up_when_stopped():
    audio_queue = queue.Queue(maxsize=1)
    audio_queue.put(1)
    stop = threading.Event()
    stop.set()
    assert not put_unless_stopped(audio_queue, 2, stop, poll=0.01)
    assert put_unless_stopped(queue.Queue(maxsize=1), 2, threading.Event())


def test_clear_queue_wakes_a_waiting_generator():
    audio_queue = queue.Queue(maxsize=1)
    audio_queue.put(1)
    done = threading.Event()

    def put():
        put_unless_stopped(audio_queue, 2, threading.Event(), poll=5)
        done.set()

    threading.Thread(target=put, daemon=True).start()
    time.sleep(0.05)
    clear_queue(audio_queue)
    assert done.wait(1)
    assert audio_queue.get_nowait() == 2


def test_generation_waits_for_playback(monkeypatch):
    no_trim(monkeypatch)
    player = make_player(FakePipeline())
    sentences = [f"Sentence {n}." for n in range(MAX_QUEUED_CHUNKS * 3)]
    thread = threading.Thread(target=player.generate_audio, args=(sentences,))
    thread.start()
    time.sleep(0.3)
    # Only a few chunks ahead are generated while nothing is played
    assert thread.is_alive()
    assert player.audio_queue.qsize() == MAX_QUEUED_CHUNKS
    assert len(player.pipeline.calls) <= MAX_QUEUED_CHUNKS + 1
    player.stop_playback(False)
    thread.join(1)
    assert not thread.is_alive()


def test_back_history_is_capped(monkeypatch):
    monkeypatch.setattr(models, "MAX_BACK_CHUNKS", 3)
    player = make_player()

    def on_play(count):
        if count == 6:
            for _ in range(100):
                player.back_sentence()

    player.audio_player = FakeAudioPlayer(on_play)
    for index in range(6):
        player.audio_queue.put((index, np.full(1, index)))
    player.audio_queue.put(None)
    player.play_audio(result={})
    played = [int(audio[0]) for audio in player.audio_player.played]
    # Back goes to the oldest kept chunk, then plays on from there
    assert played == [0, 1, 2, 3, 4, 5, 3, 4, 5]


def test_back_and_forward_within_history():
    player = make_player()

    def on_play(count):
        if count == 3:
            player.back_sentence()
            player.back_sentence()

    player.audio_player = FakeAudioPlayer(on_play)
    for index in range(4):
        player.audio_queue.put((index, np.full(1, index)))
    player.audio_queue.put(None)
    player.play_audio(result={})
    played = [int(audio[0]) for audio in player.audio_player.played]
    assert played == [0, 1, 2, 1, 2, 3]


def test_each_speak_gets_its_own_session(monkeypatch):
    no_trim(monkeypatch)
    player = make_player(FakePipeline())
    old_event, old_queue = player.stop_event, player.audio_queue
    player.stop_playback(False)
    assert player.speak(["One."], console_mode=False)
    # The old generator's event stays set, so it can't run on in the new playback
    assert old_event.is_set()
    assert player.stop_event is not old_event
    assert player.audio_queue is not old_queue
    assert not player.stop_event.is_set()


def test_generation_error_is_reported(monkeypatch):
    player = make_player(FakePipeline(fail=True))
    assert not player.speak(["One."], console_mode=False)
    assert player.device_error == "Generation error: voice download failed"


def test_language_change_keeps_the_running_text_pipeline(monkeypatch):
    no_trim(monkeypatch)
    old_pipeline = FakePipeline()
    new_pipeline = FakePipeline()
    player = make_player(old_pipeline)

    def change(sentence, **kwargs):
        if not old_pipeline.calls:
            with player.lock:
                player.pipeline = new_pipeline
                player.language = "b"
                player.voice = "bf_emma"
        return FakePipeline.__call__(old_pipeline, sentence, **kwargs)

    player.pipeline = change
    player.generate_audio(["One.", "Two.", "Three."])
    assert new_pipeline.calls == []
    assert [kwargs["voice"] for _, kwargs in old_pipeline.calls] == ["af_heart"] * 3


def test_voice_change_applies_to_the_next_sentence(monkeypatch):
    no_trim(monkeypatch)
    pipeline = FakePipeline()
    player = make_player(pipeline)

    def change(sentence, **kwargs):
        result = pipeline(sentence, **kwargs)
        player.change_voice("af_bella", None)
        return result

    player.pipeline = change
    player.generate_audio(["One.", "Two."])
    assert [kwargs["voice"] for _, kwargs in pipeline.calls] == [
        "af_heart",
        "af_bella",
    ]


def test_unknown_voice_is_refused():
    player = make_player()
    assert not player.change_voice("af_unknown", None)
    assert player.voice == "af_heart"
    assert player.change_voice("af_bella", None)
    assert player.voice == "af_bella"
    assert player.language == "a"


def test_voice_of_another_language_switches_the_language(monkeypatch):
    def fake_pipeline(**kwargs):
        return types.SimpleNamespace(model=kwargs["model"], lang=kwargs["lang_code"])

    monkeypatch.setattr(models, "KPipeline", fake_pipeline)
    player = make_player(types.SimpleNamespace(model=object()))
    assert player.change_voice("bf_emma", None)
    assert player.language == "b"
    assert player.pipeline.lang == "b"
    assert player.voice == "bf_emma"


def test_failed_language_switch_keeps_the_voice(monkeypatch):
    def broken_pipeline(**kwargs):
        raise RuntimeError("missing japanese extra")

    monkeypatch.setattr(models, "KPipeline", broken_pipeline)
    player = make_player(types.SimpleNamespace(model=object()))
    try:
        player.change_voice("jf_alpha", None)
    except RuntimeError:
        pass
    assert player.language == "a"
    assert player.voice == "af_heart"


def test_stopped_generation_runs_no_more_inference(monkeypatch):
    no_trim(monkeypatch)
    pipeline = FakePipeline()
    player = make_player(pipeline)
    stop = threading.Event()

    class StoppingQueue(queue.Queue):
        """Stops the playback once a chunk is queued"""

        def put(self, item, *args, **kwargs):
            super().put(item, *args, **kwargs)
            stop.set()

    audio_queue = StoppingQueue(maxsize=MAX_QUEUED_CHUNKS)
    player.generate_audio(["One.", "Two.", "Three."], stop, audio_queue)
    assert [sentence for sentence, _ in pipeline.calls] == ["One."]


def test_ctrl_c_off():
    assert TTSPlayer(None, "a", "af_heart", 1.0, False).ctrlc
    assert not TTSPlayer(None, "a", "af_heart", 1.0, False, ctrl_c_off=True).ctrlc


def test_playback_state():
    player = make_player()
    assert player.playback_state == "idle"
    release = threading.Event()
    thread = threading.Thread(target=release.wait)
    thread.start()
    player._threads = [thread]
    assert player.playback_state == "playing"
    player.pause_playback()
    assert player.playback_state == "paused"
    release.set()
    thread.join()
    assert player.playback_state == "idle"


class FakeOut:
    def __init__(self):
        self.parts = []

    def write(self, data):
        self.parts.append(np.array(data))

    @property
    def audio(self):
        return np.concatenate(self.parts) if self.parts else np.zeros(0)


def mixed(clips, total):
    """The whole-buffer result TimedWriter must match"""
    audio = np.zeros(total, dtype=np.float32)
    for start, clip in clips:
        audio[start : start + len(clip)] += clip
    return np.clip(audio, -1.0, 1.0)


def test_timed_writer_matches_a_full_buffer():
    clips = [
        (5, np.full(10, 0.3, dtype=np.float32)),
        (10, np.full(10, 0.9, dtype=np.float32)),  # overlaps, clipped at 1.0
        (40, np.full(5, -0.5, dtype=np.float32)),
        (41, np.full(2, -0.2, dtype=np.float32)),  # inside the previous clip
    ]
    out = FakeOut()
    writer = TimedWriter(out, silence_block=4)
    for start, clip in clips:
        writer.add(start, clip)
    writer.finish(60)
    np.testing.assert_allclose(out.audio, mixed(clips, 60))
    # Silence is written in blocks, and only the open tail is kept
    assert max(len(part) for part in out.parts) <= 10


def test_timed_writer_pads_to_total():
    out = FakeOut()
    writer = TimedWriter(out)
    writer.finish(7)
    assert len(out.audio) == 7 and not out.audio.any()


def test_audio_file_is_mono(monkeypatch, tmp_path):
    no_trim(monkeypatch)
    player = make_player(FakePipeline())
    output = tmp_path / "out.wav"
    assert player.generate_audio_file(["One.", "Two."], output_file=str(output))
    audio, rate = sf.read(output)
    assert rate == models.SAMPLE_RATE
    assert audio.ndim == 1 and len(audio) == 20


def test_no_audio_file_without_audio(monkeypatch, tmp_path):
    player = make_player(FakePipeline(fail=True))
    output = tmp_path / "out.wav"
    assert not player.generate_audio_file(["One."], output_file=str(output))
    assert not output.exists()


def test_srt_audio_is_timed(monkeypatch, tmp_path):
    no_trim(monkeypatch)
    no_nltk(monkeypatch)
    srt = tmp_path / "in.srt"
    srt.write_text(
        "1\n00:00:00,500 --> 00:00:01,000\nSecond.\n\n"
        "2\n00:00:00,000 --> 00:00:00,250\nFirst.\n",
        encoding="utf-8",
    )
    player = make_player(FakePipeline())
    output = tmp_path / "out.wav"
    assert player.generate_srt_timed_audio(str(srt), output_file=str(output))
    audio, _ = sf.read(output)
    rate = models.SAMPLE_RATE
    assert audio.ndim == 1 and len(audio) == rate
    assert audio[:10].all() and not audio[10 : rate // 2].any()
    assert audio[rate // 2 : rate // 2 + 10].all()


class InterruptingPipeline(FakePipeline):
    """Yields one chunk, then raises error on the next call"""

    def __init__(self, error):
        super().__init__()
        self.error = error

    def __call__(self, sentence, **kwargs):
        if self.calls:
            raise self.error
        yield from super().__call__(sentence, **kwargs)


def test_audio_file_leaves_no_partial_file(monkeypatch, tmp_path):
    no_trim(monkeypatch)
    player = make_player(FakePipeline())
    output = tmp_path / "out.wav"
    assert player.generate_audio_file(["One."], output_file=str(output))
    assert [path.name for path in tmp_path.iterdir()] == ["out.wav"]


def test_failed_audio_file_keeps_the_old_file(monkeypatch, tmp_path):
    no_trim(monkeypatch)
    output = tmp_path / "out.wav"
    output.write_bytes(b"old export")
    player = make_player(InterruptingPipeline(RuntimeError("boom")))
    assert not player.generate_audio_file(["One.", "Two."], output_file=str(output))
    assert output.read_bytes() == b"old export"
    assert [path.name for path in tmp_path.iterdir()] == ["out.wav"]


def test_interrupted_audio_file_keeps_the_old_file(monkeypatch, tmp_path):
    no_trim(monkeypatch)
    output = tmp_path / "out.wav"
    output.write_bytes(b"old export")
    player = make_player(InterruptingPipeline(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        player.generate_audio_file(["One.", "Two."], output_file=str(output))
    assert output.read_bytes() == b"old export"
    assert [path.name for path in tmp_path.iterdir()] == ["out.wav"]


def write_srt(tmp_path):
    srt = tmp_path / "in.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:00,250\nFirst.\n\n"
        "2\n00:00:00,500 --> 00:00:01,000\nSecond.\n",
        encoding="utf-8",
    )
    return srt


def test_srt_audio_leaves_no_partial_file(monkeypatch, tmp_path):
    no_trim(monkeypatch)
    no_nltk(monkeypatch)
    srt = write_srt(tmp_path)
    output = tmp_path / "out.wav"
    player = make_player(FakePipeline())
    assert player.generate_srt_timed_audio(str(srt), output_file=str(output))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["in.srt", "out.wav"]


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyboardInterrupt()])
def test_unfinished_srt_audio_keeps_the_old_file(monkeypatch, tmp_path, error):
    no_trim(monkeypatch)
    no_nltk(monkeypatch)
    srt = write_srt(tmp_path)
    output = tmp_path / "out.wav"
    output.write_bytes(b"old export")
    player = make_player(InterruptingPipeline(error))
    if isinstance(error, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            player.generate_srt_timed_audio(str(srt), output_file=str(output))
    else:
        assert not player.generate_srt_timed_audio(str(srt), output_file=str(output))
    assert output.read_bytes() == b"old export"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["in.srt", "out.wav"]


@pytest.mark.parametrize("start_paused", [True, False])
def test_speak_can_start_paused(monkeypatch, start_paused):
    no_trim(monkeypatch)
    player = make_player(FakePipeline())
    states = []
    player.audio_player.on_play = lambda n: states.append(player.audio_player.playing)
    player.audio_player.playing = start_paused
    assert player.speak(["One."], console_mode=False, start_paused=start_paused)
    assert states and all(playing is not start_paused for playing in states)


def test_speak_start_paused_without_an_audio_player():
    player = make_player()
    player.audio_player = None
    # Only what speak() sets up first is checked; nothing is played
    player.generate_audio = player.play_audio = lambda *args: None
    assert player.speak(["One."], console_mode=False, start_paused=True)
    assert player.audio_player is not None
    assert not player.audio_player.playing
