import subprocess
import sys
import threading
import types

import numpy as np
import pytest

import kokorodoki.audio as audio_mod
import kokorodoki.engines.kokoro as kokoro_mod
import kokorodoki.player as player_mod
from kokorodoki.audio import (
    AudioDeviceError,
    AudioPlayer,
    preroll_frames,
    probe_failure,
)
from kokorodoki.engines.kokoro import KokoroEngine
from kokorodoki.player import TTSPlayer


class FakePortAudioError(Exception):
    pass


class FakeStream:
    fail_start = False

    def __init__(self, **kwargs):
        self.started = False
        self.closed = False
        self.callback = kwargs["callback"]

    def start(self):
        if FakeStream.fail_start:
            raise RuntimeError("device busy")
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True


@pytest.fixture
def fake_sd(monkeypatch):
    sd = types.ModuleType("sounddevice")
    sd._initialized = 0
    sd.streams = []

    def _initialize():
        sd._initialized += 1

    def _terminate():
        sd._initialized -= 1

    def output_stream(**kwargs):
        stream = FakeStream(**kwargs)
        sd.streams.append(stream)
        return stream

    def query_devices(kind=None):
        if sd.no_device:
            raise FakePortAudioError("Error querying device -1")
        return {"name": "fake"}

    sd.no_device = False
    sd.PortAudioError = FakePortAudioError
    sd.query_devices = query_devices
    sd._initialize = _initialize
    sd._terminate = _terminate
    sd.OutputStream = output_stream
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(audio_mod, "TERMINATE_PORTAUDIO_ON_IDLE", True)
    monkeypatch.setattr(audio_mod, "PROBE_OUTPUT_DEVICE", True)
    monkeypatch.setattr(audio_mod, "_device_checked", False)
    monkeypatch.setattr(audio_mod, "STREAM_PREROLL", 0)
    sd.probes = []

    def probe():
        sd.probes.append(sd._initialized)
        return sd.probe_reason

    sd.probe_reason = None
    monkeypatch.setattr(audio_mod, "probe_output_device", probe)
    monkeypatch.setattr(FakeStream, "fail_start", False)
    return sd


def wait_for(condition, timeout=2.0):
    pause = threading.Event()
    for _ in range(int(timeout / 0.01)):
        if condition():
            return True
        pause.wait(0.01)
    return condition()


def test_no_stream_until_play(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.05)
    assert player.stream is None
    assert fake_sd.streams == []
    assert fake_sd._initialized == 0


def test_idle_close_releases_portaudio(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.05)
    player.acquire()
    player.play(np.zeros(10))
    assert fake_sd._initialized == 1
    assert fake_sd.streams[0].started

    player.stop()
    player.release()
    assert wait_for(lambda: player.stream is None)
    assert fake_sd.streams[0].closed
    assert fake_sd._initialized == 0

    # The next clip reopens the stream and reinitializes PortAudio.
    player.acquire()
    player.play(np.zeros(10))
    assert len(fake_sd.streams) == 2
    assert fake_sd._initialized == 1
    player.close()
    assert fake_sd._initialized == 0


def test_new_session_within_grace_period_keeps_stream(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.1)
    player.acquire()
    player.play(np.zeros(10))
    player.stop()
    player.release()
    player.acquire()

    threading.Event().wait(0.3)
    assert player.stream is fake_sd.streams[0]
    assert not fake_sd.streams[0].closed
    player.close()


def test_open_session_blocks_close_from_older_session(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.05)
    player.acquire()  # old playback
    player.acquire()  # new playback, waiting between clips
    player.play(np.zeros(10))
    player.stop()
    player.release()  # old playback ends

    threading.Event().wait(0.2)
    assert player.stream is not None
    player.release()
    assert wait_for(lambda: player.stream is None)


def test_idle_close_drops_clip_left_loaded(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.05)
    player.acquire()
    player.play(np.zeros(10))
    player.pause()
    player.release()  # session ended on an error path with the clip loaded

    assert wait_for(lambda: player.stream is None)
    assert not player.is_playing
    assert fake_sd._initialized == 0


def test_failed_start_is_not_cached(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.05)
    FakeStream.fail_start = True
    with pytest.raises(RuntimeError):
        player.play(np.zeros(10))
    assert player.stream is None
    assert fake_sd.streams[0].closed
    assert fake_sd._initialized == 0

    FakeStream.fail_start = False
    player.play(np.zeros(10))
    assert fake_sd.streams[1].started
    player.close()


def test_portaudio_kept_when_terminate_disabled(fake_sd, monkeypatch):
    monkeypatch.setattr(audio_mod, "TERMINATE_PORTAUDIO_ON_IDLE", False)
    player = AudioPlayer(24000, idle_delay=0.05)
    player.play(np.zeros(10))
    player.close()
    assert fake_sd.streams[0].closed
    assert fake_sd._initialized == 1


def test_blocking_play_returns_when_clip_ends(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.05)
    done = threading.Event()

    def play():
        player.play(np.zeros(10), blocking=True)
        done.set()

    threading.Thread(target=play, daemon=True).start()
    assert wait_for(lambda: player.stream is not None)
    outdata = np.zeros((64, 2))
    player.stream.callback(outdata, 64, None, None)
    assert done.wait(1)
    player.close()


def test_preroll_frames():
    assert preroll_frames(0.5, 0.0, 24000) == 12000
    assert preroll_frames(0.5, 0.2, 24000) == 7200
    assert preroll_frames(0.5, 0.7, 24000) == 0
    assert preroll_frames(0, 0.0, 24000) == 0


def test_first_clip_of_new_stream_gets_preroll(fake_sd, monkeypatch):
    monkeypatch.setattr(audio_mod, "STREAM_PREROLL", 1.0)
    player = AudioPlayer(1000, idle_delay=0.05)
    player.acquire()
    player.play(np.ones(4))
    assert 904 < len(player.current_audio) <= 1004
    assert not player.current_audio[:-4].any()
    assert player.current_audio[-4:].all()
    # Only the first clip of a stream is padded
    player.play(np.ones(4))
    assert len(player.current_audio) == 4
    player.stop()
    player.release()
    assert wait_for(lambda: player.stream is None)


def test_preroll_counts_time_the_stream_was_open(fake_sd, monkeypatch):
    monkeypatch.setattr(audio_mod, "STREAM_PREROLL", 0.05)
    player = AudioPlayer(1000, idle_delay=0.05)
    player.acquire()
    player.open()
    assert player.stream is fake_sd.streams[0]
    threading.Event().wait(0.1)
    player.play(np.ones(4))
    assert len(player.current_audio) == 4
    assert len(fake_sd.streams) == 1
    player.close()


def make_tts_player():
    return TTSPlayer(KokoroEngine(), "a", "af_heart", 1.0, False)


def test_playback_opens_device_before_first_clip(fake_sd):
    player = make_tts_player()
    player.audio_queue.put(None)
    player.play_audio(result={})
    assert fake_sd.streams[0].started
    player.audio_player.close()


def test_pause_and_resume_before_first_playback():
    player = make_tts_player()
    player.pause_playback()
    # Kept for the next speak(), which the GUI starts with start_paused=paused
    assert player.paused
    player.resume_playback()
    assert not player.paused


def test_play_audio_reports_each_chunk_sentence(fake_sd):
    player = make_tts_player()
    stop = threading.Event()
    audio_queue = player_mod.queue.Queue()
    audio_queue.put((3, np.zeros(10, dtype=np.float32)))
    started = []

    def on_sentence(index):
        started.append(index)
        stop.set()

    player.play_audio(on_sentence, {}, stop, audio_queue)
    assert started == [3]
    player.audio_player.close()


def test_change_language_to_current_keeps_pipeline():
    pipeline = object()
    player = make_tts_player()
    player.engine.pipeline = pipeline
    assert player.change_language("a", None)
    assert player.engine.pipeline is pipeline


def test_pause_holds_the_next_clip(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.05)
    player.play(np.ones(10))
    player.pause()
    player.stop()
    player.play(np.ones(10))
    outdata = np.full((4, 2), 9.0)
    player.stream.callback(outdata, 4, None, None)
    assert not outdata.any()
    player.resume()
    player.stream.callback(outdata, 4, None, None)
    assert outdata.all()
    player.close()


def test_failed_language_load_keeps_current_language(monkeypatch):
    def broken_pipeline(**kwargs):
        raise RuntimeError("missing japanese extra")

    monkeypatch.setattr(kokoro_mod, "KPipeline", broken_pipeline)
    pipeline = types.SimpleNamespace(model=object())
    player = make_tts_player()
    player.engine.pipeline = pipeline
    with pytest.raises(RuntimeError):
        player.change_language("j", None)
    assert player.language == "a"
    assert player.engine.pipeline is pipeline
    assert player.voice == "af_heart"


def test_language_change_reuses_the_loaded_model(monkeypatch):
    calls = []

    def fake_pipeline(**kwargs):
        calls.append(kwargs)
        return types.SimpleNamespace(model=kwargs["model"])

    monkeypatch.setattr(kokoro_mod, "KPipeline", fake_pipeline)
    model = object()
    player = make_tts_player()
    player.engine.pipeline = types.SimpleNamespace(model=model)
    assert player.change_language("b", None)
    assert calls[0]["model"] is model
    assert player.engine.pipeline.model is model
    assert player.language == "b"
    assert player.voice.startswith("b")


def test_probe_failure_reasons():
    assert probe_failure(0, "") is None
    assert probe_failure(-6, "ALSA lib conf.c: Cannot access file") == (
        "audio system crashed with signal 6"
    )
    stderr = "Traceback...\nsounddevice.PortAudioError: Error querying device -1\n"
    assert probe_failure(1, stderr) == (
        "sounddevice.PortAudioError: Error querying device -1"
    )
    assert probe_failure(1, "  \n") == "probe exited with code 1"


def test_probe_reports_a_crashed_child(monkeypatch):
    def run(*args, **kwargs):
        return subprocess.CompletedProcess(args, -11, "", "")

    monkeypatch.setattr(audio_mod.subprocess, "run", run)
    assert audio_mod.probe_output_device() == "audio system crashed with signal 11"


def test_slow_probe_still_tries_to_play(monkeypatch):
    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(audio_mod.subprocess, "run", run)
    assert audio_mod.probe_output_device() is None


def test_failed_probe_never_initializes_portaudio(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.05)
    fake_sd.probe_reason = "audio system crashed with signal 6"
    with pytest.raises(AudioDeviceError, match="No audio output device found"):
        player.play(np.zeros(10))
    assert fake_sd._initialized == 0
    assert fake_sd.streams == []
    assert player.stream is None

    # Sound came back, so the next clip plays
    fake_sd.probe_reason = None
    player.play(np.zeros(10))
    assert fake_sd.streams[0].started
    player.close()


def test_probe_only_before_portaudio_starts(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.05)
    player.play(np.zeros(10))
    player.play(np.zeros(10))
    assert fake_sd.probes == [0]
    player.close()


def test_no_output_device_is_reported(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.05)
    fake_sd.no_device = True
    with pytest.raises(AudioDeviceError, match="Error querying device -1"):
        player.play(np.zeros(10))
    assert fake_sd.streams == []
    assert fake_sd._initialized == 0


def test_stream_open_error_is_reported(fake_sd, monkeypatch):
    def broken_stream(**kwargs):
        raise FakePortAudioError("Device unavailable")

    monkeypatch.setattr(fake_sd, "OutputStream", broken_stream)
    player = AudioPlayer(24000, idle_delay=0.05)
    with pytest.raises(AudioDeviceError, match="Device unavailable"):
        player.play(np.zeros(10))
    assert player.stream is None
    assert fake_sd._initialized == 0


def test_playback_without_device_stops_and_records_error(fake_sd):
    player = make_tts_player()
    fake_sd.no_device = True
    player.audio_queue.put((0, np.zeros(10)))
    player.audio_queue.put((1, np.zeros(10)))
    result = {}
    player.play_audio(result=result)
    assert "No audio output device found" in result["error"]
    assert player.stop_event.is_set()
    assert player.audio_queue.empty()
    assert player.audio_player._sessions == 0


def test_probe_not_repeated_after_success(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.05)
    player.play(np.zeros(10))
    player.close()
    assert fake_sd._initialized == 0
    player.play(np.zeros(10))
    assert fake_sd.probes == [0]
    player.close()


def test_probe_repeated_after_failure(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.05)
    fake_sd.probe_reason = "audio system crashed with signal 6"
    for _ in range(2):
        with pytest.raises(AudioDeviceError):
            player.play(np.zeros(10))
    assert len(fake_sd.probes) == 2


def test_probe_runs_in_its_own_session(monkeypatch):
    calls = []

    def run(*args, **kwargs):
        calls.append(kwargs)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(audio_mod.subprocess, "run", run)
    assert audio_mod.probe_output_device() is None
    assert calls[0]["start_new_session"] is True


def test_portaudio_init_error_is_reported(fake_sd):
    def broken_initialize():
        raise FakePortAudioError("Error initializing PortAudio")

    fake_sd._initialize = broken_initialize
    player = AudioPlayer(24000, idle_delay=0.05)
    with pytest.raises(AudioDeviceError, match="Error initializing PortAudio"):
        player.play(np.zeros(10))
    assert player.stream is None
    assert fake_sd._initialized == 0


def test_sounddevice_import_error_is_reported(monkeypatch):
    monkeypatch.setattr(audio_mod, "PROBE_OUTPUT_DEVICE", False)
    # A None entry makes the import fail; use a real error type instead
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    real_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "sounddevice":
            raise FakePortAudioError("Error initializing PortAudio")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)
    player = AudioPlayer(24000, idle_delay=0.05)
    with pytest.raises(AudioDeviceError, match="Error initializing PortAudio"):
        player.play(np.zeros(10))


class FakePipeline:
    def __call__(self, sentence, **kwargs):
        audio = types.SimpleNamespace(numpy=lambda: np.ones(10, dtype=np.float32))
        yield types.SimpleNamespace(audio=audio, graphemes=sentence)


def test_playback_error_stops_generation(fake_sd, monkeypatch):
    def broken_stream(**kwargs):
        raise ValueError("bad clip")

    monkeypatch.setattr(fake_sd, "OutputStream", broken_stream)
    monkeypatch.setattr(player_mod, "trim_bounds", lambda audio, *a: (0, len(audio)))
    player = make_tts_player()
    player.engine.pipeline = FakePipeline()
    assert not player.speak(["One.", "Two.", "Three."], console_mode=False)
    assert player.device_error == "Playback error: bad clip"
    assert player.stop_event.is_set()
    assert player.audio_queue.empty()


def test_overlapping_old_playback_does_not_fail_new_speak(fake_sd, monkeypatch):
    monkeypatch.setattr(player_mod, "trim_bounds", lambda audio, *a: (0, len(audio)))
    player = make_tts_player()
    player.engine.pipeline = FakePipeline()
    player.audio_player = AudioPlayer(24000, idle_delay=0.05)
    old_result = {"error": None}

    def play(audio, blocking=False):
        if threading.current_thread().name == "old":
            raise AudioDeviceError("No audio output device found (gone)")
        # An older playback fails while this one plays
        player._threads[0].join()
        with player.audio_queue.mutex:
            player.audio_queue.queue.clear()
        player.audio_queue.put((0, audio))
        old = threading.Thread(
            target=player.play_audio, kwargs={"result": old_result}, name="old"
        )
        old.start()
        old.join()

    player.audio_player.play = play
    assert player.speak(["One."], console_mode=False)
    assert player.device_error is None
    assert "gone" in old_result["error"]


def test_wait_returns_when_the_clip_ends(fake_sd):
    player = AudioPlayer(24000)
    player.play(np.zeros(10, np.float32))
    assert not player.wait(0.01)
    out = np.zeros((480, 2), np.float32)
    fake_sd.streams[0].callback(out, 480, None, None)
    assert player.wait(0.01) and not player.is_playing


def test_a_stream_stopping_mid_clip_ends_the_clip(fake_sd):
    player = AudioPlayer(24000, idle_delay=0.05)
    player.play(np.zeros(24000))
    assert player.is_playing
    # The device went away: PortAudio calls the finished callback
    player._finished_callback()
    assert not player.is_playing and player.wait(0)
    # The next clip opens a new stream
    player.play(np.zeros(10))
    assert len(fake_sd.streams) == 2 and fake_sd.streams[0].closed
    player.close()
