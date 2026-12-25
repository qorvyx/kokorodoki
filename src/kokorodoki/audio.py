"""Audio output: the PortAudio stream player and output device checks"""

import platform
import subprocess
import sys
import threading
import time

import numpy as np

# Seconds to keep the output device open after playback ends, so back-to-back
# texts don't reopen it.
IDLE_CLOSE_DELAY = 2.0

# Terminating PortAudio on idle drops the JACK client that pipewire-jack keeps
# alive. On Windows, PortAudio's WASAPI backend ties COM setup to the thread
# that initialized it, so there only the stream is closed.
TERMINATE_PORTAUDIO_ON_IDLE = platform.system() != "Windows"

# Seconds of silence a new stream plays before the first clip. A suspended
# sink (PipeWire, Bluetooth) drops what it gets while it wakes up.
STREAM_PREROLL = 0.5


def preroll_frames(preroll: float, elapsed: float, samplerate: int) -> int:
    """Silent frames still owed before the first clip of a new stream"""
    return max(0, round((preroll - elapsed) * samplerate))


def trim_bounds(
    audio: np.ndarray, top_db: float = 60, frame: int = 2048, hop: int = 512
) -> tuple[int, int]:
    """Start and end samples without the leading and trailing silence, as librosa.effects.trim"""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    n = len(x)
    if n == 0:
        return 0, 0
    # Frame power centred on each hop, the signal zero-padded by half a frame
    power = np.concatenate(([0.0], np.cumsum(x * x)))
    centres = np.arange(1 + n // hop) * hop
    low = np.clip(centres - frame // 2, 0, n)
    high = np.clip(centres + frame // 2, 0, n)
    mse = np.maximum((power[high] - power[low]) / frame, 1e-10)
    loud = np.flatnonzero(10 * np.log10(mse / mse.max()) > -top_db)
    if loud.size == 0:
        return 0, 0
    return int(loud[0] * hop), min(n, int((loud[-1] + 1) * hop))


NO_OUTPUT_DEVICE = "No audio output device found"

# PortAudio can abort or segfault while initializing when ALSA is broken (for
# example an unreadable alsa.conf in a container), which no try/except catches.
# On Linux a child process initializes it first, so a crash only kills the child.
PROBE_OUTPUT_DEVICE = platform.system() != "Windows"
PROBE_TIMEOUT = 15
_PROBE_CODE = "import sounddevice as sd; sd.query_devices(kind='output')"
# Set once PortAudio worked in this process; the probe isn't needed after that
_device_checked = False


class AudioDeviceError(RuntimeError):
    """No audio output device can be opened or used"""


def probe_failure(returncode: int, stderr: str) -> str | None:
    """Why the device probe failed, None if it found an output device"""
    if returncode == 0:
        return None
    if returncode < 0:
        return f"audio system crashed with signal {-returncode}"
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    return lines[-1] if lines else f"probe exited with code {returncode}"


def probe_output_device() -> str | None:
    """Check for an output device in a child process, return why there is none"""
    if not sys.executable:
        return None
    try:
        result = subprocess.run(
            [sys.executable, "-P", "-c", _PROBE_CODE],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT,
            # Out of the terminal's process group, so Ctrl+C doesn't reach it
            start_new_session=True,
        )
    except subprocess.TimeoutExpired:
        # Slow (e.g. a busy machine), not broken: try in this process
        return None
    except OSError:
        # Can't start a child; fall back to initializing in this process
        return None
    return probe_failure(result.returncode, result.stderr)


def _portaudio_ready() -> bool:
    """Whether PortAudio is already initialized in this process"""
    sd = sys.modules.get("sounddevice")
    return sd is not None and getattr(sd, "_initialized", 0) > 0


def _portaudio_initialize(sd) -> None:
    """Initialize PortAudio again after _portaudio_terminate (sounddevice internals)."""
    if hasattr(sd, "_initialized") and not sd._initialized:
        sd._initialize()


def _portaudio_terminate(sd) -> None:
    """Shut PortAudio down; skipped if sounddevice's internals are unavailable."""
    if getattr(sd, "_initialized", 0) and hasattr(sd, "_terminate"):
        sd._terminate()


class AudioPlayer:
    """Plays audio clips through a PortAudio stream that is only open while needed.

    sounddevice is imported lazily. Playback sessions (one per play_audio run)
    are counted, and once none is left the stream is closed and PortAudio shut
    down after ``idle_delay`` seconds, so an idle daemon holds no audio device
    (under pipewire-jack, an initialized PortAudio keeps a JACK client alive).
    """

    def __init__(self, samplerate, idle_delay=IDLE_CLOSE_DELAY):
        self.samplerate = samplerate
        self.idle_delay = idle_delay
        self.current_frame = 0
        self.playing = True
        self.event = threading.Event()
        # Guards playback state; taken by the PortAudio callback.
        self.lock = threading.Lock()
        # Serializes opening/closing the stream and session bookkeeping. Never
        # hold self.lock while stopping the stream: stop() waits for the
        # callback, which takes self.lock.
        self.stream_lock = threading.Lock()
        self.current_audio = None
        self.stream = None
        # Set when the stream stopped, by itself or by a close
        self._stream_ended = False
        self._sessions = 0
        self._idle_timer = None
        self._idle_token = 0
        # Start time of a new stream that has not played a clip yet
        self._opened_at = None
        # Silent frames put before the current clip (the stream's preroll)
        self.lead = 0

    def _probe(self) -> None:
        """Probe for an output device until PortAudio has worked once (no lock held)"""
        if not PROBE_OUTPUT_DEVICE or _device_checked:
            return
        if self.stream is not None or _portaudio_ready():
            return
        # Two threads may probe at once; each only runs its own child
        reason = probe_output_device()
        if reason is not None:
            raise AudioDeviceError(f"{NO_OUTPUT_DEVICE} ({reason})")

    def _open_stream(self) -> None:
        """Initialize PortAudio and start the stream if needed (stream_lock held)."""
        global _device_checked
        if self.stream is not None and not self._stream_ended:
            return
        # A stream that stopped by itself (device lost) is opened again
        self._close_stream()
        try:
            import sounddevice as sd
        except ImportError:
            raise
        except Exception as e:
            # OSError without the library, PortAudioError if it fails to start
            raise AudioDeviceError(f"{NO_OUTPUT_DEVICE} ({e})") from e

        stream = None
        try:
            try:
                _portaudio_initialize(sd)
                sd.query_devices(kind="output")
            except sd.PortAudioError as e:
                raise AudioDeviceError(f"{NO_OUTPUT_DEVICE} ({e})") from e
            try:
                stream = sd.OutputStream(
                    samplerate=self.samplerate,
                    channels=2,
                    callback=self._callback,
                    finished_callback=self._finished_callback,
                )
                stream.start()
            except sd.PortAudioError as e:
                raise AudioDeviceError(f"Can't open the audio output ({e})") from e
        except Exception:
            if stream is not None:
                stream.close()
            if TERMINATE_PORTAUDIO_ON_IDLE:
                _portaudio_terminate(sd)
            raise
        self.stream = stream
        self._stream_ended = False
        self._opened_at = time.monotonic()
        _device_checked = True

    def _close_stream(self) -> None:
        """Close the stream and shut PortAudio down (stream_lock held)."""
        if self.stream is None:
            return
        import sounddevice as sd

        stream, self.stream = self.stream, None
        try:
            stream.stop()
            stream.close()
        finally:
            if TERMINATE_PORTAUDIO_ON_IDLE:
                _portaudio_terminate(sd)

    def _cancel_idle_close(self) -> None:
        """Invalidate any pending idle close (stream_lock held)."""
        self._idle_token += 1
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def acquire(self) -> None:
        """Start a playback session; the device stays open until it is released."""
        with self.stream_lock:
            self._sessions += 1
            self._cancel_idle_close()

    def release(self) -> None:
        """End a playback session; the last one schedules the idle close."""
        with self.stream_lock:
            self._sessions = max(0, self._sessions - 1)
            self._cancel_idle_close()
            if self._sessions or self.stream is None:
                return
            token = self._idle_token
            self._idle_timer = threading.Timer(
                self.idle_delay, self._close_if_idle, args=(token,)
            )
            self._idle_timer.daemon = True
            self._idle_timer.start()

    def _close_if_idle(self, token) -> None:
        with self.stream_lock:
            if token != self._idle_token or self._sessions:
                return
            self._idle_timer = None
            # No session is left to play what is loaded, so drop it.
            self.stop()
            self._close_stream()

    def close(self) -> None:
        """Release the audio device now."""
        with self.stream_lock:
            self._cancel_idle_close()
            self._close_stream()

    def _callback(self, outdata, frames, time, status):
        with self.lock:
            if not self.playing or self.current_audio is None:
                outdata.fill(0)
                return

            chunksize = min(len(self.current_audio) - self.current_frame, frames)

            if len(self.current_audio.shape) == 1:
                # Mono audio: copy to all output channels
                for channel in range(outdata.shape[1]):
                    outdata[:chunksize, channel] = self.current_audio[
                        self.current_frame : self.current_frame + chunksize
                    ]
            else:
                # Stereo or multi-channel: copy up to available channels
                channels = min(self.current_audio.shape[1], outdata.shape[1])
                outdata[:chunksize, :channels] = self.current_audio[
                    self.current_frame : self.current_frame + chunksize, :channels
                ]

            if chunksize < frames:
                outdata[chunksize:] = 0
                self.current_audio = None
                self.event.set()

            self.current_frame += chunksize

    def _finished_callback(self):
        """Called when the stream stops; a clip cut off by it is over, so waits end"""
        with self.lock:
            self.current_audio = None
            self.current_frame = 0
            self._stream_ended = True
            self.event.set()

    def open(self) -> None:
        """Open the device early, so the sink wakes up while audio is generated"""
        self._probe()
        with self.stream_lock:
            self._cancel_idle_close()
            self._open_stream()

    def play(self, audio, blocking=False) -> None:
        """Start playback of a single audio clip"""
        self._probe()
        with self.stream_lock:
            self._cancel_idle_close()
            self._open_stream()
            pad = 0
            if self._opened_at is not None:
                pad = preroll_frames(
                    STREAM_PREROLL,
                    time.monotonic() - self._opened_at,
                    self.samplerate,
                )
                self._opened_at = None
                if pad:
                    silence = np.zeros((pad, *audio.shape[1:]), dtype=audio.dtype)
                    audio = np.concatenate([silence, audio])
            # self.playing is left as is, so a pause also holds the next clip
            with self.lock:
                self.event.clear()
                self.current_audio = audio
                self.current_frame = 0
                self.lead = pad

        if blocking:
            self.event.wait()

    def resume(self) -> None:
        """Resume playback"""
        with self.lock:
            self.playing = True

    def pause(self) -> None:
        """Pause playback"""
        with self.lock:
            self.playing = False

    def stop(self) -> None:
        """Stop playback and clear current audio"""
        with self.lock:
            self.current_frame = 0
            self.current_audio = None
            self.event.set()

    def wait(self, timeout: float) -> bool:
        """Wait until the clip ends or is stopped, at most timeout seconds"""
        return self.event.wait(timeout)

    def position(self) -> float | None:
        """Seconds of the current clip played so far, None between clips"""
        with self.lock:
            if self.current_audio is None:
                return None
            return max(0, self.current_frame - self.lead) / self.samplerate

    @property
    def is_playing(self) -> bool:
        """Check if audio is actively playing"""
        with self.lock:
            return self.current_audio is not None

    def __del__(self):
        """Cleanup when object is destroyed"""
        try:
            self.close()
        except Exception:
            pass
