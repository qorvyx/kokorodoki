import os
import platform
import queue
import subprocess
import sys
import threading
import time
from collections import deque

import librosa
import numpy as np
import soundfile as sf
from kokoro import KPipeline
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from config import MAX_SPEED, MIN_SPEED, REPO_ID, SAMPLE_RATE, console
from utils import (
    get_language_map,
    get_nltk_language,
    get_voices,
    parse_srt_file,
    release_memory,
    split_text_to_sentences,
)

# Chunks generated ahead of playback; generation waits while the queue is
# full, so a long text never holds all of its audio in memory
MAX_QUEUED_CHUNKS = 8
# Played chunks kept for "back"
MAX_BACK_CHUNKS = 50
# Silence this many dB below the peak is trimmed from each chunk
TRIM_TOP_DB = 60


def partial_path(output_file) -> str:
    """Where an export is written until it is complete"""
    return f"{output_file}.part"


def discard_partial(path: str) -> None:
    """Delete an unfinished export, if there is one"""
    try:
        os.remove(path)
    except OSError:
        pass


def put_unless_stopped(
    audio_queue: queue.Queue, item, stop_event: threading.Event, poll: float = 0.2
) -> bool:
    """Put item, waiting while the queue is full; False if stop_event is set first"""
    while not stop_event.is_set():
        try:
            audio_queue.put(item, timeout=poll)
            return True
        except queue.Full:
            continue
    return False


def clear_queue(audio_queue: queue.Queue) -> None:
    """Drop queued chunks and wake a generator waiting for room"""
    with audio_queue.mutex:
        audio_queue.queue.clear()
        audio_queue.not_full.notify_all()


class TimedWriter:
    """Writes clips at frame offsets to a sound file, mixing overlaps and padding gaps

    Clips must come sorted by start. Only the frames a later clip can still
    overlap are kept in memory; everything before them is written out.
    """

    def __init__(self, out, silence_block: int = SAMPLE_RATE * 10):
        self.out = out
        self.silence_block = silence_block
        # Frames already written
        self.written = 0
        # Frames from self.written on, still open to mixing
        self.pending = np.zeros(0, dtype=np.float32)

    def add(self, start: int, clip) -> None:
        """Mix a clip in at frame start"""
        start = max(start, self.written)
        self._flush_until(start)
        end = start - self.written + len(clip)
        if end > len(self.pending):
            self.pending = np.concatenate(
                [self.pending, np.zeros(end - len(self.pending), dtype=np.float32)]
            )
        self.pending[end - len(clip) : end] += clip

    def finish(self, total: int) -> None:
        """Write the rest, padded with silence up to total frames"""
        self._flush_until(max(total, self.written + len(self.pending)))

    def _flush_until(self, frame: int) -> None:
        """Write every frame before frame"""
        count = frame - self.written
        if count <= 0:
            return
        head, self.pending = self.pending[:count], self.pending[count:]
        if len(head):
            self.out.write(np.clip(head, -1.0, 1.0))
        silence = count - len(head)
        while silence > 0:
            block = min(silence, self.silence_block)
            self.out.write(np.zeros(block, dtype=np.float32))
            silence -= block
        self.written = frame


class TTSPlayer:
    """Class to handle TTS generation and playback."""

    def __init__(
        self,
        pipeline: KPipeline,
        language: str,
        voice: str,
        speed: float,
        verbose: bool,
        ctrl_c_off: bool = False,
    ):
        self.pipeline = pipeline
        self.language = language
        self.nltk_language = get_nltk_language(self.language)
        self.voice = voice
        self.speed = speed
        self.verbose = verbose
        self.languages = get_language_map()
        self.voices = get_voices()
        # Each speak() gets a new queue and stop event, so an older playback
        # that is still ending can't take from or be resumed by a newer one
        self.audio_queue = queue.Queue(maxsize=MAX_QUEUED_CHUNKS)
        self.stop_event = threading.Event()
        self.skip = threading.Event()
        self.back = threading.Event()
        self.lock = threading.Lock()
        self.back_number = 0
        self.audio_player = None
        self._threads: list[threading.Thread] = []
        # Whether Ctrl+C ends the playback in console mode
        self.ctrlc = not ctrl_c_off
        self.print_complete = True
        # Why the last speak() failed (device, playback or generation), None if it played
        self.device_error: str | None = None

    def change_language(
        self, new_lang: str, device: str | None, voice: str | None = None
    ) -> bool:
        """Change the language and reinitialize the pipeline, voice must match it"""
        if new_lang == self.language:
            if voice is not None:
                self.voice = voice
            return True
        if new_lang in self.languages:
            # Load first, so a failed load keeps the current language.
            # The loaded model is shared, only the G2P is new.
            pipeline = KPipeline(
                lang_code=new_lang,
                repo_id=REPO_ID,
                model=self.pipeline.model,
                device=device,
            )
            if voice is None:
                voice = self.voice
            if not voice.startswith(new_lang):
                voice = next(
                    voice for voice in get_voices() if voice.startswith(new_lang)
                )
            # Changed together, so a running generation never sees a mix
            with self.lock:
                self.pipeline = pipeline
                self.language = new_lang
                self.voice = voice
                self.nltk_language = get_nltk_language(self.language)
            return True
        return False

    def change_voice(self, new_voice: str, device: str | None) -> bool:
        """Change the voice, switching the language to the voice's if it differs"""
        if new_voice not in self.voices:
            return False
        if new_voice.startswith(self.language):
            self.voice = new_voice
            return True
        # A voice's first letter is its language code
        return self.change_language(new_voice[0], device, new_voice)

    def change_speed(self, new_speed: float) -> bool:
        """Change the speech speed."""
        if MIN_SPEED <= new_speed <= MAX_SPEED:
            self.speed = new_speed
            return True
        return False

    def generate_audio(
        self,
        text: str | list,
        stop_event: threading.Event | None = None,
        audio_queue: queue.Queue | None = None,
        result: dict | None = None,
    ) -> None:
        """Generate audio chunks and put them in the queue, a failure is put in result["error"]"""
        if stop_event is None:
            stop_event = self.stop_event
        if audio_queue is None:
            audio_queue = self.audio_queue
        try:
            # The text was split for this language, so its pipeline is kept
            # even if the language changes during the playback
            with self.lock:
                pipeline, language, voice = self.pipeline, self.language, self.voice
            sentences = [text] if isinstance(text, str) else text
            for index, sentence in enumerate(sentences):
                # Checked before each pipeline call, so a stopped generation
                # doesn't run inference for another chunk
                if stop_event.is_set():
                    return
                # Voice and speed changes apply from the next sentence
                if self.voice.startswith(language):
                    voice = self.voice
                generator = pipeline(
                    sentence, voice=voice, speed=self.speed, split_pattern=None
                )

                for output in generator:
                    if stop_event.is_set():
                        return

                    if output.audio is not None:
                        audio = output.audio.numpy()
                        if self.verbose:
                            console.print(
                                f"[dim]Generated: {output.graphemes[:30]}...[/]"
                            )
                        # Trim silence for smooth reading
                        trimed_audio, _ = librosa.effects.trim(
                            audio, top_db=TRIM_TOP_DB
                        )
                        # Tag each chunk with its sentence so the GUI highlights
                        # the right one when a sentence yields several chunks.
                        if not put_unless_stopped(
                            audio_queue, (index, trimed_audio), stop_event
                        ):
                            return
                        if stop_event.is_set():
                            return

            put_unless_stopped(audio_queue, None, stop_event)  # End of generation
        except Exception as e:
            console.print(f"[bold red]Generation error:[/] {str(e)}")
            if result is not None and result.get("error") is None:
                result["error"] = f"Generation error: {e}"
            # Ensure playback thread exits
            put_unless_stopped(audio_queue, None, stop_event)

    def generate_audio_file(self, text: list | str, output_file="Output.wav") -> bool:
        """Generate audio file, return True if it was saved"""
        out = None
        # Written aside and moved over output_file once complete, so a failed
        # or interrupted export never leaves a cut-off file in its place
        part = partial_path(output_file)
        saved = False
        try:
            with Progress(
                SpinnerColumn("dots", style="yellow", speed=0.8),
                TextColumn("[bold yellow]{task.description}"),
                BarColumn(pulse_style="yellow", complete_style="blue"),
                TimeElapsedColumn(),
            ) as progress:
                task = progress.add_task(
                    f"[bold yellow]Generating {output_file}",
                    total=None,
                )

                # Each chunk is written as it comes, so the whole audio is
                # never held in memory
                sentences = [text] if isinstance(text, str) else text
                for sentence in sentences:
                    generator = self.pipeline(
                        sentence, voice=self.voice, speed=self.speed, split_pattern=None
                    )

                    for output in generator:
                        if output.audio is None:
                            continue
                        trimed_audio, _ = librosa.effects.trim(
                            output.audio.numpy(), top_db=TRIM_TOP_DB
                        )
                        if out is None:
                            out = sf.SoundFile(part, "w", SAMPLE_RATE, 1, format="WAV")
                        out.write(trimed_audio)

                if out is None:
                    console.print("[bold red]Error:[/] No audio was generated")
                    return False
                out.close()
                os.replace(part, output_file)
                saved = True

                progress.update(
                    task,
                    completed=1,
                    total=1,
                    description=f"[bold green]Saved to {output_file}[/]",
                )
            return True

        except Exception as e:
            console.print(f"[bold red]Generation error:[/] {str(e)}")
            return False
        finally:
            if out is not None:
                out.close()
            if not saved:
                discard_partial(part)
            release_memory()

    def generate_srt_timed_audio(self, srt_file: str, output_file="Output.wav") -> bool:
        """Generate timed audio based on SRT subtitle file, return True if it was saved"""
        # Written aside and moved over output_file once complete
        part = partial_path(output_file)
        saved = False
        try:
            # Parse SRT file
            srt_entries = parse_srt_file(srt_file)
            if not srt_entries:
                console.print("[bold red]Error:[/] No valid entries found in SRT file")
                return False

            with Progress(
                SpinnerColumn("dots", style="yellow", speed=0.8),
                TextColumn("[bold yellow]{task.description}"),
                BarColumn(pulse_style="yellow", complete_style="blue"),
                TimeElapsedColumn(),
            ) as progress:
                task = progress.add_task(
                    "[bold yellow]Generating timed audio from SRT",
                    total=len(srt_entries),
                )

                # Calculate total duration needed
                total_duration = max(entry.end_time for entry in srt_entries)
                total_samples = int(total_duration * SAMPLE_RATE)

                # Written in time order, so only overlapping audio stays in memory
                with sf.SoundFile(part, "w", SAMPLE_RATE, 1, format="WAV") as out:
                    writer = TimedWriter(out)
                    for entry in sorted(
                        srt_entries, key=lambda entry: entry.start_time
                    ):
                        # Split text into sentences for better processing
                        sentences = split_text_to_sentences(
                            entry.text, self.nltk_language
                        )

                        # Generate audio for this entry
                        entry_audio_chunks = []
                        for sentence in sentences:
                            generator = self.pipeline(
                                sentence,
                                voice=self.voice,
                                speed=self.speed,
                                split_pattern=None,
                            )

                            for output in generator:
                                if output.audio is not None:
                                    trimmed_audio, _ = librosa.effects.trim(
                                        output.audio.numpy(), top_db=TRIM_TOP_DB
                                    )
                                    entry_audio_chunks.append(trimmed_audio)

                        if entry_audio_chunks:
                            # Concatenate all audio for this entry
                            entry_audio = np.concatenate(entry_audio_chunks)

                            # Calculate timing
                            start_sample = int(entry.start_time * SAMPLE_RATE)
                            entry_duration = entry.end_time - entry.start_time
                            target_samples = int(entry_duration * SAMPLE_RATE)

                            # If audio is too long, truncate it to the entry, and
                            # to the total audio length
                            entry_audio = entry_audio[
                                : min(target_samples, total_samples - start_sample)
                            ]

                            # Place audio at the correct timing, mixing overlapping entries
                            if start_sample < total_samples and len(entry_audio):
                                writer.add(start_sample, entry_audio)

                        progress.update(task, advance=1)

                    writer.finish(total_samples)
                os.replace(part, output_file)
                saved = True

                progress.update(
                    task,
                    completed=len(srt_entries),
                    description=f"[bold green]Saved timed audio to {output_file}[/]",
                )
            return True

        except Exception as e:
            console.print(f"[bold red]SRT generation error:[/] {str(e)}")
            return False
        finally:
            if not saved:
                discard_partial(part)
            release_memory()

    def play_audio(
        self,
        gui_highlight=None,
        result=None,
        stop_event: threading.Event | None = None,
        audio_queue: queue.Queue | None = None,
    ) -> None:
        """Play audio chunks from the queue, a failure is put in result["error"]"""
        if result is None:
            result = {}
        if stop_event is None:
            stop_event = self.stop_event
        if audio_queue is None:
            audio_queue = self.audio_queue
        if self.audio_player is None:
            self.audio_player = AudioPlayer(SAMPLE_RATE)
        self.audio_player.acquire()
        try:
            self.audio_player.open()
            # The last chunks played, for "back"
            history: deque = deque(maxlen=MAX_BACK_CHUNKS)
            self.back_number = 0
            self.print_complete = True
            stopped = False
            while not stop_event.is_set():
                self.skip.clear()
                self.back.clear()
                with self.lock:
                    back_number = self.back_number = min(self.back_number, len(history))
                if back_number > 0:
                    sentence_index, audio = history[-back_number]
                else:
                    # A timeout re-checks stop_event, since a stop may have
                    # cleared the end-of-generation marker from the queue
                    try:
                        item = audio_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    audio_queue.task_done()
                    if item is None:
                        break

                    sentence_index, audio = item
                    history.append(item)

                if self.verbose:
                    console.print("[dim]Playing chunk...[/dim]")

                self.audio_player.play(audio)
                if gui_highlight is not None:
                    gui_highlight.queue.put(
                        (gui_highlight.highlight, (sentence_index,))
                    )
                while self.audio_player.is_playing:
                    if stop_event.is_set():
                        self.audio_player.stop()
                        stopped = True
                        break
                    elif self.skip.is_set():
                        self.audio_player.stop()
                        break
                    elif self.back.is_set():
                        self.audio_player.stop()
                        break
                    time.sleep(0.2)
                if stopped:
                    break

                with self.lock:
                    if not self.back.is_set() and self.back_number > 0:
                        self.back_number -= 1
            if gui_highlight is not None:
                gui_highlight.queue.put(gui_highlight.remove_highlight)
            self.audio_player.stop()
            if self.print_complete is True and not stop_event.is_set():
                console.print("[green]Playback complete.[/]\n")
        except Exception as e:
            if isinstance(e, AudioDeviceError):
                result["error"] = str(e)
                console.print(f"[bold red]Error:[/] {e}")
            else:
                result["error"] = f"Playback error: {e}"
                console.print(f"[bold red]Playback error:[/] {e}")
            # Nothing more will be played, so stop generating the rest
            stop_event.set()
            clear_queue(audio_queue)
            self.audio_player.stop()
            if gui_highlight is not None:
                gui_highlight.queue.put(gui_highlight.remove_highlight)
        finally:
            self.audio_player.release()

    def is_active(self) -> bool:
        """Whether generation or playback threads from the last speak() are alive."""
        return any(thread.is_alive() for thread in self._threads)

    @property
    def playback_state(self) -> str:
        """State of the last speak(): idle, paused or playing"""
        if not self.is_active():
            return "idle"
        if self.audio_player is not None and not self.audio_player.playing:
            return "paused"
        return "playing"

    def wait_until_idle(self, timeout: float) -> bool:
        """Wait for the last speak()'s threads to finish; True if they did."""
        deadline = time.monotonic() + timeout
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        return not self.is_active()

    def skip_sentence(self) -> None:
        self.skip.set()

    def back_sentence(self) -> None:
        with self.lock:
            self.back_number += 1
        self.back.set()

    def stop_playback(self, printm=True) -> None:
        """Stop ongoing generation and playback."""
        self.stop_event.set()
        clear_queue(self.audio_queue)

        if printm:
            console.print("\n[yellow]Playback stopped.[/]\n")

    def pause_playback(self) -> None:
        """Pause playback."""
        if self.audio_player is not None:
            self.audio_player.pause()

    def resume_playback(self) -> None:
        """Resume playback."""
        if self.audio_player is not None:
            self.audio_player.resume()

    def speak(
        self,
        text: str | list,
        console_mode=True,
        gui_highlight=None,
        start_paused=False,
    ) -> bool:
        """Start TTS generation and playback, False if the playback failed."""

        self.device_error = None

        # New text starts unpaused, unless a pause came while it was prepared
        if start_paused:
            if self.audio_player is None:
                self.audio_player = AudioPlayer(SAMPLE_RATE)
            self.audio_player.pause()
        else:
            self.resume_playback()

        # A new session: an older generator that is still ending keeps its own
        # (set) stop event and queue, so it can't leak into this one
        stop_event = self.stop_event = threading.Event()
        audio_queue = self.audio_queue = queue.Queue(maxsize=MAX_QUEUED_CHUNKS)

        # Per call, so an older playback that is still ending can't change it
        result = {"error": None}
        gen_thread = threading.Thread(
            target=self.generate_audio,
            args=(text, stop_event, audio_queue, result),
            daemon=True,
        )
        play_thread = threading.Thread(
            target=self.play_audio,
            args=(gui_highlight, result, stop_event, audio_queue),
            daemon=True,
        )
        self._threads = [gen_thread, play_thread]

        try:
            # Start generation thread
            gen_thread.start()

            # Start playback thread
            play_thread.start()

            # Wait for playback to complete
            play_thread.join()
            gen_thread.join()
        except KeyboardInterrupt:
            if console_mode and self.ctrlc:
                self.stop_playback(False)
                console.print("\n[bold yellow]Interrupted. Type !q to exit.[/]")
                gen_thread.join()
                play_thread.join()
            elif console_mode:
                self.print_complete = False
                console.print("\n[bold yellow]Type !p to pause.[/]")
            else:
                # The caller decides what Ctrl+C does
                self.stop_playback(False)
                gen_thread.join()
                play_thread.join()
                raise
        release_memory()
        self.device_error = result["error"]
        return self.device_error is None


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
        self._sessions = 0
        self._idle_timer = None
        self._idle_token = 0
        # Start time of a new stream that has not played a clip yet
        self._opened_at = None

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
        if self.stream is not None:
            return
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
        """Called when stream is stopped"""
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
