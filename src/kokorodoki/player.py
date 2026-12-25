"""The TTS player: generation, playback, back/next and audio file export"""

import os
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import nullcontext

import numpy as np
import soundfile as sf
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from kokorodoki.audio import AudioDeviceError, AudioPlayer, trim_bounds
from kokorodoki.config import MAX_SPEED, MIN_SPEED, SAMPLE_RATE, TIMEOUT, console
from kokorodoki.engines.base import Chunk, Engine, NoEngine
from kokorodoki.engines.stretch import stretch
from kokorodoki.languages import get_language_map, get_nltk_language
from kokorodoki.memory import release_memory
from kokorodoki.srt import parse_srt_file
from kokorodoki.text import (
    ChunkInfo,
    chunk_words,
    estimate_words,
    split_text_to_sentences,
    spoken_text,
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
    """Put item, waiting while the queue is full; False if stop_event is set first

    stop_event is checked under the queue's lock, so an item is never put
    after a stop followed by clear_queue.
    """
    while not stop_event.is_set():
        with audio_queue.not_full:
            if stop_event.is_set():
                break
            if audio_queue.maxsize <= 0 or len(audio_queue.queue) < audio_queue.maxsize:
                audio_queue._put(item)
                audio_queue.unfinished_tasks += 1
                audio_queue.not_empty.notify()
                return True
            audio_queue.not_full.wait(poll)
    return False


def clear_queue(audio_queue: queue.Queue) -> None:
    """Drop queued chunks and wake a generator waiting for room"""
    with audio_queue.mutex:
        audio_queue.queue.clear()
        audio_queue.not_full.notify_all()


class GenerationEnd:
    """End-of-generation marker, tagged so playback can skip one from a replaced generation"""

    def __init__(self, generation: int = 0):
        self.generation = generation


class AnyEvent:
    """Set when either of two events is, for code that waits on one event"""

    def __init__(self, first: threading.Event, second: threading.Event):
        self.first = first
        self.second = second

    def is_set(self) -> bool:
        return self.first.is_set() or self.second.is_set()


class Session:
    """One speak(): its sentences and the generation feeding its queue

    regenerate() replaces the generation; chunks from an older one still in
    the queue are dropped by the playback, so no sentence is read twice.
    """

    def __init__(self, sentences: list, stop_event, audio_queue, result: dict):
        self.sentences = sentences
        self.stop_event = stop_event
        self.audio_queue = audio_queue
        self.result = result
        self.generation = 0
        self.gen_stop = threading.Event()
        self.gen_thread: threading.Thread | None = None
        # Sentence of the chunk being played, None before the first
        self.playing: int | None = None
        # ChunkInfo of the chunk being played, when it has one
        self.playing_info = None
        # Set once the playback is over; nothing is made again after it
        self.ended = False
        # Played chunks after the one replayed by "back", to drop from the
        # history: a restart from the replayed chunk makes them again
        self.drop_newer = 0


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


# Seconds an engine change waits for a CPU engine's sentence to be made
SLOW_STOP_TIMEOUT = 120


class EngineBusy(RuntimeError):
    """An engine change refused because a reading or export didn't stop"""


class EngineLoadError(RuntimeError):
    """Neither the new engine nor the old one could be loaded"""


class TTSPlayer:
    """Class to handle TTS generation and playback."""

    def __init__(
        self,
        engine: Engine,
        language: str,
        voice: str,
        speed: float,
        verbose: bool,
        ctrl_c_off: bool = False,
    ):
        self.engine = engine
        self.language = language
        self.nltk_language = get_nltk_language(self.language)
        self.voice = voice
        self.speed = speed
        self.verbose = verbose
        self.languages = get_language_map()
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
        self.session: Session | None = None
        self.export_error: str | None = None
        # One engine call at a time, so an export can run beside a playback
        self.infer_lock = threading.Lock()
        # Stop events of the exports running now, so an engine change can end them
        self._exports: set = set()
        self._exports_done = threading.Condition()

    def _chunks(self, generator, engine: Engine | None = None):
        """Chunks of an engine call, each made under infer_lock unless the engine locks itself

        An engine that streams from its own thread (Pocket) takes its own
        lock, so a call waiting for the model never keeps another from
        fetching audio it already made.
        """
        own = getattr(engine, "locks_itself", False)
        lock = nullcontext() if own else self.infer_lock
        while True:
            with lock:
                output = next(generator, None)
            if output is None:
                return
            yield output

    @staticmethod
    def _synthesize(engine: Engine, text: str, voice: str, speed: float, stop):
        """engine.synthesize, given stop when the engine can end a stream with it"""
        if getattr(engine, "takes_stop", False):
            return engine.synthesize(text, voice, speed, stop=stop)
        return engine.synthesize(text, voice, speed)

    def language_stops_reading(self, new_lang: str) -> bool:
        """Whether change_language(new_lang) ends the reading to swap models"""
        needs = getattr(self.engine, "needs_new_model", None)
        return (
            new_lang != self.language
            and needs is not None
            and new_lang in self.engine.languages()
            and needs(new_lang)
        )

    def change_language(
        self,
        new_lang: str,
        device: str | None,
        voice: str | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> bool:
        """Change the language and load it in the engine, voice must match it

        Engines with a model per language (Pocket) stop the reading and swap
        models, so two are never in memory; others keep the running reading.
        """
        if new_lang == self.language:
            if voice is not None:
                self.voice = voice
            return True
        engine = self.engine
        if new_lang in self.languages and new_lang in engine.languages():
            fresh = getattr(engine, "fresh_for", None)
            replacement = fresh(new_lang) if fresh is not None else None
            if replacement is not None:
                self._replace_engine(replacement, on_status, new_lang, voice)
                return True
            # Load first, so a failed load keeps the current language.
            # Kokoro shares the loaded model, only the G2P is new.
            new_engine = engine.with_language(new_lang)
            if voice is None:
                voice = self.voice
            if new_engine.voice_language(voice) != new_lang:
                voice = new_engine.voices(new_lang)[0].id
            # Changed together, so a running generation never sees a mix
            with self.lock:
                self.engine = new_engine
                self.language = new_lang
                self.voice = voice
                self.nltk_language = get_nltk_language(self.language)
            return True
        return False

    def change_voice(
        self,
        new_voice: str,
        device: str | None,
        on_status: Callable[[str], None] | None = None,
    ) -> bool:
        """Change the voice, switching the language to the voice's if it differs"""
        language = self.engine.voice_language(new_voice)
        if language is None:
            return False
        if language == self.language:
            self.voice = new_voice
            return True
        return self.change_language(language, device, new_voice, on_status)

    def change_engine(
        self,
        engine_id: str,
        device: str | None,
        on_status: Callable[[str], None] | None = None,
        language: str | None = None,
        voice: str | None = None,
    ) -> bool:
        """Switch to another engine, keeping the current one if it doesn't load

        language and voice, when given, are loaded straight away (a voice of
        another language never loads the current one first). A running export
        refuses the change (it isn't cancelled); playback stops first. The old
        engine is unloaded before the new one loads, so only one is in memory;
        a failed load reloads the old. If that fails too, the player has no
        engine until the next change.
        """
        # Imported here: the registry imports engine modules only on use
        from kokorodoki.engines import get_engine

        if engine_id == self.engine.id:
            return True
        self._replace_engine(get_engine(engine_id, device), on_status, language, voice)
        return True

    def _replace_engine(
        self,
        engine: Engine,
        on_status: Callable[[str], None] | None,
        language: str | None,
        voice: str | None,
    ) -> None:
        """Stop the reading and swap in engine, unloaded, for language and voice"""
        # Held throughout: an export starting meanwhile waits, then takes the
        # new engine; one already running blocks the change, untouched
        with self._exports_done:
            if self._exports:
                raise EngineBusy(
                    "An audio export is running; change the engine once it ends"
                )
            self.stop_playback(False)
            if not self.wait_until_idle(TIMEOUT):
                # A CPU engine can't be cut mid-sentence: the sentence being
                # made ends first
                if on_status is not None:
                    on_status("Waiting for the sentence being made to finish")
                limit = SLOW_STOP_TIMEOUT if self.engine.device == "cpu" else 0
                if not self.wait_until_idle(limit):
                    raise EngineBusy(
                        "The reading is still stopping; the engine was not changed, "
                        "try again"
                    )
            self._swap_engine(self.engine, engine, on_status, language, voice)

    def _swap_engine(
        self,
        old: Engine,
        engine: Engine,
        on_status: Callable[[str], None] | None,
        language: str | None = None,
        voice: str | None = None,
    ) -> None:
        """Unload old and load engine, under infer_lock so no engine call runs"""
        languages = engine.languages()
        if language not in languages:
            language = self.language if self.language in languages else languages[0]
        with self.infer_lock:
            old.unload()
            try:
                engine.load(language, on_status)
            except Exception as error:
                try:
                    old.load(self.language, on_status)
                except Exception as reload_error:
                    reason = (
                        f"No engine is loaded: {engine.name} failed ({error}) and "
                        f"{old.name} failed to load again ({reload_error}); "
                        "use !engine to load one"
                    )
                    with self.lock:
                        self.engine = NoEngine(reason)
                    raise EngineLoadError(reason) from reload_error
                raise
            if voice is None or engine.voice_language(voice) != language:
                voice = self.voice
            if engine.voice_language(voice) != language:
                voice = engine.voices(language)[0].id
            with self.lock:
                self.engine = engine
                self.language = language
                self.voice = voice
                self.nltk_language = get_nltk_language(language)

    def exporting(self) -> bool:
        """Whether an audio export is running"""
        with self._exports_done:
            return bool(self._exports)

    def _start_export(
        self, stop_event: threading.Event | None
    ) -> tuple[threading.Event, Engine, str, float]:
        """Register an export and take its engine, voice and speed

        Under the lock change_engine holds, so an export never takes an
        engine that is about to be unloaded.
        """
        if stop_event is None:
            stop_event = threading.Event()
        with self._exports_done:
            self._exports.add(stop_event)
            with self.lock:
                return stop_event, self.engine, self.voice, self.speed

    def _export_ended(self, stop_event: threading.Event) -> None:
        with self._exports_done:
            self._exports.discard(stop_event)
            self._exports_done.notify_all()

    @staticmethod
    def _prepare(
        engine: Engine, chunk: Chunk, speed: float = 1.0, words: bool = True
    ) -> tuple[np.ndarray, list | None]:
        """A chunk's audio at SAMPLE_RATE and speed with its silence trimmed, and its words' times"""
        audio = chunk.audio
        if engine.sample_rate != SAMPLE_RATE:
            import soxr

            audio = soxr.resample(audio, engine.sample_rate, SAMPLE_RATE)
        # Engines without a speed input read at 1.0; the audio is stretched instead
        scale = 1.0
        if speed != 1 and not engine.supports_speed:
            audio = stretch(audio, speed)
            scale = 1 / speed
        # Trim silence for smooth reading
        first, last = trim_bounds(audio, TRIM_TOP_DB)
        start = first if chunk.trim_start else 0
        end = last if chunk.trim_end else len(audio)
        trimmed = audio[start:end]
        if not words:
            return trimmed, None
        duration = len(trimmed) / SAMPLE_RATE
        offset = start / SAMPLE_RATE
        if chunk.words is not None:
            timed = []
            for word, start, end in chunk.words:
                start = min(duration, max(0.0, start * scale - offset))
                end = min(duration, max(start, end * scale - offset))
                timed.append((word, float(start), float(end)))
            return trimmed, timed
        if chunk.tokens is not None:
            return trimmed, chunk_words(chunk.text, chunk.tokens, duration, offset)
        return trimmed, estimate_words(chunk.text, duration)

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
        first: int = 0,
        generation: int = 0,
        resume: tuple[int, int] | None = None,
    ) -> None:
        """Generate audio chunks and put them in the queue, a failure is put in result["error"]

        Chunks are tagged with their sentence (counted from first), their
        words' timing and the generation that made them. resume (part, word)
        starts the first sentence at that chunk number and spoken word.
        """
        if stop_event is None:
            stop_event = self.stop_event
        if audio_queue is None:
            audio_queue = self.audio_queue
        try:
            # The text was split for this language, so its engine is kept
            # even if the language changes during the playback
            with self.lock:
                engine, language, voice = self.engine, self.language, self.voice
            sentences = [text] if isinstance(text, str) else text
            for index, sentence in enumerate(sentences):
                # Checked before each engine call, so a stopped generation
                # doesn't run inference for another chunk
                if stop_event.is_set():
                    return
                # Voice and speed changes apply from the next sentence
                new_voice = self.voice
                if engine.voice_language(new_voice) == language:
                    voice = new_voice
                speed = self.speed
                spoken = spoken_text(sentence)
                part = word = 0
                if index == 0 and resume is not None:
                    part, word = resume
                    spoken = " ".join(spoken.split()[word:])
                    if not spoken:
                        continue
                generator = self._synthesize(engine, spoken, voice, speed, stop_event)

                for chunk in self._chunks(generator, engine):
                    if stop_event.is_set():
                        return

                    if self.verbose:
                        console.print(f"[dim]Generated: {chunk.text[:30]}...[/]")
                    trimed_audio, words = self._prepare(engine, chunk, speed)
                    duration = len(trimed_audio) / SAMPLE_RATE
                    count = len(chunk.text.split())
                    info = ChunkInfo(
                        part, words, duration, speed, generation, voice, word, count
                    )
                    part += 1
                    word += count
                    # Tag each chunk with its sentence so the GUI highlights
                    # the right one when a sentence yields several chunks.
                    if not put_unless_stopped(
                        audio_queue, (first + index, trimed_audio, info), stop_event
                    ):
                        return
                    if stop_event.is_set():
                        return

            put_unless_stopped(audio_queue, GenerationEnd(generation), stop_event)
        except Exception as e:
            console.print(f"[bold red]Generation error:[/] {str(e)}")
            if result is not None and result.get("error") is None:
                result["error"] = f"Generation error: {e}"
            # Ensure playback thread exits
            put_unless_stopped(audio_queue, GenerationEnd(generation), stop_event)

    def generate_audio_file(
        self,
        text: list | str,
        output_file="Output.wav",
        on_progress: Callable[[int, int], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> bool:
        """Generate audio file, return True if it was saved

        on_progress, when given, gets (sentences done, total) in place of the
        console progress bar; setting stop_event cancels the export.
        """
        out = None
        # Written aside and moved over output_file once complete, so a failed
        # or interrupted export never leaves a cut-off file in its place
        part = partial_path(output_file)
        saved = False
        # Why the export failed, None if it was saved or cancelled
        self.export_error = None
        # Taken together, so a voice change during an export doesn't mix voices
        stop_event, engine, voice, speed = self._start_export(stop_event)
        try:
            with (
                Progress(
                    SpinnerColumn("dots", style="yellow", speed=0.8),
                    TextColumn("[bold yellow]{task.description}"),
                    BarColumn(pulse_style="yellow", complete_style="blue"),
                    TimeElapsedColumn(),
                )
                if on_progress is None
                else nullcontext()
            ) as progress:
                task = None
                if progress is not None:
                    task = progress.add_task(
                        f"[bold yellow]Generating {output_file}",
                        total=None,
                    )

                # Each chunk is written as it comes, so the whole audio is
                # never held in memory
                sentences = [text] if isinstance(text, str) else text
                for done, sentence in enumerate(sentences):
                    if stop_event.is_set():
                        return False
                    if on_progress is not None:
                        on_progress(done, len(sentences))
                    generator = self._synthesize(
                        engine, spoken_text(sentence), voice, speed, stop_event
                    )

                    for chunk in self._chunks(generator, engine):
                        trimed_audio, _ = self._prepare(
                            engine, chunk, speed, words=False
                        )
                        if out is None:
                            out = sf.SoundFile(part, "w", SAMPLE_RATE, 1, format="WAV")
                        out.write(trimed_audio)

                # A stop can end the last sentence's stream early
                if stop_event.is_set():
                    return False
                if out is None:
                    self.export_error = "No audio was generated"
                    console.print("[bold red]Error:[/] No audio was generated")
                    return False
                out.close()
                os.replace(part, output_file)
                saved = True

                if progress is not None:
                    progress.update(
                        task,
                        completed=1,
                        total=1,
                        description=f"[bold green]Saved to {output_file}[/]",
                    )
                else:
                    on_progress(len(sentences), len(sentences))
            return True

        except Exception as e:
            self.export_error = str(e) or type(e).__name__
            console.print(f"[bold red]Generation error:[/] {str(e)}")
            return False
        finally:
            if out is not None:
                out.close()
            if not saved:
                discard_partial(part)
            self._export_ended(stop_event)
            release_memory()

    def generate_srt_timed_audio(self, srt_file: str, output_file="Output.wav") -> bool:
        """Generate timed audio based on SRT subtitle file, return True if it was saved"""
        # Written aside and moved over output_file once complete
        part = partial_path(output_file)
        saved = False
        stop_event, engine, voice, speed = self._start_export(None)
        nltk_language = self.nltk_language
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
                        if stop_event.is_set():
                            return False
                        # Split text into sentences for better processing
                        # A subtitle's line breaks are layout, not sentence ends
                        sentences = split_text_to_sentences(
                            entry.text, nltk_language, lines=False
                        )

                        # Generate audio for this entry
                        entry_audio_chunks = []
                        for sentence in sentences:
                            generator = self._synthesize(
                                engine, sentence, voice, speed, stop_event
                            )

                            for chunk in self._chunks(generator, engine):
                                trimmed_audio, _ = self._prepare(
                                    engine, chunk, speed, words=False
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

                    if stop_event.is_set():
                        return False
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
            self._export_ended(stop_event)
            release_memory()

    def play_audio(
        self,
        on_sentence: Callable[[int], None] | None = None,
        result=None,
        stop_event: threading.Event | None = None,
        audio_queue: queue.Queue | None = None,
        session: Session | None = None,
    ) -> None:
        """Play audio chunks from the queue, a failure is put in result["error"]

        on_sentence is called from this thread with a chunk's sentence index
        (and its ChunkInfo, when it has one) when the chunk starts, so it must
        only hand them over (the GUI emits a Qt signal).
        """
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
                    if session is not None and session.drop_newer:
                        for _ in range(min(session.drop_newer, len(history))):
                            history.pop()
                        session.drop_newer = 0
                    back_number = self.back_number = min(self.back_number, len(history))
                if back_number > 0:
                    item = history[-back_number]
                    if session is not None and self._stale(item):
                        # Made with an older voice or speed: made again from it
                        for _ in range(back_number):
                            history.pop()
                        with self.lock:
                            self.back_number = 0
                        info = item[2]
                        self._restart(session, item[0], (info.part, info.first_word))
                        continue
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
                    if isinstance(item, GenerationEnd):
                        if session is None or item.generation == session.generation:
                            break
                        # The end of a replaced generation
                        continue
                    if not self._take(session, item):
                        # Made before a voice or speed change, so made again
                        continue
                    history.append(item)

                # (sentence, audio) or (sentence, audio, ChunkInfo)
                audio = item[1]
                if session is not None and back_number > 0:
                    with self.lock:
                        session.playing = item[0]
                        session.playing_info = item[2] if len(item) > 2 else None
                if self.verbose:
                    console.print("[dim]Playing chunk...[/dim]")

                self.audio_player.play(audio)
                if on_sentence is not None:
                    on_sentence(*item[:1], *item[2:])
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
                    # Woken as soon as the clip ends, so the next follows at once
                    self.audio_player.wait(0.2)
                if stopped:
                    break

                with self.lock:
                    if not self.back.is_set() and self.back_number > 0:
                        self.back_number -= 1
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
        return "paused" if self.paused else "playing"

    @property
    def paused(self) -> bool:
        """Whether playback is held, also before the next speak() starts it"""
        return self.audio_player is not None and not self.audio_player.playing

    def wait_until_idle(self, timeout: float | None) -> bool:
        """Wait for the last speak()'s threads to end (None: no limit); True if they did"""
        deadline = None if timeout is None else time.monotonic() + timeout
        # Indexed, as regenerate() can add a thread while this waits
        index = 0
        while index < len(self._threads):
            wait = None if deadline is None else max(0.0, deadline - time.monotonic())
            self._threads[index].join(wait)
            index += 1
        return not self.is_active()

    def _take(self, session: Session | None, item) -> bool:
        """Mark a queued chunk as playing, False if a newer generation replaced it

        Done under the lock regenerate() reads it with, so a chunk is either
        played and read on from, or dropped and made again: never both.
        """
        if session is None:
            return True
        with self.lock:
            if len(item) > 2 and item[2].generation != session.generation:
                return False
            session.playing = item[0]
            session.playing_info = item[2] if len(item) > 2 else None
        return True

    def _stale(self, item) -> bool:
        """Whether a played chunk was made with another voice or speed of the same language

        After a language change the text was split for the old language, so
        its audio is replayed as it was.
        """
        if len(item) < 3 or not item[2].voice:
            return False
        info = item[2]
        if self.engine.voice_language(info.voice) != self.language:
            return False
        return info.voice != self.voice or info.speed != self.speed

    def regenerate(self) -> bool:
        """Make the audio again after the chunk playing, with the current voice and speed

        Queued chunks made with the old ones are dropped; the chunk playing
        now is finished, and reading goes on from its next chunk (or the next
        sentence). False if nothing is being read.
        """
        session = self.session
        if session is None:
            return False
        return self._restart(session)

    @staticmethod
    def _after_playing(session: Session) -> tuple[int, tuple[int, int] | None]:
        """(sentence, resume) just after the chunk playing, called under the lock"""
        first, info = session.playing, session.playing_info
        if first is None:
            return 0, None
        if info is not None and not (info.word_count or info.first_word):
            # A streamed piece that said no word yet: the sentence is read again
            return first, None
        # A streamed piece may say no word, then its sentence goes on at its first
        if info is not None:
            end = info.first_word + info.word_count
            words = len(spoken_text(session.sentences[first]).split())
            if end < words:
                return first, (info.part + 1, end)
        return first + 1, None

    def _restart(
        self,
        session: Session,
        first: int | None = None,
        resume: tuple[int, int] | None = None,
    ) -> bool:
        """Replace the session's generation with one from sentence first (and resume)

        first None reads on after the chunk playing.
        """
        with self.lock:
            if session.ended or session.stop_event.is_set():
                return False
            if first is None:
                first, resume = self._after_playing(session)
            if self.back_number > 0:
                # Going back: the chunks after the one replayed are made again
                session.drop_newer = self.back_number - 1
                self.back_number = 0
            old_thread, old_stop = session.gen_thread, session.gen_stop
            old_stop.set()
            session.generation += 1
            generation = session.generation
            gen_stop = session.gen_stop = threading.Event()
            # The old generator puts nothing more once old_stop is set (it is
            # checked under the queue's lock); this also wakes it if waiting
            clear_queue(session.audio_queue)

        def restart() -> None:
            # Two generations never share the engine
            if old_thread is not None:
                old_thread.join()
            if session.stop_event.is_set() or gen_stop.is_set():
                return
            self.generate_audio(
                session.sentences[first:],
                AnyEvent(session.stop_event, gen_stop),
                session.audio_queue,
                session.result,
                first,
                generation,
                # From the first word, the sentence is read again from its start
                resume if resume and resume[1] > 0 else None,
            )

        thread = session.gen_thread = threading.Thread(target=restart, daemon=True)
        self._threads.append(thread)
        thread.start()
        return True

    def chunk_position(self) -> float | None:
        """Seconds of the playing chunk heard so far, None between chunks"""
        player = self.audio_player
        return None if player is None else player.position()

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
        """Pause playback, also one that is about to start"""
        if self.audio_player is None:
            # Created early so a pause before the first chunk is kept
            self.audio_player = AudioPlayer(SAMPLE_RATE)
        self.audio_player.pause()

    def resume_playback(self) -> None:
        """Resume playback."""
        if self.audio_player is not None:
            self.audio_player.resume()

    def speak(
        self,
        text: str | list,
        console_mode=True,
        on_sentence: Callable[[int], None] | None = None,
        start_paused=False,
        stop_event: threading.Event | None = None,
    ) -> bool:
        """Start TTS generation and playback, False if the playback failed.

        stop_event, when given, stops this session; a caller that makes it
        before calling can stop the session before speak() starts it.
        """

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
        if stop_event is None:
            stop_event = threading.Event()
        self.stop_event = stop_event
        audio_queue = self.audio_queue = queue.Queue(maxsize=MAX_QUEUED_CHUNKS)

        # Per call, so an older playback that is still ending can't change it
        result = {"error": None}
        sentences = [text] if isinstance(text, str) else list(text)
        session = self.session = Session(sentences, stop_event, audio_queue, result)
        gen_thread = session.gen_thread = threading.Thread(
            target=self.generate_audio,
            args=(
                sentences,
                AnyEvent(stop_event, session.gen_stop),
                audio_queue,
                result,
            ),
            daemon=True,
        )
        play_thread = threading.Thread(
            target=self.play_audio,
            args=(on_sentence, result, stop_event, audio_queue, session),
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
            # Nothing reads the queue now, so a late regenerate() must end too
            with self.lock:
                session.ended = True
                session.gen_stop.set()
            # regenerate() may have replaced the generation meanwhile
            self.wait_until_idle(None)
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
