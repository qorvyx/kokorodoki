"""Pocket TTS (Kyutai) behind the engine protocol: GPU or CPU, a model per language, voice cloning"""

import atexit
import queue
import threading
from bisect import bisect_right
from collections.abc import Callable, Iterator
from itertools import accumulate
from pathlib import Path

import numpy as np
import torch

# Importing pocket_tts sets torch to one thread for the whole process, which
# would slow Kokoro on CPU; the count is put back
_threads = torch.get_num_threads()
try:
    from pocket_tts import TTSModel, export_model_state
    from pocket_tts.default_parameters import (
        DEFAULT_NOISE_CLAMP,
        DEFAULT_SAMPLER_DECODE_STEPS,
    )
    from pocket_tts.utils.config import CONFIGS_DIR, load_config
finally:
    torch.set_num_threads(_threads)

from kokorodoki.config import console  # noqa: E402
from kokorodoki.engines import ENGINES, USER_PREFIX  # noqa: E402
from kokorodoki.engines import voices as store  # noqa: E402
from kokorodoki.engines.base import (  # noqa: E402
    Chunk,
    CloningUnavailable,
    Voice,
)
from kokorodoki.memory import release_memory  # noqa: E402
from kokorodoki.ocr import free_cuda_cache, is_cuda_oom  # noqa: E402

# Weights of one language, Mimi codec included
DOWNLOAD_MB = 219
# A recording is read this far; the model uses the first 30 s
READ_SECONDS = 32
# Most text tokens Pocket TTS reads in one go (its own MAX_TOKEN_PER_CHUNK)
PIECE_TOKENS = 50
# Streamed audio is cut into pieces at a pause after this long, or at the most
PIECE_SECONDS = 1.0
PIECE_MAX_SECONDS = 4.0
# A part's first piece is cut sooner, so playback starts without a long wait
FIRST_SECONDS = 0.5
FIRST_MAX_SECONDS = 1.5
# A frame this much quieter than the loudest one so far is a pause
QUIET = 0.1
# One use of a model at a time: a stream runs on in its own thread
MODEL_LOCK = threading.RLock()
# Stop events of the streams running or waiting for MODEL_LOCK
_STREAMS: set = set()
# Threads making a stream's frames, waited for at exit
_PRODUCERS: set = set()
# Seconds a stopped generation thread is waited for
STOP_TIMEOUT = 10
# Seconds between checks of the player's stop while a frame is being made
STOP_POLL = 0.05
# Seconds of audio per character of text, learnt as it reads; shares words over pieces
PACE = 0.055
GATED_REPO = "kyutai/pocket-tts"
ACCESS_URL = f"https://huggingface.co/{GATED_REPO}"
CONSENT = (
    "Only copy your own voice, or the voice of someone who gave you clear "
    "permission. Never use it to pretend to be someone or to make recordings "
    "that pass as real (Kyutai's terms for Pocket TTS forbid both)."
)


def share_words(text: str, parts: list[str]) -> list[str]:
    """text's own words shared out over the parts it was split into, by their word counts"""
    words = text.split()
    counts = [len(part.split()) for part in parts]
    total = sum(counts)
    if not total:
        counts, total = [1] * len(parts), len(parts)
    shared, at, seen = [], 0, 0
    for count in counts:
        seen += count
        end = round(len(words) * seen / total)
        shared.append(" ".join(words[at:end]))
        at = end
    return shared


def group_words(
    frames: Iterator[np.ndarray], text: str, pace: float, rate: int
) -> Iterator[tuple[np.ndarray, str, bool, bool, float]]:
    """(audio, words, first, last, seconds) pieces of a part, cut at pauses"""
    # A piece ends at the first quiet frame after PIECE_SECONDS (FIRST_SECONDS for
    # the first), or at the quietest one by PIECE_MAX_SECONDS; the silence after a
    # cut and a short tail stay with it. Words follow the audio: a word is said
    # once the seconds so far reach its middle at pace seconds per character
    words = text.split()
    ends = list(accumulate(len(word) + 1 for word in words))
    middles = [end - (len(word) + 1) / 2 for end, word in zip(ends, words, strict=True)]
    # Frames of the piece being made, with their level
    piece: list = []
    heard = loudest = told = 0
    # A cut piece waiting for the next frame, or for speech after its pause
    ready: list | None = None
    first = True

    def cut(count: int) -> list:
        taken = [f for f, _ in piece[:count]]
        del piece[:count]
        return taken

    def release(final: bool):
        nonlocal ready, first, told, heard
        audio = np.concatenate(ready)
        heard += len(audio)
        if final:
            end = len(words)
        else:
            reached = bisect_right(middles, heard / rate / max(pace, 1e-6))
            # Each piece says a word while one is left for the last
            end = max(told, min(max(reached, told + 1), len(words) - 1))
        out = (audio, " ".join(words[told:end]), first, final, len(audio) / rate)
        first, told, ready = False, end, None
        return out

    for frame in frames:
        level = float(np.sqrt(np.mean(frame**2))) if len(frame) else 0.0
        loudest = max(loudest, level)
        quiet = level < QUIET * loudest
        if ready is not None and quiet and not piece:
            ready.append(frame)
            continue
        piece.append((frame, level))
        size = sum(len(f) for f, _ in piece)
        if ready is not None and (first or size >= PIECE_SECONDS * rate / 2):
            # Sent once the next piece is long enough not to be a tail; the
            # first at once, so a sentence starts quickly
            yield release(False)
        if ready is not None:
            continue
        least, most = (
            (FIRST_SECONDS, FIRST_MAX_SECONDS)
            if first
            else (PIECE_SECONDS, PIECE_MAX_SECONDS)
        )
        if quiet and size >= least * rate:
            ready = cut(len(piece))
        elif size >= most * rate:
            skip = int(least * rate / max(1, len(frame)))
            levels = [lvl for _, lvl in piece[skip:]]
            ready = cut(skip + int(np.argmin(levels)) + 1 if levels else len(piece))
    size = sum(len(f) for f, _ in piece)
    if ready is not None and size < PIECE_SECONDS * rate / 2:
        # A short tail goes with the piece before it
        ready += cut(len(piece))
        yield release(True)
        return
    if ready is not None:
        yield release(not piece)
    if piece:
        ready = cut(len(piece))
        yield release(True)


def stop_streams() -> None:
    """Stop every running stream; MODEL_LOCK is free once their generation ends"""
    for stop in list(_STREAMS):
        stop.set()


@atexit.register
def end_streams() -> None:
    """Stop the streams and wait for their threads, which crash torch if still running at exit"""
    stop_streams()
    for producer in list(_PRODUCERS):
        producer.join(STOP_TIMEOUT)


def access_steps(has_token: bool) -> str:
    """How to get the gated weights that copy a voice"""
    if has_token:
        return (
            f"Your Hugging Face token can't open {GATED_REPO} yet: accept the terms "
            f"at {ACCESS_URL} with the same account, then run !clone again."
        )
    return (
        "Copying a voice needs Kyutai's gated Pocket TTS weights. "
        f"1. Open {ACCESS_URL}, sign in and accept the terms. "
        "2. Run `hf auth login` (or set HF_TOKEN); hf comes with huggingface_hub: "
        "`uvx --from huggingface_hub hf auth login`, or `.venv/bin/hf` in a checkout. "
        f"3. Run !clone again: it offers to download the cloning weights "
        f"({DOWNLOAD_MB} MB per language) once."
    )


def has_token() -> bool:
    """Whether a Hugging Face token is set up (HF_TOKEN or `hf auth login`)"""
    from huggingface_hub import get_token

    return get_token() is not None


def _hf_file(path: str) -> tuple[str, str, str | None]:
    """(repo, filename, revision) of an hf://repo/file@revision path"""
    path = path.removeprefix("hf://")
    path, _, revision = path.partition("@")
    parts = path.split("/")
    return "/".join(parts[:2]), "/".join(parts[2:]), revision or None


def _cached(path: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    repo, filename, revision = _hf_file(path)
    return isinstance(try_to_load_from_cache(repo, filename, revision=revision), str)


def _config(model_name: str):
    return load_config(CONFIGS_DIR / f"{model_name}.yaml")


def model_revision(model_name: str) -> str:
    """The revision of a language's cloning weights, stored with each cloned voice"""
    return _hf_file(_config(model_name).weights_path or "")[2] or ""


# Set by the GUI when the user wants to copy voices: a language never
# downloaded yet then fetches the cloning weights straight away
_cloning_wanted = False


def set_cloning_wanted(wanted: bool) -> None:
    """Whether a first download should fetch the cloning weights (needs a token)"""
    global _cloning_wanted
    _cloning_wanted = wanted


def gated_cached(model_name: str) -> bool:
    """Whether the cloning weights of a language are in the HF cache"""
    config = _config(model_name)
    return config.weights_path is not None and _cached(config.weights_path)


def wants_gated(model_name: str) -> bool:
    """The gated weights if they are downloaded already, else the ungated ones

    The gated ones are only fetched when cloning is asked for
    (enable_cloning, or set_cloning_wanted before a language's first
    download), so the 219 MB are never on disk twice unasked.
    """
    if gated_cached(model_name):
        return True
    return _cloning_wanted and not ungated_cached(model_name) and has_token()


def ungated_cached(model_name: str) -> bool:
    """Whether the ungated weights of a language are in the HF cache"""
    path = _config(model_name).weights_path_without_voice_cloning
    return bool(path) and _cached(path)


def delete_ungated(model_name: str) -> int:
    """Delete the ungated weights of a language from the HF cache, return bytes freed

    Only that model file goes: the repo's other files (the predefined voices,
    which the gated weights use too) stay.
    """
    from huggingface_hub import scan_cache_dir

    path = _config(model_name).weights_path_without_voice_cloning
    if not path:
        return 0
    repo_id, filename, _ = _hf_file(path)
    repo = next((r for r in scan_cache_dir().repos if r.repo_id == repo_id), None)
    if repo is None:
        return 0
    files = [f for rev in repo.revisions for f in rev.files]
    doomed = [f for f in files if f.file_path.as_posix().endswith(filename)]
    kept_blobs = {f.blob_path for f in files if f not in doomed}
    freed = 0
    for file in doomed:
        # A symlink to a blob, or (Windows without symlinks) the file itself
        targets = [] if file.file_path.is_symlink() else [file.file_path]
        if file.blob_path not in kept_blobs:
            targets.append(file.blob_path)
        for target in dict.fromkeys(targets):
            if target.exists() and not target.is_symlink():
                freed += target.stat().st_size
                target.unlink()
        file.file_path.unlink(missing_ok=True)
    return freed


def load_model(model_name: str, gated: bool):
    """Load a language's model, the cloning weights or the ungated ones"""
    if gated:
        # Falls back to the ungated weights by itself if access is refused
        return TTSModel.load_model(language=model_name)
    origin = CONFIGS_DIR / f"{model_name}.yaml"
    config = load_config(origin)
    if config.weights_path_without_voice_cloning:
        config = config.model_copy(
            update={"weights_path": config.weights_path_without_voice_cloning}
        )
    model = TTSModel._from_pydantic_config_with_weights(
        config,
        config.default_temperature,
        DEFAULT_SAMPLER_DECODE_STEPS,
        DEFAULT_NOISE_CLAMP,
        config.default_eos_threshold,
        origin=origin,
    )
    model.has_voice_cloning = False
    return model


def read_reference(path: Path) -> tuple[np.ndarray, int]:
    """The first READ_SECONDS of a recording, mono float32, and its rate"""
    import soundfile as sf

    with sf.SoundFile(path) as file:
        rate = file.samplerate
        audio = file.read(int(READ_SECONDS * rate), dtype="float32", always_2d=True)
    return audio.mean(axis=1), rate


def to_model_rate(audio: np.ndarray, rate: int, model_rate: int) -> np.ndarray:
    """Mono audio resampled for the model, cut at store.MAX_REFERENCE_SECONDS"""
    audio = audio[: int(store.MAX_REFERENCE_SECONDS * rate)]
    if rate != model_rate:
        import soxr

        audio = soxr.resample(audio, rate, model_rate)
    return np.ascontiguousarray(audio, dtype=np.float32)


class PocketEngine:
    """Pocket TTS: one model per language; voices are model states"""

    id = "pocket"
    name = "Pocket TTS"
    sample_rate = 24000
    # No speed input: the player stretches the audio
    supports_speed = False
    supports_cloning = True
    # Streams take MODEL_LOCK, not the player's infer_lock
    locks_itself = True
    # synthesize takes the player's stop event, so a stop ends the piece being made
    takes_stop = True

    def __init__(
        self,
        device: str | None = None,
        model=None,
        language: str | None = None,
        root: str | Path | None = None,
    ):
        # None picks CUDA when torch sees a GPU; "cpu" after the GPU ran out of memory
        self.requested_device = device
        self.model = model
        self.language = language
        # Voice store folder, None for the user data folder
        self.root = root
        self.states: dict[str, object] = {}
        # The device the voice states were made on, None before the first
        self._states_on: str | None = None
        self.model_lock = MODEL_LOCK
        self.pace = PACE

    @property
    def device(self) -> str:
        """The device the loaded model runs on, else the one it would load on"""
        on = getattr(self.model, "device", None)
        if on is not None:
            return torch.device(on).type
        return self._wanted_device()

    def _wanted_device(self) -> str:
        if self.requested_device == "cpu" or not torch.cuda.is_available():
            return "cpu"
        return "cuda"

    def _place(self, model):
        """model moved to the wanted device; on CPU if the GPU is out of memory

        pocket_tts loads on CPU (Mimi too); TTSModel.to moves all of it.
        """
        if model is None or self._wanted_device() == "cpu":
            return model
        try:
            return model.to("cuda")
        except Exception as e:
            if not is_cuda_oom(e):
                raise
        self._gpu_out_of_memory(model)
        return model

    def _gpu_out_of_memory(self, model=None) -> None:
        """Move to the CPU for good: voice states are rebuilt there"""
        console.print("[yellow]Pocket TTS ran out of GPU memory, reading on the CPU[/]")
        self.requested_device = "cpu"
        self.states = {}
        model = model if model is not None else self.model
        if model is not None:
            model.to("cpu")
        free_cuda_cache()

    def _follow_model(self) -> None:
        """Catch up when an engine sharing the model moved it to the CPU"""
        if self.model is None:
            return
        on = self.device
        if self._states_on is not None and on != self._states_on:
            self.states = {}
        self._states_on = on
        if on == "cpu":
            self.requested_device = "cpu"

    def _on_device(self, run: Callable):
        """run(), again on the CPU if the GPU runs out of memory"""
        try:
            return run()
        except Exception as e:
            if self.device != "cuda" or not is_cuda_oom(e):
                raise
        self._gpu_out_of_memory()
        return run()

    @property
    def model_name(self) -> str | None:
        return ENGINES[self.id].model(self.language) if self.language else None

    @property
    def can_clone(self) -> bool:
        return bool(getattr(self.model, "has_voice_cloning", False))

    def load(
        self, language: str, on_status: Callable[[str], None] | None = None
    ) -> None:
        """Load the model of a language, downloading it on first use"""
        model_name = ENGINES[self.id].model(language)
        if model_name is None:
            raise ValueError(f"Pocket TTS doesn't read language '{language}'")
        if on_status is not None:
            on_status(
                f"Loading Pocket TTS {model_name.title()} "
                f"({DOWNLOAD_MB} MB download on first use)…"
            )
        self.model = self._place(load_model(model_name, wants_gated(model_name)))
        self.language = language
        self.states = {}
        if self.model.sample_rate != self.sample_rate:
            self.sample_rate = self.model.sample_rate

    def unload(self) -> None:
        stop_streams()
        with self.model_lock:
            self.model = None
            self.states = {}
        release_memory()
        free_cuda_cache()

    def languages(self) -> list[str]:
        return list(ENGINES[self.id].languages)

    def _user_voices(self, language: str | None) -> list[Voice]:
        info = ENGINES[self.id]
        found = []
        for voice in store.list_voices(self.id, root=self.root):
            languages = [lang for lang, model in info.models if model == voice.group]
            # A folder no Pocket model has (renamed or from a newer version)
            if not languages:
                continue
            if language is not None and language not in languages:
                continue
            shown = language or (
                self.language if self.language in languages else languages[0]
            )
            found.append(Voice(USER_PREFIX + voice.slug, voice.name, shown, True))
        return found

    def voices(self, language: str | None = None) -> list[Voice]:
        """Built-in voices (they read every language), then the user's of that language"""
        shown = language or self.language or self.languages()[0]
        built_in = [
            Voice(v, v.replace("_", " ").title(), shown)
            for v in ENGINES[self.id].voices
        ]
        return built_in + self._user_voices(language)

    def voice_language(self, voice: str) -> str | None:
        """The current language for a voice it reads, a cloned voice's own otherwise"""
        if voice in ENGINES[self.id].voices:
            return self.language
        if not voice.startswith(USER_PREFIX):
            return None
        groups = store.voice_groups(self.id, voice.removeprefix(USER_PREFIX), self.root)
        if self.model_name in groups:
            return self.language
        own = [lang for lang, model in ENGINES[self.id].models if model in groups]
        return own[0] if own else None

    def needs_new_model(self, language: str) -> bool:
        """Whether reading language loads another model"""
        return ENGINES[self.id].model(language) != self.model_name

    def fresh_for(self, language: str) -> "PocketEngine | None":
        """An unloaded engine if the language needs another model, None if it shares this one

        The player then stops the reading and swaps models, so two are
        never in memory at once.
        """
        if not self.needs_new_model(language):
            return None
        self._follow_model()
        return PocketEngine(self.requested_device, None, None, self.root)

    def enable_cloning(self, on_status: Callable[[str], None] | None = None) -> None:
        """Reload the current language with the gated weights (a 219 MB download)"""
        if not has_token():
            raise CloningUnavailable(access_steps(False))
        if self.can_clone:
            return
        model_name = self.model_name
        if on_status is not None:
            on_status(
                f"Downloading the Pocket TTS {model_name.title()} cloning weights "
                f"({DOWNLOAD_MB} MB)…"
            )
        stop_streams()
        with self.model_lock:
            # The ungated model goes first, so only one is in memory
            self.model = None
            self.states = {}
            release_memory()
            free_cuda_cache()
            try:
                model = self._place(load_model(model_name, True))
            except BaseException:
                # Never left without a model: the weights it had come back
                self.model = self._place(load_model(model_name, False))
                raise
            self.model = model
        if not self.can_clone:
            raise CloningUnavailable(access_steps(True))

    def ungated_copy(self) -> bool:
        """Whether the cloning weights are loaded and the ungated copy is still on disk"""
        return (
            self.can_clone and bool(self.model_name) and ungated_cached(self.model_name)
        )

    def delete_ungated_copy(self) -> int:
        """Delete the ungated copy of the current language, return bytes freed"""
        return delete_ungated(self.model_name) if self.model_name else 0

    def delete_user_voice(self, voice: str) -> bool:
        """Delete a cloned voice of the current language, False if there is none"""
        found = store.find_voice(
            self.id, voice.removeprefix(USER_PREFIX), self.model_name, self.root
        )
        if not voice.startswith(USER_PREFIX) or found is None:
            return False
        store.delete_voice(found)
        self.states.pop(voice, None)
        return True

    def with_language(self, language: str) -> "PocketEngine":
        """The engine for another language; English variants share the model"""
        info = ENGINES[self.id]
        self._follow_model()
        if info.model(language) == self.model_name:
            return PocketEngine(self.requested_device, self.model, language, self.root)
        engine = PocketEngine(self.requested_device, None, None, self.root)
        engine.load(language)
        return engine

    def _state(self, voice: str):
        """A voice's model state, loaded once"""
        self._follow_model()
        state = self.states.get(voice)
        if state is not None:
            return state
        if voice.startswith(USER_PREFIX):
            found = store.find_voice(
                self.id, voice.removeprefix(USER_PREFIX), self.model_name, self.root
            )
            if found is None:
                raise ValueError(f"No voice {voice} for {self.model_name}")
            revision = model_revision(self.model_name)
            if found.meta.get("model_revision") != revision and self.can_clone:
                # Made with other weights: rebuilt from its reference clip
                state = self.model.get_state_for_audio_prompt(
                    found.reference_path, truncate=True
                )
                store.replace_state(
                    found, lambda path: export_model_state(state, path), revision
                )
            else:
                state = self.model.get_state_for_audio_prompt(found.state_path)
        elif voice in ENGINES[self.id].voices:
            state = self.model.get_state_for_audio_prompt(voice)
        else:
            raise ValueError(f"Pocket TTS has no voice '{voice}'")
        self.states[voice] = state
        return state

    def fetch_voice(self, voice: str) -> None:
        """Download a voice's state now (for --setup)"""
        self._state(voice)

    def pieces(self, text: str) -> list[str]:
        """The parts Pocket TTS reads one at a time, as its own generate_audio splits them"""
        model = self.model
        try:
            from pocket_tts.models.text_chunking import split_into_best_sentences

            tokenizer = model.flow_lm.conditioner.tokenizer
        except (ImportError, AttributeError):
            return [text]
        return split_into_best_sentences(
            tokenizer,
            text,
            PIECE_TOKENS,
            model.pad_with_spaces_for_short_inputs,
            model.remove_semicolons,
            append_terminal_punctuation=model.append_terminal_punctuation,
            capitalize_first_letter=model.capitalize_first_letter,
            replace_characters=model.replace_characters,
        ) or [text]

    def synthesize(
        self, text: str, voice: str, speed: float, stop=None
    ) -> Iterator[Chunk]:
        """Chunks of about a second as the audio is made, read at speed 1; the player stretches them

        stop, an event, ends the stream within a frame once it is set.
        """
        if self.model is None:
            raise RuntimeError("Pocket TTS is not loaded")
        if not text.strip():
            return
        parts = self.pieces(text)
        last = len(parts) - 1
        for number, (part, words) in enumerate(
            zip(parts, share_words(text, parts), strict=True)
        ):
            pace, seconds = self.pace, 0.0
            for audio, said, first, final, length in group_words(
                self._frames(part, voice, stop), words, pace, self.sample_rate
            ):
                if stop is not None and stop.is_set():
                    return
                seconds += length
                yield Chunk(
                    audio,
                    said,
                    None,
                    trim_start=first and number == 0,
                    trim_end=final and number == last,
                )
            characters = len(words) + 1
            if words.strip() and seconds:
                # Learnt from each part, for sharing the next one's words
                self.pace = pace + (seconds / characters - pace) / 2

    def _frames(self, part: str, voice: str, outer=None) -> Iterator[np.ndarray]:
        """A part's audio frames as they are made; on the CPU if the GPU runs out

        A part cut off by running out of memory is not made again (a second
        run says it differently, so it can't be joined): it ends there, and
        the next parts are read on the CPU.
        """
        sent = False
        while True:
            frames: queue.Queue = queue.Queue()
            stop = threading.Event()
            producer = None
            _STREAMS.add(stop)
            try:
                with self.model_lock:
                    state = self._state(voice)
                producer = threading.Thread(
                    target=self._produce, args=(part, state, frames, stop), daemon=True
                )
                producer.start()
                while True:
                    try:
                        frame = frames.get(timeout=STOP_POLL)
                    except queue.Empty:
                        if outer is not None and outer.is_set():
                            return
                        continue
                    if frame is None or (outer is not None and outer.is_set()):
                        return
                    if isinstance(frame, BaseException):
                        raise frame
                    sent = True
                    yield frame
            except Exception as e:
                if self.device != "cuda" or not is_cuda_oom(e):
                    raise
                # The error's traceback holds the producer's GPU tensors, and
                # state the voice's: both dropped before the cache is freed
                e.__traceback__ = None
                frame = state = None
            finally:
                stop.set()
                _STREAMS.discard(stop)
                if producer is not None:
                    # Its frame locals hold GPU tensors until it returns
                    producer.join(STOP_TIMEOUT)
            # The producer ended its generation before reporting the error
            with self.model_lock:
                self._gpu_out_of_memory()
            if sent:
                console.print("[yellow]Part of the sentence was lost to it[/]")
                return

    def _produce(self, part: str, state, frames: queue.Queue, stop) -> None:
        """Thread: put a part's frames in frames, then None; the model is used by one at a time"""
        _PRODUCERS.add(threading.current_thread())
        error = None
        try:
            with self.model_lock:
                model = self.model
                before = set(threading.enumerate())
                try:
                    if stop.is_set() or model is None:
                        return
                    for frame in model.generate_audio_stream(state, part, stop=stop):
                        audio = frame.detach().cpu().numpy().reshape(-1)
                        frames.put(audio.astype(np.float32, copy=False))
                except BaseException as e:
                    stop.set()
                    error = e
                finally:
                    # pocket_tts's own threads may still use the model, even after a normal end
                    for thread in set(threading.enumerate()) - before:
                        target = getattr(thread, "_target", None)
                        if getattr(target, "__module__", "").startswith("pocket_tts"):
                            thread.join(STOP_TIMEOUT)
        finally:
            if error is not None:
                frames.put(error)
            frames.put(None)
            _PRODUCERS.discard(threading.current_thread())

    def clone(
        self,
        audio_path: Path,
        name: str,
        language: str,
        consent: bool = False,
        source: str = "file",
    ) -> Voice:
        """Make and store a voice from a recording of one speaker (10-30 s)"""
        if not consent:
            raise ValueError("A voice is only copied with the speaker's consent")
        if self.model is None:
            raise RuntimeError("Pocket TTS is not loaded")
        if not self.can_clone:
            if not has_token():
                raise CloningUnavailable(access_steps(False))
            raise CloningUnavailable(
                "The cloning weights aren't loaded: enable_cloning() downloads them"
            )
        if ENGINES[self.id].model(language) != self.model_name:
            raise ValueError("Load the language first, a voice is made per language")
        reference, rate = read_reference(Path(audio_path))
        prompt = torch.from_numpy(to_model_rate(reference, rate, self.sample_rate))[
            None
        ]
        with self.model_lock:
            state = self._on_device(
                lambda: self.model.get_state_for_audio_prompt(prompt)
            )
        saved = store.save_voice(
            self.id,
            self.model_name,
            name,
            language,
            lambda path: export_model_state(state, path),
            reference,
            rate,
            source=source,
            revision=model_revision(self.model_name),
            consent=consent,
            root=self.root,
        )
        voice_id = USER_PREFIX + saved.slug
        self._follow_model()
        self.states[voice_id] = state
        return Voice(voice_id, saved.name, language, True)
