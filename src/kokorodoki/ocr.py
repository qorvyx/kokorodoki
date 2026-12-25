"""Image to text with EasyOCR: the lazy reader, result cleanup and the OCR job"""

import gc
import sys
import threading
from dataclasses import dataclass

from kokorodoki.config import console


def get_easyocr_language_map() -> dict[str, str]:
    """Return the available languages for EasyOCR"""
    return {
        "a": "en",
        "b": "en",
        "e": "es",
        "f": "fr",
        "h": "hi",
        "i": "it",
        "p": "pt",
        "j": "ja",
        "z": "ch_sim",
        "de": "de",
        "nl": "nl",
    }


def get_easyocr_languages(language_code: str) -> list[str]:
    """Return the EasyOCR languages for a language code"""
    lang = get_easyocr_language_map().get(language_code)
    return [lang] if lang else []


def ocr_needs_load(loaded: list[str] | None, wanted: list[str]) -> bool:
    """Whether the OCR reader must be (re)built for the wanted languages"""
    return loaded != wanted


class OcrReader:
    """EasyOCR reader loaded on first use, rebuilt only when its languages change"""

    def __init__(self, language_code: str):
        self.languages = get_easyocr_languages(language_code)
        self._loaded: list[str] | None = None
        # Turned off for good after the GPU ran out of memory
        self.gpu = True
        # Called when a read moves to the CPU, e.g. to tell the user
        self.on_cpu = None
        self._reader = None
        # Held only briefly, so set_language never waits for a load
        self._lock = threading.Lock()
        # One load at a time, so two readers are never built at once
        self._load_lock = threading.Lock()
        # One read at a time, so two images don't double the memory used
        self._read_lock = threading.Lock()

    def set_language(self, language_code: str) -> None:
        """Use a new language, loaded on the next read"""
        languages = get_easyocr_languages(language_code)
        with self._lock:
            self.languages = languages

    def load(self):
        """Load the reader if needed and return it"""
        with self._load_lock:
            with self._lock:
                wanted = self.languages
                if not ocr_needs_load(self._loaded, wanted):
                    return self._reader
                # Drop the old reader first, so two are never held at once
                self._reader = self._loaded = None
            import easyocr

            # Built outside the short lock; if the language changed meanwhile,
            # the next read rebuilds it
            reader = easyocr.Reader(wanted, gpu=self.gpu)
            with self._lock:
                self._reader = reader
                self._loaded = wanted
            return reader

    def readtext(self, image, on_cpu=None) -> list:
        """Read text from an image path or bytes, on the CPU if the GPU is out of memory

        on_cpu, else self.on_cpu, is called when this read moves to the CPU.
        """
        with self._read_lock:
            try:
                return self.load().readtext(image)
            except Exception as e:
                if not self.gpu or not is_cuda_oom(e):
                    raise
            console.print("[yellow]OCR ran out of GPU memory, reading on the CPU[/]")
            on_cpu = on_cpu or self.on_cpu
            if on_cpu is not None:
                on_cpu()
            with self._lock:
                self.gpu = False
                self._reader = self._loaded = None
            free_cuda_cache()
            return self.load().readtext(image)


# How CUDA, cuBLAS and cuDNN say an allocation failed
CUDA_OOM_MARKS = ("out of memory", "out_of_memory", "alloc_failed")


def is_oom_text(text: str) -> bool:
    """Whether an error message says the GPU ran out of memory"""
    lower = text.lower()
    return any(mark in lower for mark in CUDA_OOM_MARKS)


def is_cuda_oom(error: BaseException) -> bool:
    """Whether an error is torch running out of GPU memory"""
    return type(error).__name__ == "OutOfMemoryError" or is_oom_text(str(error))


def free_cuda_cache() -> None:
    """Hand cached GPU memory back, if torch is loaded"""
    gc.collect()
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# Pieces this short and this unsure are usually specks, not text
OCR_SPECK_LENGTH = 3
OCR_SPECK_CONFIDENCE = 0.3
# A short, unsure piece less than this share of its line's height is a mark
# read as text, e.g. a closing quote read as "9)"
OCR_MARK_HEIGHT = 0.5
OCR_MARK_CONFIDENCE = 0.5
# A gap between two lines this many line heights tall starts a paragraph
OCR_PARAGRAPH_GAP = 0.8


def ocr_text(results: list) -> str:
    """Rebuild lines and paragraphs from easyocr's (box, text, confidence) results"""
    pieces = []
    for corners, text, confidence in results:
        text = (text or "").strip()
        if not text:
            continue
        if len(text) <= OCR_SPECK_LENGTH and confidence < OCR_SPECK_CONFIDENCE:
            continue
        ys = [point[1] for point in corners]
        left = min(point[0] for point in corners)
        pieces.append((min(ys), max(ys), left, text, confidence))
    pieces.sort()
    # Pieces whose middle falls inside a line's height join that line
    lines: list[list] = []
    for top, bottom, left, text, confidence in pieces:
        middle = (top + bottom) / 2
        line = lines[-1] if lines else None
        piece = (left, text, bottom - top, confidence)
        if line is not None and line[0] <= middle <= line[1]:
            line[0], line[1] = min(line[0], top), max(line[1], bottom)
            line[2].append(piece)
        else:
            lines.append([top, bottom, [piece]])
    out = ""
    previous = None
    for top, bottom, words in lines:
        tallest = max(height for _, _, height, _ in words)
        text = " ".join(
            word
            for _, word, height, confidence in sorted(words)
            if not (
                len(words) > 1
                and len(word) <= OCR_SPECK_LENGTH
                and confidence < OCR_MARK_CONFIDENCE
                and height < OCR_MARK_HEIGHT * tallest
            )
        )
        if previous is not None:
            height = max(1.0, previous[1] - previous[0])
            out += "\n\n" if top - previous[1] > OCR_PARAGRAPH_GAP * height else "\n"
        out += text
        previous = (top, bottom)
    return out


@dataclass(frozen=True)
class OcrResult:
    """Text an OCR job found, tagged with the generation it started in"""

    generation: int
    text: str


class OcrJob:
    """The OCR jobs of the daemon: one running, and the newest image waiting

    A new image, stop, exit and newer text bump the generation, so a result
    that comes back afterwards is dropped instead of cutting into newer input.
    """

    def __init__(self):
        self.generation = 0
        self.thread: threading.Thread | None = None
        # (generation, target, args) of the image read once the running job ends
        self.pending: tuple | None = None
        self._lock = threading.Lock()

    def busy(self) -> bool:
        """Whether a job is running or waiting"""
        with self._lock:
            return self.thread is not None or self.pending is not None

    def submit(self, target, *args) -> None:
        """Run target(generation, *args) now, or once the running job ends

        The running job's result becomes outdated and an image still waiting
        is replaced, so the newest image always wins.
        """
        with self._lock:
            self.generation += 1
            job = (self.generation, target, args)
            if self.thread is None:
                self._start(job)
            else:
                self.pending = job

    def cancel(self) -> None:
        """Make the running job's result outdated and drop the waiting one"""
        with self._lock:
            self.generation += 1
            self.pending = None

    def is_current(self, result: OcrResult) -> bool:
        """Whether nothing newer came since the job of result started"""
        return result.generation == self.generation

    def _start(self, job: tuple) -> None:
        """Start a job in a thread; called with the lock held"""
        thread = threading.Thread(target=self._run, args=(job,), daemon=True)
        self.thread = thread
        try:
            thread.start()
        except RuntimeError:
            self.thread = None
            raise

    def _run(self, job: tuple) -> None:
        """Run a job, then the one waiting, if any"""
        generation, target, args = job
        try:
            target(generation, *args)
        except Exception as e:
            print(f"Error reading image: {e}")
        finally:
            with self._lock:
                job, self.pending = self.pending, None
                self.thread = None
                if job is not None:
                    try:
                        self._start(job)
                    except RuntimeError as e:
                        print(f"Dropped image: {e}")
