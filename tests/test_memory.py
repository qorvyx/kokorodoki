import sys
import threading
import types

import pytest

import kokorodoki.ocr as ocr_mod
from kokorodoki.memory import (
    over_memory_limit,
    parse_rss_mb,
    release_memory,
    restart_argv,
)
from kokorodoki.ocr import OcrReader, get_easyocr_languages, ocr_needs_load

STATUS = """Name:\tpython
VmPeak:\t 4000000 kB
VmSize:\t 3900000 kB
VmHWM:\t 2100000 kB
VmRSS:\t 1536000 kB
RssAnon:\t 1400000 kB
"""


def test_parse_rss_mb_reads_vmrss():
    assert parse_rss_mb(STATUS) == 1500


def test_parse_rss_mb_missing_or_malformed():
    assert parse_rss_mb("Name:\tpython\nVmSize:\t 10 kB\n") is None
    assert parse_rss_mb("VmRSS:\n") is None
    assert parse_rss_mb("") is None


def test_over_memory_limit():
    assert over_memory_limit(3001, 3000)
    assert not over_memory_limit(3000, 3000)
    assert not over_memory_limit(2000, 3000)


def test_over_memory_limit_disabled_or_unknown():
    assert not over_memory_limit(99999, 0)
    assert not over_memory_limit(None, 3000)


def test_release_memory_runs_on_any_platform():
    release_memory()
    release_memory()


def test_get_easyocr_languages():
    assert get_easyocr_languages("a") == ["en"]
    assert get_easyocr_languages("z") == ["ch_sim"]
    assert get_easyocr_languages("x") == []


def test_ocr_needs_load():
    assert ocr_needs_load(None, ["en"])
    assert ocr_needs_load(["en"], ["fr"])
    assert not ocr_needs_load(["en"], ["en"])


def fake_easyocr(monkeypatch):
    """Install a fake easyocr module that records the readers it builds"""
    built = []

    class Reader:
        def __init__(self, languages, gpu=True):
            built.append(languages)
            self.languages = languages
            self.gpu = gpu

        def readtext(self, image):
            if image == "huge" and self.gpu:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return [(None, f"{self.languages[0]}:{image}", 1.0)]

    monkeypatch.setitem(sys.modules, "easyocr", types.SimpleNamespace(Reader=Reader))
    return built


def test_ocr_reader_loads_on_first_use(monkeypatch):
    built = fake_easyocr(monkeypatch)
    reader = OcrReader("a")
    assert built == []
    assert reader.readtext("img") == [(None, "en:img", 1.0)]
    reader.readtext("img")
    assert built == [["en"]]


def test_ocr_reader_rebuilds_only_when_ocr_language_changes(monkeypatch):
    built = fake_easyocr(monkeypatch)
    reader = OcrReader("a")
    reader.readtext("img")
    # American and British English share the OCR model
    reader.set_language("b")
    reader.readtext("img")
    assert built == [["en"]]
    reader.set_language("f")
    assert built == [["en"]]
    reader.readtext("img")
    assert built == [["en"], ["fr"]]


def test_ocr_reader_retries_after_failed_load(monkeypatch):
    built = fake_easyocr(monkeypatch)
    reader = OcrReader("a")
    reader.readtext("img")

    def broken(languages, gpu=True):
        raise RuntimeError("no model")

    monkeypatch.setattr(sys.modules["easyocr"], "Reader", broken)
    reader.set_language("f")
    try:
        reader.readtext("img")
    except RuntimeError:
        pass
    assert reader._reader is None
    assert ocr_mod.ocr_needs_load(reader._loaded, reader.languages)
    assert built == [["en"]]


def test_ocr_set_language_does_not_wait_for_a_load(monkeypatch):
    built = fake_easyocr(monkeypatch)
    loading = threading.Event()
    release = threading.Event()
    real_reader = sys.modules["easyocr"].Reader

    def slow_reader(languages, gpu=True):
        loading.set()
        release.wait(5)
        return real_reader(languages, gpu)

    monkeypatch.setattr(sys.modules["easyocr"], "Reader", slow_reader)
    reader = OcrReader("a")
    results = []
    thread = threading.Thread(target=lambda: results.append(reader.readtext("img")))
    thread.start()
    assert loading.wait(5)
    # Returns at once while the slow load runs
    done = threading.Event()
    threading.Thread(target=lambda: (reader.set_language("f"), done.set())).start()
    assert done.wait(1)
    release.set()
    thread.join(5)
    # The read that started the load uses it; the next read rebuilds for French
    assert results == [[(None, "en:img", 1.0)]]
    assert reader.readtext("img") == [(None, "fr:img", 1.0)]
    assert built == [["en"], ["fr"]]


def test_restart_argv_keeps_other_arguments():
    argv = ["main.py", "--daemon", "--port", "5611"]
    assert restart_argv(argv, "b", "bf_emma", 1.5) == [
        "main.py",
        "--daemon",
        "--port",
        "5611",
        "--language",
        "b",
        "--voice",
        "bf_emma",
        "--speed",
        "1.5",
    ]


def test_restart_argv_replaces_previous_settings():
    argv = ["kokorodoki", "-l", "a", "--daemon", "--voice=af_heart", "-s", "1.2"]
    once = restart_argv(argv, "b", "bf_emma", 1.0)
    assert once == [
        "kokorodoki",
        "--daemon",
        "--language",
        "b",
        "--voice",
        "bf_emma",
        "--speed",
        "1.0",
    ]
    # Restarting again doesn't grow the arguments
    assert restart_argv(once, "b", "bf_emma", 1.0) == once


def test_ocr_reader_moves_to_the_cpu_when_the_gpu_is_full(monkeypatch):
    built = fake_easyocr(monkeypatch)
    reader = OcrReader("a")
    told = []
    reader.on_cpu = lambda: told.append(True)
    assert reader.readtext("huge") == [(None, "en:huge", 1.0)]
    assert told == [True] and not reader.gpu
    assert built == [["en"], ["en"]]
    # Stays on the CPU, without telling again
    reader.readtext("huge")
    assert told == [True] and len(built) == 2


def test_ocr_reader_tells_the_read_that_moved_to_the_cpu(monkeypatch):
    fake_easyocr(monkeypatch)
    reader = OcrReader("a")
    reader.on_cpu = lambda: told.append("reader")
    told = []
    reader.readtext("huge", on_cpu=lambda: told.append("this read"))
    assert told == ["this read"]


def test_ocr_reader_passes_other_errors_on(monkeypatch):
    fake_easyocr(monkeypatch)
    reader = OcrReader("a")
    reader.load().readtext = lambda image: (_ for _ in ()).throw(ValueError("bad"))
    try:
        reader.readtext("img")
    except ValueError:
        pass
    else:
        raise AssertionError("the error was swallowed")
    assert reader.gpu


def test_ocr_text_keeps_lines_and_paragraphs():
    def box(x, y, h=20):
        return [[x, y], [x + 50, y], [x + 50, y + h], [x, y + h]]

    results = [
        (box(60, 0), "room", 0.9),
        (box(0, 2), "my", 0.9),
        (box(0, 30), "self.", 0.9),
        (box(100, 32), "9)", 0.1),
        (box(0, 100), "Next", 0.9),
    ]
    assert ocr_mod.ocr_text(results) == "my room\nself.\n\nNext"


def test_ocr_text_drops_a_small_unsure_mark_beside_words():
    def box(x, y, h):
        return [[x, y], [x + 50, y], [x + 50, y + h], [x, y + h]]

    # A closing quote read as "9)": a third of the line's height, unsure
    results = [
        (box(0, 710, 56), "self:", 0.81),
        (box(160, 714, 24), "9)", 0.39),
        (box(195, 707, 60), "Freida", 0.66),
        # Small but sure (a page number) stays
        (box(0, 800, 60), "Page", 0.9),
        (box(60, 810, 24), "16", 0.98),
    ]
    assert ocr_mod.ocr_text(results) == "self: Freida\nPage 16"


@pytest.mark.parametrize(
    "message",
    [
        "CUDA out of memory. Tried to allocate 2.00 GiB",
        "CUDA error: out of memory",
        "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`",
        "cuDNN error: CUDNN_STATUS_ALLOC_FAILED",
        "CUDA_ERROR_OUT_OF_MEMORY",
    ],
)
def test_cuda_allocation_failures_count_as_out_of_memory(message):
    assert ocr_mod.is_cuda_oom(RuntimeError(message))


def test_other_cuda_errors_are_not_out_of_memory():
    assert not ocr_mod.is_cuda_oom(RuntimeError("CUDA error: device-side assert"))
