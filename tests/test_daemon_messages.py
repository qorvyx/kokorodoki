import errno
import io
import queue
import socket
import threading
import time

import pytest

import kokorodoki.protocol as protocol
from kokorodoki.ocr import OcrJob, OcrResult
from kokorodoki.protocol import (
    MessageTooLarge,
    check_image,
    is_address_in_use,
    is_client_message,
    is_command_message,
    is_spoken_text,
    is_transient_accept_error,
    message_limit,
    put_if_room,
    read_client_message,
    run_command_lines,
)


def test_read_client_message_reads_until_close():
    server, client = socket.socketpair()
    with server, client:
        client.sendall(b"TEXT:hello")
        client.close()
        assert read_client_message(server, timeout=1) == b"TEXT:hello"


def test_read_client_message_times_out_on_silent_client():
    server, client = socket.socketpair()
    with server, client:
        start = time.monotonic()
        assert read_client_message(server, timeout=0.2) is None
        assert time.monotonic() - start < 1


def test_read_client_message_times_out_when_client_never_closes():
    server, client = socket.socketpair()
    with server, client:
        client.sendall(b"\x00\x00\x00\x0chost:version")
        assert read_client_message(server, timeout=0.2) is None


@pytest.mark.parametrize(
    "data",
    [b"TEXT:hello", b"IMAGE:\x89PNG\r\n\x1a\n\x00", b"!pause", b"!speed 1.2"],
)
def test_is_client_message_accepts_client_payloads(data):
    assert is_client_message(data)


@pytest.mark.parametrize(
    "data", [b"", b"   ", b"\x00\x01\x02\x03binary", b"\xff\xfe\xfd", b"CNXN\x00\x00"]
)
def test_is_client_message_rejects_junk(data):
    assert not is_client_message(data)


@pytest.mark.parametrize("data", [b"!pause", b"!speed 1.2", b"!exit"])
def test_bare_commands_are_commands(data):
    assert is_command_message(data)


@pytest.mark.parametrize(
    "data", [b"TEXT:!important note", b"TEXT:!exit now", b"TEXT:hello", b"hello"]
)
def test_text_payloads_are_never_commands(data):
    assert not is_command_message(data)


@pytest.mark.parametrize("data", [b"TEXT:hello", b"hello", b"TEXT:!exit now"])
def test_spoken_text_outdates_images(data):
    assert is_spoken_text(data)


@pytest.mark.parametrize("data", [b"IMAGE:\x89PNG", b"!stop", b"!speed 1.2"])
def test_images_and_commands_are_not_spoken_text(data):
    assert not is_spoken_text(data)


def test_read_client_message_rejects_oversized_text(monkeypatch):
    monkeypatch.setattr(protocol, "MAX_TEXT_BYTES", 100)
    server, client = socket.socketpair()
    with server, client:
        client.sendall(b"TEXT:" + b"a" * 200)
        client.close()
        with pytest.raises(MessageTooLarge):
            read_client_message(server, timeout=1)


def test_read_client_message_allows_larger_images(monkeypatch):
    monkeypatch.setattr(protocol, "MAX_TEXT_BYTES", 100)
    monkeypatch.setattr(protocol, "MAX_IMAGE_BYTES", 1000)
    data = b"IMAGE:" + b"\x00" * 500
    server, client = socket.socketpair()
    with server, client:
        client.sendall(data)
        client.close()
        assert read_client_message(server, timeout=1) == data


def test_message_limit_by_type(monkeypatch):
    monkeypatch.setattr(protocol, "MAX_TEXT_BYTES", 10)
    monkeypatch.setattr(protocol, "MAX_IMAGE_BYTES", 20)
    assert message_limit(b"IMAGE:") == 20
    assert message_limit(b"TEXT:a") == 10
    assert message_limit(b"!stop") == 10


def test_read_client_message_drops_a_trickling_client():
    server, client = socket.socketpair()
    stop = threading.Event()

    def trickle():
        # One byte at a time, each well within the per-recv timeout
        while not stop.wait(0.05):
            try:
                client.send(b"a")
            except OSError:
                return

    with server, client:
        thread = threading.Thread(target=trickle, daemon=True)
        thread.start()
        start = time.monotonic()
        assert read_client_message(server, timeout=1, deadline=0.3) is None
        assert time.monotonic() - start < 1
        stop.set()
        thread.join()


def png_bytes(width, height):
    from PIL import Image

    out = io.BytesIO()
    Image.new("L", (width, height)).save(out, format="PNG")
    return out.getvalue()


def test_check_image_accepts_small_images():
    assert check_image(png_bytes(20, 10)) is None


def test_check_image_rejects_too_many_pixels():
    reason = check_image(png_bytes(20, 10), max_pixels=100)
    assert reason is not None and "20x10" in reason


def test_check_image_rejects_junk():
    assert "unreadable" in check_image(b"not an image")


@pytest.mark.parametrize(
    "code",
    [
        errno.EMFILE,
        errno.ENFILE,
        errno.ECONNABORTED,
        errno.ENETDOWN,
        errno.EPROTO,
        errno.EHOSTUNREACH,
        errno.EPERM,
        errno.ETIMEDOUT,
        10024,
        10053,
        None,
    ],
)
def test_transient_accept_errors(code):
    assert is_transient_accept_error(OSError(code, "error"))


@pytest.mark.parametrize(
    "code", [errno.EBADF, errno.EINVAL, errno.ENOTSOCK, 10009, 10022, 10038]
)
def test_fatal_accept_errors(code):
    assert not is_transient_accept_error(OSError(code, "error"))


def test_address_in_use_on_linux_and_windows():
    assert is_address_in_use(OSError(errno.EADDRINUSE, "Address already in use"))
    assert is_address_in_use(OSError(10048, "Only one usage of each socket address"))
    assert not is_address_in_use(OSError(errno.EACCES, "Permission denied"))
    assert not is_address_in_use(ValueError("Address already in use"))


def wait_idle(ocr: OcrJob) -> None:
    """Wait until no OCR job runs or waits"""
    deadline = time.monotonic() + 5
    while ocr.busy():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def blocking_job():
    """Return a job that records its calls and blocks until released, and its events"""
    seen = []
    started = threading.Event()
    release = threading.Event()

    def job(generation, value):
        seen.append((generation, value))
        started.set()
        release.wait(5)

    return job, seen, started, release


def test_ocr_job_runs_one_at_a_time_and_newest_image_wins():
    job, seen, started, release = blocking_job()
    ocr = OcrJob()
    assert not ocr.busy()
    ocr.submit(job, "first")
    assert started.wait(5)
    assert ocr.busy()
    ocr.submit(job, "second")
    ocr.submit(job, "third")
    # Only the running image and the newest waiting one are kept
    assert ocr.pending[2] == ("third",)
    release.set()
    wait_idle(ocr)
    assert [value for _, value in seen] == ["first", "third"]
    first, third = seen[0][0], seen[1][0]
    # The text of the first image is outdated, the newest one is current
    assert not ocr.is_current(OcrResult(first, "text"))
    assert ocr.is_current(OcrResult(third, "text"))


def test_ocr_job_after_stop_reads_the_next_image():
    job, seen, started, release = blocking_job()
    ocr = OcrJob()
    ocr.submit(job, "first")
    assert started.wait(5)
    ocr.submit(job, "dropped")
    ocr.cancel()
    # Stop drops the waiting image; the stopped job doesn't block the next one
    assert ocr.pending is None
    ocr.submit(job, "next")
    release.set()
    wait_idle(ocr)
    assert [value for _, value in seen] == ["first", "next"]
    assert ocr.is_current(OcrResult(seen[1][0], "text"))
    assert not ocr.is_current(OcrResult(seen[0][0], "text"))


def test_ocr_job_starts_at_once_when_idle_and_survives_a_failing_job():
    ocr = OcrJob()
    seen = []

    def broken(generation, value):
        raise RuntimeError("bad image")

    ocr.submit(broken, "bad")
    wait_idle(ocr)
    ocr.submit(lambda generation, value: seen.append(value), "good")
    wait_idle(ocr)
    assert seen == ["good"]


def test_ocr_result_is_dropped_after_newer_input():
    ocr = OcrJob()
    result = OcrResult(ocr.generation, "text")
    assert ocr.is_current(result)
    ocr.cancel()
    assert not ocr.is_current(result)
    assert ocr.is_current(OcrResult(ocr.generation, "newer"))


def test_run_command_lines_keeps_going_after_a_failing_line(capsys):
    ran = []

    def handle(cmd, arg):
        ran.append((cmd, arg))
        if cmd == "!lang":
            raise RuntimeError("japanese extra missing")
        if cmd == "!next":
            raise StopIteration

    run_command_lines("!LANG j\n\n!next\n!speed 1.2", handle)
    assert ran == [("!lang", "j"), ("!next", ""), ("!speed", "1.2")]
    out = capsys.readouterr().out
    assert "Error running !LANG j: japanese extra missing" in out


def test_run_command_lines_lets_exit_through():
    def handle(cmd, arg):
        raise SystemExit(0)

    with pytest.raises(SystemExit):
        run_command_lines("!exit\n!status", handle)


def test_put_if_room_drops_only_bounded_puts():
    messages = queue.Queue()
    assert put_if_room(messages, b"one", 2)
    assert put_if_room(messages, b"two", 2)
    assert not put_if_room(messages, b"three", 2)
    # Unbounded puts still go in past the limit
    messages.put(None)
    assert [messages.get_nowait() for _ in range(3)] == [b"one", b"two", None]
    assert messages.empty()
