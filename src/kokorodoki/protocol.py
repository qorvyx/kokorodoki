"""Daemon messages: reading, size limits and kinds of client payloads"""

import errno
import io
import queue
import socket
import threading
import time

from kokorodoki.config import (
    CLIENT_DEADLINE,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    MAX_TEXT_BYTES,
)


class MessageTooLarge(Exception):
    """A client message passed its size limit"""


def message_limit(head: bytes) -> int:
    """Return the size limit in bytes of a message starting with head"""
    return MAX_IMAGE_BYTES if head.startswith(b"IMAGE:") else MAX_TEXT_BYTES


def read_client_message(
    conn: socket.socket, timeout: float, deadline: float = CLIENT_DEADLINE
) -> bytes | None:
    """Read one message until the client closes; None if it is silent or too slow

    Raises MessageTooLarge once the message passes its size limit
    """
    end = time.monotonic() + deadline
    chunks = []
    size = 0
    head = b""
    try:
        while True:
            remaining = end - time.monotonic()
            if remaining <= 0:
                return None
            conn.settimeout(min(timeout, remaining))
            chunk = conn.recv(65536)
            if not chunk:
                break
            if len(head) < 6:
                head = (head + chunk)[:6]
            size += len(chunk)
            limit = message_limit(head)
            if size > limit:
                raise MessageTooLarge(f"over {limit} bytes")
            chunks.append(chunk)
    except TimeoutError:
        return None
    return b"".join(chunks)


def check_image(data: bytes, max_pixels: int = MAX_IMAGE_PIXELS) -> str | None:
    """Why an image can't be read safely, None if it can be OCR'd"""
    from PIL import Image

    try:
        # Only the header is read here, not the pixels
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    except Exception as e:
        return f"unreadable image ({e})"
    if width * height > max_pixels:
        return f"{width}x{height} image is above {max_pixels} pixels"
    return None


# accept() errors meaning the listening socket itself is unusable; any other
# error is about one connection or a passing shortage (errno values, then
# Windows WSAEBADF, WSAEINVAL and WSAENOTSOCK)
FATAL_ACCEPT_ERRORS = {
    errno.EBADF,
    errno.EINVAL,
    errno.ENOTSOCK,
    10009,
    10022,
    10038,
}


def is_transient_accept_error(e: OSError) -> bool:
    """Whether the daemon can keep accepting after this accept() error"""
    return e.errno not in FATAL_ACCEPT_ERRORS


# Lets put_if_room check and put as one step
_put_if_room_lock = threading.Lock()


def put_if_room(messages: queue.Queue, item, limit: int) -> bool:
    """Put item unless messages holds limit items already; False if dropped"""
    # Only these puts are bounded, so other items can never be lost or wait
    with _put_if_room_lock:
        if messages.qsize() >= limit:
            return False
        messages.put(item)
        return True


def is_address_in_use(e: BaseException) -> bool:
    """Whether a bind failed because the port is taken (Linux or Windows)"""
    return isinstance(e, OSError) and (
        e.errno in (errno.EADDRINUSE, 10048) or getattr(e, "winerror", None) == 10048
    )


def is_client_message(data: bytes) -> bool:
    """Whether data looks like a client payload: TEXT:, IMAGE: or plain text"""
    if data.startswith((b"TEXT:", b"IMAGE:")):
        return True
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return bool(text.strip()) and all(c.isprintable() or c.isspace() for c in text)


def is_command_message(data: bytes) -> bool:
    """Whether data is a bare !command; TEXT:/IMAGE: payloads are always read aloud"""
    if data.startswith((b"TEXT:", b"IMAGE:")):
        return False
    return data.decode(errors="replace").startswith("!")


def is_spoken_text(data: bytes) -> bool:
    """Whether data is text read aloud now, which outdates any image being read"""
    return not data.startswith(b"IMAGE:") and not is_command_message(data)


def run_command_lines(text: str, handle) -> None:
    """Run handle(cmd, arg) for each command line; one failing doesn't stop the rest"""
    for line in text.splitlines():
        parts = line.split(maxsplit=1)
        if not parts:
            continue
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""
        print(f"Received {line.strip()}")
        try:
            handle(cmd, arg)
        except Exception as e:
            print(f"Error running {line.strip()}: {e}")
