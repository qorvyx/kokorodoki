import os
import subprocess
import sys
from pathlib import Path

from kokorodoki.client import message_size_error, settings_commands
from kokorodoki.config import MAX_IMAGE_BYTES, MAX_TEXT_BYTES

SRC = Path(__file__).resolve().parent.parent / "src"


def test_settings_commands_in_order():
    assert settings_commands(1.5, "b", "bf_emma", True) == [
        "!lang b",
        "!speed 1.5",
        "!voice bf_emma",
        "!status",
    ]


def test_settings_commands_only_requested():
    assert settings_commands(None, None, None, False) == []
    assert settings_commands(1.5, None, None, True) == ["!speed 1.5", "!status"]


def test_client_does_not_import_nltk():
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    code = "import sys, kokorodoki.client; sys.exit('nltk' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0


def test_message_size_error_fits():
    assert message_size_error(b"TEXT:" + b"a" * (MAX_TEXT_BYTES - 5)) is None
    assert message_size_error(b"IMAGE:" + b"a" * (MAX_TEXT_BYTES * 2)) is None
    assert message_size_error(b"!stop") is None


def test_message_size_error_too_large():
    assert message_size_error(b"TEXT:" + b"a" * 3_099_995) == (
        "Text is too long to send (3.1 MB, limit 2 MB)"
    )
    assert message_size_error(b"IMAGE:" + b"a" * MAX_IMAGE_BYTES) == (
        "Image is too large to send (20.1 MB, limit 20 MB)"
    )
