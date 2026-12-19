import os
import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

from kokorodoki import config

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"


def pyproject_version():
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]["version"]


def test_get_version_falls_back_to_pyproject(monkeypatch):
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr("importlib.metadata.version", missing)
    assert config.get_version() == pyproject_version()


@pytest.mark.parametrize(
    "call",
    [
        "from kokorodoki import main; sys.argv = ['kokorodoki', '--version']; main.main()",
        "from kokorodoki import client; sys.argv = ['doki', '--version']; client.main()",
    ],
)
def test_version_flag_skips_heavy_imports(call):
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    code = (
        f"import sys\ntry:\n    {call}\nexcept SystemExit as e:\n    assert not e.code\n"
        "assert 'torch' not in sys.modules and 'nltk' not in sys.modules\n"
        "assert 'PySide6' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"kokorodoki {config.get_version()}"
