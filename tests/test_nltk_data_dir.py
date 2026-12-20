import platform

import pytest


def test_nltk_data_env_wins(monkeypatch):
    from kokorodoki.text import nltk_data_dir

    monkeypatch.setenv("NLTK_DATA", "/somewhere")
    assert nltk_data_dir() is None


@pytest.mark.skipif(platform.system() == "Windows", reason="Linux path")
def test_nltk_data_xdg(monkeypatch):
    from kokorodoki.text import nltk_data_dir

    monkeypatch.delenv("NLTK_DATA", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", "/xdg")
    assert nltk_data_dir() == "/xdg/nltk_data"
