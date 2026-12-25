"""Shared test setup: no test reads or writes the user's real data folder"""

import pytest


@pytest.fixture(autouse=True)
def private_data_folder(tmp_path, monkeypatch):
    """Point the user data folder (cloned voices, nltk data) at a temporary one"""
    folder = tmp_path / "user-data"
    monkeypatch.setenv("XDG_DATA_HOME", str(folder))
    monkeypatch.setenv("LOCALAPPDATA", str(folder))
    return folder
