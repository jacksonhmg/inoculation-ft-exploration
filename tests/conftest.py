from pathlib import Path

import pytest


@pytest.fixture
def historical_workspace(monkeypatch):
    """Use the original relative paths when replaying a historical run record."""
    monkeypatch.chdir(Path(__file__).resolve().parents[1] / "results/history")
