"""Tests for reading environment settings and the API-key check."""

from pathlib import Path

import pytest

from navigator.settings import Settings


def test_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("NAVIGATOR_RUNS_DIR", "/tmp/x")
    s = Settings(_env_file=None)
    assert s.require_api_key() == "sk-test"
    assert s.runs_dir == Path("/tmp/x")


def test_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        Settings(_env_file=None).require_api_key()
