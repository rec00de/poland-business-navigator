"""Smoke tests: the package imports and the CLI lists its commands."""

from typer.testing import CliRunner

import navigator
from navigator.cli import app


def test_version() -> None:
    assert navigator.__version__ == "0.1.0"


def test_cli_help_lists_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("run", "ingest", "eval", "label", "export-pairs", "ping"):
        assert cmd in result.output
