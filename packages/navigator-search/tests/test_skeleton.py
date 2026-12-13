"""The package imports and its CLI runs."""

from typer.testing import CliRunner

from navigator_search.cli import app


def test_info_runs() -> None:
    result = CliRunner().invoke(app, ["info"])
    assert result.exit_code == 0, result.output
    assert "spacy" in result.output
