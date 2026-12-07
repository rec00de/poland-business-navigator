"""Command-line interface: `navigator run`, `ingest`, `eval`, `label`, `export-pairs`, `ping`."""

from typing import Literal

import typer
from pydantic import BaseModel
from rich.console import Console

from navigator.config import Role
from navigator.llm import LLMClient
from navigator.settings import get_settings
from navigator.store import open_runs_db

app = typer.Typer(help="Poland Business Navigator v0.", no_args_is_help=True)


@app.command()
def run() -> None:
    """Interview the user and write a cited Markdown report plus a JSON trace."""
    raise NotImplementedError


@app.command()
def ingest(diff: bool = typer.Option(False, help="Show changed unit_paths since last build.")) -> None:
    """Rebuild corpus.sqlite from the source manifests."""
    raise NotImplementedError


@app.command("eval")
def eval_() -> None:
    """Run the eval cases."""
    raise NotImplementedError


@app.command()
def label() -> None:
    """Label sampled decisions from recent runs."""
    raise NotImplementedError


@app.command("export-pairs")
def export_pairs(kind: str = typer.Option("verify", help="Decision kind to export.")) -> None:
    """Export labelled decision pairs."""
    raise NotImplementedError


class PingAnswer(BaseModel):
    label: Literal["pong", "other"]
    reason: str


@app.command()
def ping(role: Role = typer.Option(Role.CLASSIFIER, help="Role whose model to call.")) -> None:
    """Make one live structured-output call through OpenRouter (costs a fraction of a cent)."""
    console = Console()
    settings = get_settings()
    client = LLMClient(open_runs_db(settings.runs_db), settings=settings)
    result = client.structured(
        role,
        [
            {"role": "system", "content": "If the user says ping, answer with label pong. Give a one-sentence reason."},
            {"role": "user", "content": "ping"},
        ],
        PingAnswer,
        prompt_version="ping@1",
    )
    console.print(f"[bold]{result.status}[/] via {result.model} in {result.latency_ms} ms, attempts={result.attempts}")
    console.print(f"tokens in/out: {result.prompt_tokens}/{result.completion_tokens}, cost: ${result.cost_usd or 0:.6f}")
    console.print(result.parsed if result.parsed is not None else f"[red]{result.error}[/]\n{result.raw_text}")
    console.print(f"logged as llm_call #{result.call_id} in {settings.runs_db}")
    if not result.ok:
        raise typer.Exit(1)
