"""Command-line interface: `navigator run`, `ingest`, `show`, `eval`, `label`, `export-pairs`, `ping`."""

import json
from typing import Literal

import typer
from pydantic import BaseModel
from rich.console import Console

from navigator.config import Role
from navigator.corpus import get_unit, open_corpus_db
from navigator.ingest.build import ingest_source
from navigator.ingest.chunker import normalize_unit_path
from navigator.ingest.eli import EliClient
from navigator.ingest.sources import load_sources
from navigator.llm import LLMClient
from navigator.settings import get_settings
from navigator.store import open_runs_db

app = typer.Typer(help="Poland Business Navigator v0.", no_args_is_help=True)


@app.command()
def run() -> None:
    """Interview the user and write a cited Markdown report plus a JSON trace."""
    raise NotImplementedError


@app.command()
def ingest(
    sources: list[str] = typer.Argument(None, help="Source ids to ingest (default: all in data/pl/sources)."),
    force: bool = typer.Option(False, help="Re-parse even if the PDF and parser are unchanged."),
    diff: bool = typer.Option(False, help="Show changed unit_paths since last build (not built yet)."),
) -> None:
    """Fetch the current text of each act, parse it, and rebuild corpus.sqlite."""
    console = Console()
    if diff:
        console.print("[yellow]--diff is not implemented yet.[/]")
        raise typer.Exit(1)
    settings = get_settings()
    manifests = load_sources()
    unknown = [s for s in sources or [] if s not in manifests]
    if unknown:
        console.print(f"[red]Unknown source(s): {', '.join(unknown)}. Known: {', '.join(manifests)}[/]")
        raise typer.Exit(1)
    conn = open_corpus_db(settings.corpus_db)
    eli = EliClient()
    for source_id in sources or list(manifests):
        with console.status(f"{source_id}: fetching and parsing…"):
            result = ingest_source(manifests[source_id], conn, eli, settings.raw_dir, force=force)
        state = result.legal_state_date or (f"announced {result.announced_on}" if result.announced_on else "unknown")
        line = f"[bold]{source_id}[/] {result.text_eli} ({state}): {result.status}"
        if result.status == "stored":
            line += f", {result.articles} articles ({result.repealed} repealed), {result.chunks} chunks"
        console.print(line)
        if result.amendments_after:
            console.print(f"  [yellow]{len(result.amendments_after)} amendment(s) published after this text are not reflected:[/]")
            for amendment in result.amendments_after:
                console.print(f"    {amendment.eli}  {amendment.title}")
        for warning in result.warnings:
            console.print(f"  [dim]warning: {warning}[/]")
    console.print(f"Corpus: {settings.corpus_db}")


@app.command()
def show(
    source: str = typer.Argument(help="Source id, e.g. vat"),
    unit: str = typer.Argument(help="Unit path, e.g. 'art. 113 ust. 1'"),
) -> None:
    """Print the Polish text of one unit from the local corpus."""
    console = Console()
    row = get_unit(open_corpus_db(get_settings().corpus_db), source, unit)
    if row is None:
        console.print(f"[red]{source} {unit}: not found.[/] Run `navigator ingest {source}` first, or check the unit path.")
        raise typer.Exit(1)
    state = row["legal_state_date"] or f"announced {row['announced_on']}"
    console.print(f"[bold]{source} {normalize_unit_path(unit)}[/]  ({row['text_eli']}, legal state {state}, page {row['page']})")
    console.print(f"[dim]{row['heading_path']}[/]")
    if row["unit_path"] != normalize_unit_path(unit):
        console.print(f"[dim]shown within chunk {row['unit_path']}[/]")
    amendments = json.loads(row["amendments_after_json"])
    if amendments:
        console.print(f"[yellow]{len(amendments)} later amendment(s) not reflected in this text.[/]")
    console.print()
    console.print(row["text_pl"], highlight=False, markup=False)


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
