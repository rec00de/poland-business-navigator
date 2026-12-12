"""Command-line interface: `navigator run`, `ingest`, `show`, `eval`, `label`, `export-pairs`, `ping`."""

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal

import typer
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

from navigator.catalog import load_catalog
from navigator.config import Role
from navigator.corpus import get_unit, open_corpus_db
from navigator.evaluation import Totals, load_cases, score_intake
from navigator.evaluation import show as show_fact
from navigator.ingest.build import ingest_source
from navigator.ingest.chunker import normalize_unit_path
from navigator.ingest.eli import EliClient
from navigator.ingest.sources import load_sources
from navigator.intake import PROMPT_VERSION, Issue, confirm_all, extract, follow_up_questions, merge
from navigator.llm import LLMClient
from navigator.rules import Applicability, evaluate_catalog
from navigator.schemas import FactSheet, FactStatus
from navigator.settings import get_settings
from navigator.store import open_runs_db

app = typer.Typer(help="Poland Business Navigator v0.", no_args_is_help=True)


DISCLAIMER = (
    "Poland Business Navigator is a first-pass navigator, not legal or tax advice.\n"
    "Your description is sent to model providers through OpenRouter (zero data retention only).\n"
    "Describe your situation in categories: do not include names, ID numbers or addresses."
)
MAX_QUESTION_ROUNDS = 2


def make_llm_client() -> LLMClient:
    settings = get_settings()
    return LLMClient(open_runs_db(settings.runs_db), settings=settings)


def print_facts(console: Console, sheet: FactSheet) -> None:
    table = Table(show_header=True, header_style="bold", box=None)
    table.add_column("fact")
    table.add_column("value")
    for name in FactSheet.model_fields:
        fact = sheet.get(name)
        if fact.status is not FactStatus.UNKNOWN:
            style = "yellow" if fact.status is FactStatus.DECLINED else ""
            table.add_row(name, f"[{style}]{show_fact(fact)}[/]" if style else show_fact(fact))
    console.print(table)
    unknown = sheet.unknown_keys()
    if unknown:
        console.print(f"[dim]unknown: {', '.join(unknown)}[/]")


def print_issues(console: Console, issues: list[Issue]) -> None:
    for issue in issues:
        console.print(f"[dim]dropped {issue.fact} = {issue.value!r}: {issue.reason}[/]")


@app.command()
def run(
    text: str = typer.Argument(None, help="Your situation in a few sentences (asked for if omitted)."),
    no_input: bool = typer.Option(False, "--no-input", help="No questions or confirmation: extract and stop."),
) -> None:
    """Interview the user: extract facts, ask follow-up questions, confirm, and list applicable obligations."""
    console = Console()
    settings = get_settings()
    console.print(f"[dim]{DISCLAIMER}[/]\n")
    if not no_input and not typer.confirm("Continue?", default=True):
        raise typer.Exit(0)
    if not text:
        text = typer.prompt("Describe your situation")

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    client = make_llm_client()
    cards = load_catalog()
    transcript = text
    calls = []

    with console.status("Reading your description…"):
        result = extract(client, transcript, run_id=run_id)
    calls.append(result.call)
    sheet, issues = result.sheet, result.issues

    # Follow-up questions for facts that block a card. Empty answer = skip.
    rounds = 0 if no_input else MAX_QUESTION_ROUNDS
    asked: set[str] = set()
    for _ in range(rounds):
        questions = [q for q in follow_up_questions(cards, sheet) if q.fact not in asked]
        if not questions:
            break
        console.print("\n[bold]A few questions[/] (press Enter to skip):")
        answers = []
        for q in questions:
            asked.add(q.fact)
            answer = typer.prompt(q.text, default="", show_default=False).strip()
            if answer:
                answers.append(f"Q: {q.text}\nA: {answer}")
        if not answers:
            break
        transcript += "\n\n" + "\n\n".join(answers)
        with console.status("Updating facts…"):
            result = extract(client, transcript, run_id=run_id)
        calls.append(result.call)
        sheet, issues = merge(sheet, result.sheet), result.issues

    console.print("\n[bold]Facts[/]")
    print_facts(console, sheet)
    print_issues(console, issues)

    # Confirm step: the user approves or corrects the facts.
    confirmed = False
    while not no_input:
        if typer.confirm("\nAre these facts correct?", default=True):
            sheet, confirmed = confirm_all(sheet), True
            break
        correction = typer.prompt("What should be changed?").strip()
        transcript += f"\n\nCorrection: {correction}"
        with console.status("Updating facts…"):
            result = extract(client, transcript, run_id=run_id)
        calls.append(result.call)
        sheet = merge(sheet, result.sheet)
        print_facts(console, sheet)
        print_issues(console, result.issues)

    results = evaluate_catalog(cards, sheet)
    titles = {card.id: card.title for card in cards}
    console.print("\n[bold]Obligations[/]")
    for card_id, res in results.items():
        if res.status is Applicability.APPLIES:
            console.print(f"  [green]applies[/]      {titles[card_id]}")
        elif res.status is Applicability.DEPENDS_ON_MISSING_FACT:
            console.print(f"  [yellow]open[/]         {titles[card_id]} [dim](depends on {', '.join(res.missing_facts)})[/]")
    skipped = sum(r.status is Applicability.DOES_NOT_APPLY for r in results.values())
    console.print(f"  [dim]{skipped} other obligation(s) do not apply[/]")

    cost = sum(c.cost_usd or 0 for c in calls)
    trace = {
        "run_id": run_id,
        "prompt_version": PROMPT_VERSION,
        "confirmed_by_user": confirmed,
        "transcript": transcript,
        "factsheet": sheet.model_dump(mode="json"),
        "issues": [vars(i) for i in issues],
        "cards": {card_id: {"status": r.status.value, "missing_facts": list(r.missing_facts)} for card_id, r in results.items()},
        "llm_call_ids": [c.call_id for c in calls],
        "cost_usd": cost,
    }
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    trace_path = settings.runs_dir / f"{run_id}.json"
    trace_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    console.print(f"\n[dim]{len(calls)} model call(s), ${cost:.4f}. Trace: {trace_path}[/]")
    console.print("[dim]The cited report is not built yet: next pipeline steps.[/]")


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
def eval_(
    stage: str = typer.Option("intake", help="Pipeline stage to evaluate (only intake so far)."),
    case: list[str] = typer.Option(None, help="Case id(s) to run, e.g. --case IT-03 (default: all)."),
) -> None:
    """Run the eval cases with live model calls and score them."""
    console = Console()
    if stage != "intake":
        console.print(f"[red]Unknown stage {stage!r}: only intake is built.[/]")
        raise typer.Exit(1)
    cases = load_cases(only=case)
    if not cases:
        console.print("[red]No matching cases.[/]")
        raise typer.Exit(1)

    client = make_llm_client()
    run_id = "eval-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    totals, report, cost = Totals(), [], 0.0
    for c in cases:
        with console.status(f"{c.id}: extracting…"):
            result = extract(client, c.description, run_id=run_id)
        cost += result.call.cost_usd or 0
        scores = score_intake(c.expected, result.sheet)
        case_totals = Totals()
        case_totals.add(scores)
        totals.add(scores)
        console.print(
            f"[bold]{c.id}[/] {case_totals.correct} correct, {case_totals.wrong} wrong, "
            f"{case_totals.missed} missed, {case_totals.extra} extra  [dim]({result.call.latency_ms} ms)[/]"
        )
        for s in scores:
            if s.outcome != "correct":
                colour = {"wrong": "red", "missed": "yellow", "extra": "cyan"}[s.outcome]
                console.print(f"  [{colour}]{s.outcome:<6}[/] {s.fact}: expected {s.expected!r}, got {s.got!r}")
        print_issues(console, result.issues)
        report.append(
            {
                "case": c.id,
                "llm_call_id": result.call.call_id,
                "status": result.call.status.value,
                "scores": [vars(s) for s in scores],
                "issues": [vars(i) for i in result.issues],
            }
        )

    console.print(
        f"\n[bold]Total[/] recall {totals.recall:.0%}, precision {totals.precision:.0%}  "
        f"({totals.correct} correct, {totals.wrong} wrong, {totals.missed} missed, {totals.extra} extra), cost ${cost:.4f}"
    )
    out_dir = Path("evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{run_id}-{stage}.json"
    summary = {"run_id": run_id, "stage": stage, "prompt_version": PROMPT_VERSION, "totals": vars(totals),
               "recall": totals.recall, "precision": totals.precision, "cost_usd": cost, "cases": report}  # fmt: skip
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    console.print(f"[dim]Results: {out}[/]")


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
