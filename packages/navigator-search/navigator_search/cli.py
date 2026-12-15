"""Command-line interface: `navigator-search info | embed | lemmatize | eval | query`."""

import importlib.metadata
import importlib.util
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table

from navigator.catalog import load_catalog
from navigator.corpus import get_chunk, open_corpus_db
from navigator.settings import get_settings
from navigator_search.embed import MODEL_NAME, BgeM3, coverage, embed_chunks, plan_embedding
from navigator_search.evaluate import evaluate, gold_queries, summary
from navigator_search.lemmas import get_lemmatizer, lemma_coverage, lemmatize_chunks, plan_lemmas
from navigator_search.methods import METHODS

app = typer.Typer(help="Optional search over the navigator corpus.", no_args_is_help=True)


@app.command()
def info() -> None:
    """Show which search components are installed and which device torch would use."""
    console = Console()
    for dist in ("torch", "sentence-transformers", "spacy", "pl-core-news-md", "numpy"):
        try:
            console.print(f"{dist:22} {importlib.metadata.version(dist)}")
        except importlib.metadata.PackageNotFoundError:
            console.print(f"{dist:22} [red]not installed[/]")
    if importlib.util.find_spec("torch"):
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        console.print(f"{'device':22} {device}")
    embedded, total = coverage(open_corpus_db(get_settings().corpus_db), MODEL_NAME)
    console.print(f"{'embedded chunks':22} {embedded} / {total} ({MODEL_NAME})")
    lemmatized, total = lemma_coverage(open_corpus_db(get_settings().corpus_db))
    console.print(f"{'lemmatized chunks':22} {lemmatized} / {total}")


@app.command()
def embed(
    batch_size: int = typer.Option(8, help="Chunks per model call; lower it if memory runs out."),
    limit: int = typer.Option(0, help="Embed at most this many chunks (0 = all): for a quick trial."),
    device: str = typer.Option(None, help="mps, cuda or cpu (default: the best available)."),
) -> None:
    """Embed every new or changed chunk with BGE-M3. Safe to stop and re-run: it resumes."""
    console = Console()
    conn = open_corpus_db(get_settings().corpus_db)
    plan = plan_embedding(conn, MODEL_NAME)
    todo = plan.todo[:limit] if limit else plan.todo
    console.print(
        f"{len(plan.todo)} chunk(s) to embed, {plan.up_to_date} up to date"
        + (f", {plan.stale_removed} stale vector(s) removed" if plan.stale_removed else "")
        + (f"; this run: {len(todo)}" if limit else "")
    )
    if not todo:
        return
    embedder = BgeM3(device=device, batch_size=batch_size)
    with console.status(f"Loading {MODEL_NAME} (first run downloads about 2.3 GB)…"):
        embedder.encode(["warm-up"])
    console.print(f"Model on [bold]{embedder.device}[/]")
    start = time.perf_counter()
    columns = (TextColumn("embedding"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(), TimeRemainingColumn())
    with Progress(*columns, console=console) as progress:
        task = progress.add_task("embed", total=len(todo))
        done = embed_chunks(conn, embedder, todo, batch_size=batch_size, progress=lambda n: progress.advance(task, n))
    embedded, total = coverage(conn, MODEL_NAME)
    console.print(f"Embedded {done} chunk(s) in {time.perf_counter() - start:.0f} s. Corpus: {embedded} / {total}.")


@app.command()
def lemmatize(
    force: bool = typer.Option(False, help="Redo every chunk (e.g. after a spaCy model update)."),
) -> None:
    """Lemmatize new or re-ingested chunks with spaCy and index the lemmas. Safe to re-run."""
    console = Console()
    conn = open_corpus_db(get_settings().corpus_db)
    todo = plan_lemmas(conn, force=force)
    done, total = lemma_coverage(conn)
    console.print(f"{len(todo)} chunk(s) to lemmatize, {total - len(todo) if force else done} up to date")
    if not todo:
        return
    start = time.perf_counter()
    columns = (TextColumn("lemmatizing"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(), TimeRemainingColumn())
    with Progress(*columns, console=console) as progress:
        task = progress.add_task("lemmas", total=len(todo))
        lemmatize_chunks(conn, get_lemmatizer(), todo, progress=lambda n: progress.advance(task, n))
    done, total = lemma_coverage(conn)
    console.print(f"Done in {time.perf_counter() - start:.0f} s. Corpus: {done} / {total} lemmatized.")


VECTOR_METHODS = {"vector", "vector_rw", "hybrid"}
LEMMA_METHODS = {"lemma", "lemma_rw", "hybrid"}


def _warn_partial(console: Console, conn, methods: list[str]) -> None:  # type: ignore[no-untyped-def]
    if VECTOR_METHODS & set(methods):
        embedded, total = coverage(conn, MODEL_NAME)
        if 0 < embedded < total:
            console.print(
                f"[yellow]Only {embedded} of {total} chunks are embedded: vector search sees only those. "
                "Run `navigator-search embed` to finish.[/]"
            )
    if LEMMA_METHODS & set(methods):
        done, total = lemma_coverage(conn)
        if 0 < done < total:
            console.print(
                f"[yellow]Only {done} of {total} chunks are lemmatized: lemma search sees only those. "
                "Run `navigator-search lemmatize` to finish.[/]"
            )


def _check_methods(console: Console, methods: list[str]) -> None:
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        console.print(f"[red]Unknown method(s): {', '.join(unknown)}. Known: {', '.join(METHODS)}[/]")
        raise typer.Exit(1)


@app.command("eval")
def eval_(
    method: list[str] = typer.Option(None, help="Method(s) to compare (default: all)."),
    k: int = typer.Option(6, help="How many results count (recall@k)."),
    details: bool = typer.Option(False, help="Show every card, not only misses."),
) -> None:
    """Score search methods on the catalog: card title as query, its legal basis as answers."""
    console = Console()
    methods = method or list(METHODS)
    _check_methods(console, methods)
    conn = open_corpus_db(get_settings().corpus_db)
    _warn_partial(console, conn, methods)
    queries = gold_queries(conn, load_catalog())
    if not queries:
        console.print("[red]No gold queries: is the corpus ingested?[/]")
        raise typer.Exit(1)

    results = {}
    table = Table(title=f"Retrieval on {len(queries)} cards (k = {k})")
    for col in ("method", f"recall@{k}", f"hit@{k}"):
        table.add_column(col)
    for m in methods:
        try:
            scores = evaluate(conn, queries, m, k)
        except RuntimeError as exc:
            console.print(f"[yellow]{m}: skipped: {exc}[/]")
            continue
        s = summary(scores)
        results[m] = {"summary": s, "queries": [asdict(x) for x in scores]}
        table.add_row(m, f"{s['recall']:.0%}", f"{s['hit']:.0%}")
        for x in scores:
            if details or x.missed:
                rank = f"first hit at {x.first_rank}" if x.first_rank else "no hit"
                console.print(f"[dim]{m}[/] {x.card_id}: {len(x.found)}/{len(x.found) + len(x.missed)} found, {rank}")
    console.print(table)
    console.print("[dim]Gate: recall@6 >= 80%.[/]")

    out_dir = Path("evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"search-{datetime.now():%Y%m%d-%H%M%S}-retrieval.json"
    out.write_text(json.dumps({"k": k, "methods": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[dim]Results: {out}[/]")


@app.command()
def query(
    text: str = typer.Argument(help="A question in English or Polish."),
    method: str = typer.Option("vector_rw", help="Search method (vector_rw scores best in the eval)."),
    k: int = typer.Option(6, help="Number of results."),
) -> None:
    """Run one search and print the passages it finds."""
    console = Console()
    _check_methods(console, [method])
    conn = open_corpus_db(get_settings().corpus_db)
    _warn_partial(console, conn, [method])
    try:
        ids = METHODS[method](conn, text, k)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from None
    if not ids:
        console.print("[yellow]No results.[/]")
    for rank, chunk_id in enumerate(ids, start=1):
        row = get_chunk(conn, chunk_id)
        source = chunk_id.split(":", 1)[0]
        snippet = " ".join(row["text_pl"].split())[:220] if row else ""
        console.print(f"[bold]{rank}. {source} {row['unit_path'] if row else chunk_id}[/]")
        console.print(f"   [dim]{snippet}…[/]", highlight=False)
