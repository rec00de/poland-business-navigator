"""Command-line interface: `navigator-search info` (embed and query come next)."""

import importlib.metadata
import importlib.util

import typer
from rich.console import Console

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


@app.callback()
def main() -> None:
    """Keep `info` as a subcommand even while it is the only one."""
