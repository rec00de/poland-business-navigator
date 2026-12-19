"""Retrieval: the law passages a drafter may cite for one obligation card.

1. Pinned: every unit in the card's `legal_basis`, from the active version
   of its act. Always passed to the drafter.
2. Search: up to SEARCH_LIMIT more chunks that search finds for the card
   title, skipping pinned ones. Context the card does not list, such as a
   deadline in a neighbouring paragraph.

Search comes from the optional navigator-search package. This module only
knows the interface (a function: corpus connection, query, k -> chunk ids),
so the main package runs without it: `load_search()` returns None and a
reason when the package, its vectors or query rewriting are not available,
and the report is then built from pinned passages alone.

Only the card title is searched, never the user's description: the title
is rewritten to Polish by the `utility` model (cached per title).

A passage is a whole chunk, so a cited unit arrives with its article number,
lead-in sentence and neighbouring units.
"""

import importlib.util
import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from navigator.catalog import ObligationCard
from navigator.corpus import get_active_chunk, get_unit

SEARCH_METHOD = "vector_rw"  # best in `navigator-search eval`
SEARCH_LIMIT = 4  # search passages added per card, on top of the pinned ones
SEARCH_DEPTH = 12  # results asked for, so pinned chunks can be skipped

SearchFn = Callable[[sqlite3.Connection, str, int], list[str]]
Origin = Literal["card", "search"]


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    source_id: str
    act_title: str
    unit_path: str  # what the chunk covers, e.g. "art. 113 ust. 1–10a"
    cited_units: tuple[str, ...]  # the card's legal_basis units inside this chunk (none for search)
    heading_path: str
    text_pl: str
    text_eli: str
    legal_state: str  # date the text reflects, or "announced <date>"
    amendments_after: int  # amendments published after this text, not reflected in it
    origin: Origin = "card"
    authority_rank: int = 1  # 1 = statute; higher = lower authority

    def as_prompt(self) -> str:
        warning = f"\nNOTE: {self.amendments_after} later amendment(s) are not reflected in this text." if self.amendments_after else ""
        why = (
            f"cited by the card for: {', '.join(self.cited_units)}"
            if self.origin == "card"
            else "found by search (not in the card's legal basis)"
        )
        return (
            f'<passage chunk_id="{self.chunk_id}">\n'
            f"Act: {self.act_title} ({self.text_eli}, legal state {self.legal_state})\n"
            f"Covers: {self.unit_path} | {why}\n"
            f"Section: {self.heading_path}{warning}\n\n{self.text_pl}\n</passage>"
        )


def _passage(row: sqlite3.Row, units: list[str], origin: Origin) -> Passage:
    return Passage(
        chunk_id=row["id"],
        source_id=row["source_id"],
        act_title=row["act_title"],
        unit_path=row["unit_path"],
        cited_units=tuple(units),
        heading_path=row["heading_path"],
        text_pl=row["text_pl"],
        text_eli=row["text_eli"],
        legal_state=row["legal_state_date"] or f"announced {row['announced_on']}",
        amendments_after=len(json.loads(row["amendments_after_json"])),
        origin=origin,
        authority_rank=row["authority_rank"],
    )


def pinned_passages(conn: sqlite3.Connection, card: ObligationCard) -> tuple[list[Passage], list[str]]:
    """The chunks holding the card's legal basis, in card order, one per chunk.

    Returns the passages and the units that were not found in the corpus.
    """
    found: dict[str, tuple[sqlite3.Row, list[str]]] = {}
    missing: list[str] = []
    for basis in card.legal_basis:
        row = get_unit(conn, basis.act, basis.unit)
        if row is None:
            missing.append(f"{basis.act} {basis.unit}")
            continue
        found.setdefault(row["id"], (row, []))[1].append(basis.unit)
    return [_passage(row, units, "card") for row, units in found.values()], missing


def search_passages(
    conn: sqlite3.Connection,
    card: ObligationCard,
    search: SearchFn,
    *,
    exclude: set[str],
    limit: int = SEARCH_LIMIT,
) -> list[Passage]:
    """Up to `limit` active chunks search finds for the card title, skipping `exclude`, by authority."""
    passages: list[Passage] = []
    for chunk_id in search(conn, card.title, SEARCH_DEPTH):
        if len(passages) == limit:
            break
        if chunk_id in exclude:
            continue
        row = get_active_chunk(conn, chunk_id)
        if row is not None:
            passages.append(_passage(row, [], "search"))
    return sorted(passages, key=lambda p: p.authority_rank)  # stable: search order within a rank


@dataclass
class CardPassages:
    passages: list[Passage]  # pinned first, then search
    missing: list[str]  # legal-basis units not found in the corpus
    search_error: str | None = None  # search failed: only pinned passages were used


def card_passages(conn: sqlite3.Connection, card: ObligationCard, search: SearchFn | None) -> CardPassages:
    """Pinned passages first, then search passages; a failing search leaves the pinned ones."""
    pinned, missing = pinned_passages(conn, card)
    if search is None:
        return CardPassages(pinned, missing)
    try:
        found = search_passages(conn, card, search, exclude={p.chunk_id for p in pinned})
    except RuntimeError as exc:  # rewriting failed (no key, no credits, network) or no vectors
        return CardPassages(pinned, missing, str(exc))
    return CardPassages(pinned + found, missing)


@dataclass
class SearchSetup:
    search: SearchFn | None
    method: str | None
    note: str  # what is used, or why search is off


def load_search(conn: sqlite3.Connection, *, enabled: bool = True) -> SearchSetup:
    """The search function of navigator-search, or None with the reason it is off."""
    if not enabled:
        return SearchSetup(None, None, "search off (--no-search)")
    if importlib.util.find_spec("navigator_search") is None:
        return SearchSetup(None, None, "search off: navigator-search is not installed (uv sync --all-packages)")
    from navigator_search.embed import MODEL_NAME, coverage
    from navigator_search.methods import METHODS

    embedded, total = coverage(conn, MODEL_NAME)
    if not embedded:
        return SearchSetup(None, None, "search off: no embeddings (run `navigator-search embed`)")
    note = f"search: {SEARCH_METHOD}, up to {SEARCH_LIMIT} passages per card"
    if embedded < total:
        note += f" (only {embedded} of {total} chunks embedded)"
    return SearchSetup(METHODS[SEARCH_METHOD], SEARCH_METHOD, note)
