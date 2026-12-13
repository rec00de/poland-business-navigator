"""Retrieval: the law passages a drafter may cite for one obligation card.

v0 uses pinned articles only: every unit in the card's `legal_basis` is fetched
from the active version of its act. Search (lemmas, embeddings, query
rewriting) comes later and will add context the card does not list.

A passage is a whole chunk, so a cited unit arrives with its article number,
lead-in sentence and neighbouring units.
"""

import json
import sqlite3
from dataclasses import dataclass

from navigator.catalog import ObligationCard
from navigator.corpus import get_unit


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    source_id: str
    act_title: str
    unit_path: str  # what the chunk covers, e.g. "art. 113 ust. 1–10a"
    cited_units: tuple[str, ...]  # the card's legal_basis units inside this chunk
    heading_path: str
    text_pl: str
    text_eli: str
    legal_state: str  # date the text reflects, or "announced <date>"
    amendments_after: int  # amendments published after this text, not reflected in it

    def as_prompt(self) -> str:
        warning = f"\nNOTE: {self.amendments_after} later amendment(s) are not reflected in this text." if self.amendments_after else ""
        return (
            f'<passage chunk_id="{self.chunk_id}">\n'
            f"Act: {self.act_title} ({self.text_eli}, legal state {self.legal_state})\n"
            f"Covers: {self.unit_path} | cited for: {', '.join(self.cited_units)}\n"
            f"Section: {self.heading_path}{warning}\n\n{self.text_pl}\n</passage>"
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
    passages = []
    for row, units in found.values():
        state = row["legal_state_date"] or f"announced {row['announced_on']}"
        passages.append(
            Passage(
                chunk_id=row["id"],
                source_id=row["source_id"],
                act_title=row["act_title"],
                unit_path=row["unit_path"],
                cited_units=tuple(units),
                heading_path=row["heading_path"],
                text_pl=row["text_pl"],
                text_eli=row["text_eli"],
                legal_state=state,
                amendments_after=len(json.loads(row["amendments_after_json"])),
            )
        )
    return passages, missing
