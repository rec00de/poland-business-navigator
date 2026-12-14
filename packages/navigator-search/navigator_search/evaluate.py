"""Retrieval eval: can search alone find the articles each obligation card cites?

Every catalog card is one gold query: its English title is the question, and
the chunks holding its `legal_basis` units are the right answers. The card's
notes are not used, because they contain article numbers.

recall@k: the share of a card's gold chunks found in the top k results,
averaged over cards (design gate: >= 80% at k = 6). hit@k: the share of
cards with at least one gold chunk in the top k.

Search methods live in methods.py; every method is scored by the same code.
"""

import sqlite3
from dataclasses import dataclass, field

from navigator.catalog import ObligationCard
from navigator.corpus import get_unit
from navigator_search.methods import METHODS

@dataclass
class GoldQuery:
    card_id: str
    query: str
    gold: dict[str, str]  # "act unit" -> chunk id holding it


def gold_queries(conn: sqlite3.Connection, cards: list[ObligationCard]) -> list[GoldQuery]:
    queries = []
    for card in cards:
        gold = {}
        for basis in card.legal_basis:
            row = get_unit(conn, basis.act, basis.unit)
            if row is not None:
                gold[f"{basis.act} {basis.unit}"] = row["id"]
        if gold:
            queries.append(GoldQuery(card.id, card.title, gold))
    return queries


@dataclass
class QueryScore:
    card_id: str
    query: str
    method: str
    results: list[str]
    found: list[str] = field(default_factory=list)  # gold units whose chunk is in the results
    missed: list[str] = field(default_factory=list)
    first_rank: int | None = None  # 1-based rank of the first gold chunk

    @property
    def recall(self) -> float:
        total = len(set(self.found) | set(self.missed))
        return len(self.found) / total if total else 1.0


def score_query(gq: GoldQuery, method: str, results: list[str]) -> QueryScore:
    score = QueryScore(gq.card_id, gq.query, method, results)
    for unit, chunk_id in gq.gold.items():
        (score.found if chunk_id in results else score.missed).append(unit)
    ranks = [i for i, chunk_id in enumerate(results, start=1) if chunk_id in set(gq.gold.values())]
    score.first_rank = ranks[0] if ranks else None
    return score


def evaluate(conn: sqlite3.Connection, queries: list[GoldQuery], method: str, k: int = 6) -> list[QueryScore]:
    run = METHODS[method]
    return [score_query(gq, method, run(conn, gq.query, k)) for gq in queries]


def summary(scores: list[QueryScore]) -> dict[str, float]:
    n = len(scores) or 1
    return {
        "recall": sum(s.recall for s in scores) / n,
        "hit": sum(s.first_rank is not None for s in scores) / n,
    }
