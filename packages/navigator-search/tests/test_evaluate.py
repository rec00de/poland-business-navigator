"""Retrieval eval on a tiny in-memory corpus: gold queries, both word-search methods, scoring."""

import sqlite3

from navigator.catalog import ObligationCard
from navigator_search.evaluate import evaluate, gold_queries, score_query, summary

def card(title: str, units: list[str]) -> ObligationCard:
    return ObligationCard.model_validate(
        {
            "id": "pl.test.card",
            "title": title,
            "section": "zus_employment",
            "scenarios": ["it_services"],
            "status": "draft",
            "applies_when": {"fact": "employees_in_poland", "gt": 0},
            "legal_basis": [{"act": "sus", "unit": u} for u in units],
            "authority": "ZUS",
        }
    )


def test_gold_queries_skip_units_missing_from_corpus(corpus_conn: sqlite3.Connection) -> None:
    [gq] = gold_queries(corpus_conn, [card("x", ["art. 43 ust. 1", "art. 99"])])
    assert gq.gold == {"sus art. 43 ust. 1": "sus:DU-2026-1:art-43-ust-1"}


def test_word_search_methods(corpus_conn: sqlite3.Connection) -> None:
    conn = corpus_conn
    [gq] = gold_queries(conn, [card("zgłoszenie płatnika składek", ["art. 43 ust. 1", "art. 36 ust. 2"])])

    [and_score] = evaluate(conn, [gq], "fts_and", k=1)
    assert and_score.results == ["sus:DU-2026-1:art-43-ust-1"]  # only art. 43 has all three words
    assert and_score.found == ["sus art. 43 ust. 1"] and and_score.recall == 0.5 and and_score.first_rank == 1

    [or_score] = evaluate(conn, [gq], "fts_or", k=3)
    assert or_score.recall == 1.0

    [english] = evaluate(conn, [gold_queries(conn, [card("Register as a payer", ["art. 43 ust. 1"])])[0]], "fts_and", 6)
    assert english.results == [] and english.first_rank is None


def test_summary(corpus_conn: sqlite3.Connection) -> None:
    conn = corpus_conn
    [gq] = gold_queries(conn, [card("q", ["art. 43 ust. 1"])])
    scores = [score_query(gq, "m", ["sus:DU-2026-1:art-43-ust-1"]), score_query(gq, "m", ["other"])]
    assert summary(scores) == {"recall": 0.5, "hit": 0.5}
