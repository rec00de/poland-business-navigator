"""Search passages in the report: retrieval, the drafter's view, citations, fallbacks (fake search, fake model)."""

import json
import sqlite3
from datetime import date

import pytest

from navigator import corpus, retrieval
from navigator.ingest.chunker import Chunk
from navigator.ingest.eli import ResolvedText
from navigator.ingest.sources import SourceManifest
from navigator.pipeline.draft import draft_card
from navigator.pipeline.report import build_report
from navigator.retrieval import card_passages, load_search, search_passages
from navigator.store import open_runs_db
from tests.test_pipeline import (
    CARD,
    GOOD_QUOTE,
    SHEET,
    SUS_ID_36,
    SUS_ID_43,
    claim,
    client_with,
    draft_reply,
    make_corpus,
)

ART_47 = "Art. 47.\n1. Płatnik składek przesyła deklarację rozliczeniową w terminie do 15. dnia następnego miesiąca."
SUS_ID_47 = "sus:DU-2026-1474:art-47-ust-1"
GUIDE_ID = "guide:MP-2026-1:art-1"
SEARCH_QUOTE = "przesyła deklarację rozliczeniową w terminie"


def corpus_with_extra() -> sqlite3.Connection:
    """The pipeline test corpus plus art. 47 (statute) and one guidance chunk (lower authority)."""
    conn = make_corpus()
    sus = conn.execute("SELECT id FROM source_version WHERE source_id = 'sus'").fetchone()[0]
    conn.execute(
        "INSERT INTO chunk (id, version_id, seq, unit_path, heading_path, page, text_pl) VALUES (?, ?, 99, ?, ?, 1, ?)",
        (SUS_ID_47, sus, "art. 47 ust. 1", "Rozdział 5", ART_47),
    )
    guide = SourceManifest(id="guide", kind="guidance", authority_rank=3, title="ZUS guide", eli="MP/2026/1")
    corpus.store_version(
        conn, guide, ResolvedText("MP/2026/1", "MP/2026/1", True, date(2026, 1, 1)), legal_state_date=None,
        content_hash="g", parser_version="2", chunks=[Chunk("art. 1", (), 1, "Poradnik dla płatników składek.", ["art. 1"])],
    )  # fmt: skip
    return conn


def fake_search(*ids: str):  # type: ignore[no-untyped-def]
    calls: list[str] = []

    def search(_conn: sqlite3.Connection, query: str, k: int) -> list[str]:
        calls.append(query)
        return list(ids)[:k]

    search.calls = calls  # type: ignore[attr-defined]
    return search


def test_search_passages_skip_pinned_and_unknown_and_put_statutes_first() -> None:
    conn = corpus_with_extra()
    search = fake_search(GUIDE_ID, SUS_ID_43, "nope:1", SUS_ID_47)
    found = search_passages(conn, CARD, search, exclude={SUS_ID_43})
    assert [p.chunk_id for p in found] == [SUS_ID_47, GUIDE_ID]  # statute before guidance; pinned and unknown skipped
    assert all(p.origin == "search" and p.cited_units == () for p in found)
    assert search.calls == [CARD.title]  # the card title is the query, nothing about the user
    assert len(search_passages(conn, CARD, search, exclude=set(), limit=1)) == 1


def test_card_passages_pinned_first_and_marked_in_the_prompt() -> None:
    found = card_passages(corpus_with_extra(), CARD, fake_search(SUS_ID_47))
    assert [p.chunk_id for p in found.passages] == [SUS_ID_43, SUS_ID_36, SUS_ID_47]
    assert found.missing == ["sus art. 99 ust. 1"] and found.search_error is None
    assert "cited by the card for: art. 43 ust. 1" in found.passages[0].as_prompt()
    assert "found by search (not in the card's legal basis)" in found.passages[2].as_prompt()


def test_failing_search_leaves_pinned_passages() -> None:
    def broken(_conn: sqlite3.Connection, _query: str, _k: int) -> list[str]:
        raise RuntimeError("Query rewriting failed: no credits")

    found = card_passages(corpus_with_extra(), CARD, broken)
    assert [p.origin for p in found.passages] == ["card", "card"]
    assert found.search_error == "Query rewriting failed: no credits"


def test_draft_cites_a_search_passage_with_the_same_quote_check() -> None:
    found = card_passages(corpus_with_extra(), CARD, fake_search(SUS_ID_47))
    client, _ = client_with(
        draft_reply(claim("Register within 7 days."), claim("Monthly declaration.", SUS_ID_47, SEARCH_QUOTE)),
    )
    result = draft_card(client, CARD, found.passages, SHEET)
    assert [c.citations[0].origin for c in result.claims] == ["card", "search"]
    assert all(c.accepted for c in result.claims) and result.passages == found.passages

    # A chunk search did not return stays uncitable, even if it is in the corpus.
    client, _ = client_with(draft_reply(claim("Monthly declaration.", SUS_ID_47, SEARCH_QUOTE)), draft_reply())
    pinned_only = card_passages(corpus_with_extra(), CARD, None).passages
    assert not draft_card(client, CARD, pinned_only, SHEET).accepted


def test_report_marks_search_citations_and_stops_searching_after_a_failure() -> None:
    runs = open_runs_db(":memory:")
    runs.execute("INSERT INTO run (id, created_at, as_of_date, corpus_json, config_json) VALUES ('r1', '', '', '{}', '{}')")
    conn = corpus_with_extra()
    write_reply = json.dumps(
        {"sections": [{"key": "zus_employment", "sentences": [
            {"text": "Register within 7 days.", "claim_ids": ["C1"]},
            {"text": "Declarations are monthly.", "claim_ids": ["C2"]},
        ]}]}
    )  # fmt: skip
    client, _ = client_with(
        draft_reply(claim("Register within 7 days."), claim("Monthly declaration.", SUS_ID_47, SEARCH_QUOTE)),
        write_reply,
        db=runs,
    )
    report = build_report(
        client, conn, runs, [CARD], SHEET, run_id="r1", as_of="2026-12-19",
        corpus=corpus.snapshot(conn), confirmed=True, search=fake_search(SUS_ID_47),
    )  # fmt: skip
    assert f"(DU/2026/1474, legal state 2026-10-04, found by search): „{SEARCH_QUOTE}”" in report.markdown
    assert f"legal state 2026-10-04): „{GOOD_QUOTE}”" in report.markdown
    rows = runs.execute("SELECT id, citations_json FROM claim WHERE run_id = 'r1' ORDER BY id").fetchall()
    assert [json.loads(r["citations_json"])[0]["origin"] for r in rows] == ["card", "search"]

    # Two cards, search fails on the first: the second card is not searched again.
    calls: list[str] = []

    def broken(_conn: sqlite3.Connection, query: str, _k: int) -> list[str]:
        calls.append(query)
        raise RuntimeError("Query rewriting failed: no credits")

    second = CARD.model_copy(update={"id": "pl.zus.test2", "title": "Second card"})
    client, _ = client_with(draft_reply(), draft_reply(), db=runs)
    report = build_report(
        client, conn, runs, [CARD, second], SHEET, run_id="r2", as_of="2026-12-19",
        corpus={}, confirmed=True, search=broken,
    )  # fmt: skip
    assert calls == [CARD.title]
    assert report.search_errors == ["pl.zus.test: Query rewriting failed: no credits"]


def test_load_search_says_why_it_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = corpus_with_extra()
    off = load_search(conn, enabled=False)
    assert off.search is None and "--no-search" in off.note

    monkeypatch.setattr(retrieval.importlib.util, "find_spec", lambda _name: None)
    missing = load_search(conn)
    assert missing.search is None and "not installed" in missing.note


def test_load_search_without_embeddings() -> None:
    pytest.importorskip("navigator_search")
    setup = load_search(corpus_with_extra())
    assert setup.search is None and "navigator-search embed" in setup.note
