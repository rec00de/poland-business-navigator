"""Lemma search, query rewriting and the hybrid merge (fake lemmatizer, rewriter and embedder)."""

import json
import sqlite3
from collections.abc import Iterator, Sequence
from types import SimpleNamespace

import pytest
from conftest import ART_1, ART_43, Chunk, FakeEmbedder, store

from navigator.corpus import fold
from navigator.store import open_runs_db
from navigator_search import lemmas, rewrite
from navigator_search.embed import embed_chunks, plan_embedding
from navigator_search.hybrid import rrf
from navigator_search.lemmas import SpacyLemmatizer, lemma_coverage, lemmatize_chunks, plan_lemmas, query_terms
from navigator_search.methods import hybrid, lemma, lemma_rw, vector_rw
from navigator_search.rewrite import LLMRewriter

ART_43_ID = "sus:DU-2026-1:art-43-ust-1"
ART_36_ID = "sus:DU-2026-1:art-36-ust-2"
ART_1_ID = "sus:DU-2026-1:art-1"


class FakeLemmatizer:
    """Crude stand-in for spaCy: the first 6 letters of a word are its 'lemma'."""

    STOP = {"w", "i", "na", "do", "jako"}

    def lemmas(self, texts: Sequence[str], *, drop_stop_words: bool = False) -> list[list[str]]:
        out = []
        for text in texts:
            words = [w for w in fold(text.lower()).split() if w.strip(".,–()").isalnum()]
            words = [w.strip(".,–()")[:6] for w in words]
            out.append([w for w in words if not (drop_stop_words and w in self.STOP)])
        return out


@pytest.fixture
def fake_lemmatizer() -> Iterator[FakeLemmatizer]:
    lemmatizer = FakeLemmatizer()
    lemmas.set_lemmatizer(lemmatizer)
    yield lemmatizer
    lemmas.set_lemmatizer(None)


@pytest.fixture
def fake_rewriter() -> Iterator[list[str]]:
    asked: list[str] = []

    def rewriter(question: str) -> list[str]:
        asked.append(question)
        return ["zgłoszenie płatnika składek", "obowiązek zgłoszenia do ubezpieczeń"]

    rewrite.set_rewriter(rewriter)
    yield asked
    rewrite.set_rewriter(None)


def lemmatize_all(conn: sqlite3.Connection, lemmatizer: FakeLemmatizer) -> None:
    lemmatize_chunks(conn, lemmatizer, plan_lemmas(conn), batch_size=2)


def test_rrf_prefers_chunks_ranked_high_in_several_lists() -> None:
    assert rrf([["a", "b", "c"], ["b", "c", "a"], ["b", "d"]], k=3) == ["b", "a", "c"]
    assert rrf([["x"], ["y"]], k=5) == ["x", "y"]  # ties keep first appearance
    assert rrf([], k=3) == []


def test_lemmatize_stores_indexes_and_resumes(corpus_conn: sqlite3.Connection, fake_lemmatizer: FakeLemmatizer) -> None:
    todo = plan_lemmas(corpus_conn)
    assert len(todo) == 3
    lemmatize_chunks(corpus_conn, fake_lemmatizer, todo[:1])  # interrupted after one chunk
    assert lemma_coverage(corpus_conn) == (1, 3)
    assert len(plan_lemmas(corpus_conn)) == 2

    lemmatize_all(corpus_conn, fake_lemmatizer)
    assert lemma_coverage(corpus_conn) == (3, 3) and plan_lemmas(corpus_conn) == []
    assert len(plan_lemmas(corpus_conn, force=True)) == 3


def test_reingested_chunks_are_redone_without_duplicates(
    corpus_conn: sqlite3.Connection, fake_lemmatizer: FakeLemmatizer
) -> None:
    lemmatize_all(corpus_conn, fake_lemmatizer)
    store(corpus_conn, [Chunk("art. 1", (), 1, ART_1, ["art. 1"]), Chunk("art. 43 ust. 1", (), 3, ART_43, ["art. 43 ust. 1"])])
    assert {c for c, _ in plan_lemmas(corpus_conn)} == {ART_1_ID, ART_43_ID}
    lemmatize_all(corpus_conn, fake_lemmatizer)
    rows = corpus_conn.execute("SELECT chunk_id FROM chunk_lemma_fts ORDER BY chunk_id").fetchall()
    assert [r[0] for r in rows] == [ART_1_ID, ART_43_ID]  # art. 36 gone, nothing twice


def test_lemma_search_matches_other_word_forms(corpus_conn: sqlite3.Connection, fake_lemmatizer: FakeLemmatizer) -> None:
    with pytest.raises(RuntimeError, match="navigator-search lemmatize"):
        lemma(corpus_conn, "płatników składki", 3)
    lemmatize_all(corpus_conn, fake_lemmatizer)
    assert query_terms("zgłoszenie do płatników") == ["zglosz", "platni"]  # "do" is a stop word; ł folded to l
    # "płatników składki" shares no exact word with the text ("Płatnicy składek"), only lemmas.
    results = lemma(corpus_conn, "płatników składki", 3)
    assert results[0] == ART_43_ID and ART_1_ID not in results


def test_rewrite_methods_search_the_polish_versions(
    corpus_conn: sqlite3.Connection,
    fake_lemmatizer: FakeLemmatizer,
    fake_embedder: FakeEmbedder,
    fake_rewriter: list[str],
) -> None:
    lemmatize_all(corpus_conn, fake_lemmatizer)
    embed_chunks(corpus_conn, fake_embedder, plan_embedding(corpus_conn, fake_embedder.name).todo)

    question = "Register as a contribution payer with ZUS"
    assert lemma(corpus_conn, question, 3) == []  # English words never match Polish lemmas
    assert set(lemma_rw(corpus_conn, question, 2)) == {ART_43_ID, ART_36_ID}  # both are about zgłoszenie
    assert vector_rw(corpus_conn, question, 1) == [ART_43_ID]
    assert fake_embedder.calls[-1] == ["zgłoszenie płatnika składek", "obowiązek zgłoszenia do ubezpieczeń", question]
    assert set(hybrid(corpus_conn, question, 2)) == {ART_43_ID, ART_36_ID}
    assert fake_rewriter == [question] * 3


def test_failed_rewrite_is_a_runtime_error(corpus_conn: sqlite3.Connection) -> None:
    def broken(_question: str) -> list[str]:
        raise ValueError("no API key")

    rewrite.set_rewriter(broken)
    try:
        with pytest.raises(RuntimeError, match="Query rewriting failed: ValueError: no API key"):
            hybrid(corpus_conn, "anything", 3)
    finally:
        rewrite.set_rewriter(None)


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def structured(self, role, messages, schema, *, prompt_version, run_id=None):  # type: ignore[no-untyped-def]
        self.calls.append(messages)
        parsed = schema(queries=["  płatnik zgłasza się  ", "zgłoszenie płatnika", "a third one"])
        return SimpleNamespace(ok=True, parsed=parsed, error=None)


def test_llm_rewriter_keeps_two_queries_and_caches() -> None:
    runs = open_runs_db(":memory:")
    client = FakeClient()
    rewriter = LLMRewriter(client, runs)  # type: ignore[arg-type]
    assert rewriter("Register with ZUS") == ["płatnik zgłasza się", "zgłoszenie płatnika"]
    assert rewriter("Register with ZUS") == ["płatnik zgłasza się", "zgłoszenie płatnika"]
    assert len(client.calls) == 1  # second answer came from the cache
    assert "Register with ZUS" in client.calls[0][-1]["content"]
    [row] = runs.execute("SELECT queries_json FROM query_rewrite").fetchall()
    assert json.loads(row[0]) == ["płatnik zgłasza się", "zgłoszenie płatnika"]


def test_spacy_lemmatizer_on_legal_polish() -> None:
    [words] = SpacyLemmatizer().lemmas(["Płatnicy składek są obowiązani w terminie 7 dni."], drop_stop_words=True)
    assert "platnik" in words and "skladka" in words and "7" in words and "w" not in words
