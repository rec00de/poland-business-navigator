"""Embedding storage, resuming, refresh of changed chunks, and vector search (fake embedder)."""

import sqlite3

import numpy as np
import pytest
from conftest import ART_1, ART_43, Chunk, FakeEmbedder, default_chunks, store

from navigator_search.embed import VectorIndex, coverage, embed_chunks, embedding_text, plan_embedding
from navigator_search.evaluate import evaluate, gold_queries
from navigator_search.methods import vector
from test_evaluate import card


def embed_all(conn: sqlite3.Connection, embedder: FakeEmbedder, batch_size: int = 2) -> int:
    return embed_chunks(conn, embedder, plan_embedding(conn, embedder.name).todo, batch_size=batch_size)


def test_embedding_text_says_where_the_chunk_sits() -> None:
    assert embedding_text("Social insurance act", "Rozdział 4", "art. 43 ust. 1", "1. Płatnicy…") == (
        "Social insurance act > Rozdział 4 > art. 43 ust. 1\n1. Płatnicy…"
    )
    assert embedding_text("Act", "", "art. 1", "x") == "Act > art. 1\nx"


def test_embed_stores_batches_and_skips_up_to_date(corpus_conn: sqlite3.Connection, fake_embedder: FakeEmbedder) -> None:
    plan = plan_embedding(corpus_conn, fake_embedder.name)
    assert len(plan.todo) == 3 and plan.up_to_date == 0
    assert [len(t[1]) for t in plan.todo] == sorted((len(t[1]) for t in plan.todo), reverse=True)  # longest first

    progress: list[int] = []
    done = embed_chunks(corpus_conn, fake_embedder, plan.todo, batch_size=2, progress=progress.append)
    assert done == 3 and progress == [2, 1] and len(fake_embedder.calls) == 2
    assert coverage(corpus_conn, fake_embedder.name) == (3, 3)

    again = plan_embedding(corpus_conn, fake_embedder.name)
    assert again.todo == [] and again.up_to_date == 3


def test_changed_and_removed_chunks(corpus_conn: sqlite3.Connection, fake_embedder: FakeEmbedder) -> None:
    embed_all(corpus_conn, fake_embedder)
    # Re-ingesting the same text with art. 1 changed and art. 36 gone.
    store(corpus_conn, [Chunk("art. 1", (), 1, ART_1 + " Zmiana.", ["art. 1"]), Chunk("art. 43 ust. 1", (), 3, ART_43, ["art. 43 ust. 1"])])
    plan = plan_embedding(corpus_conn, fake_embedder.name)
    assert [t[0] for t in plan.todo] == ["sus:DU-2026-1:art-1"]
    assert plan.up_to_date == 1 and plan.stale_removed == 1


def test_interrupted_run_resumes(corpus_conn: sqlite3.Connection, fake_embedder: FakeEmbedder) -> None:
    plan = plan_embedding(corpus_conn, fake_embedder.name)
    embed_chunks(corpus_conn, fake_embedder, plan.todo[:1])  # stopped after one chunk
    assert len(plan_embedding(corpus_conn, fake_embedder.name).todo) == 2


def test_vector_index_and_method(corpus_conn: sqlite3.Connection, fake_embedder: FakeEmbedder) -> None:
    with pytest.raises(RuntimeError, match="navigator-search embed"):
        vector(corpus_conn, "płatnik składek", 3)

    embed_all(corpus_conn, fake_embedder)
    index = VectorIndex(corpus_conn, fake_embedder.name)
    assert len(index) == 3 and index.matrix.shape == (3, 64)
    assert np.allclose(np.linalg.norm(index.matrix, axis=1), 1.0)

    # A fresh connection object gets its own index; the method uses the injected fake embedder.
    assert vector(corpus_conn, "zgłoszenie płatnika składek w terminie 7 dni", 1) == ["sus:DU-2026-1:art-43-ust-1"]


def test_vector_method_in_eval(corpus_conn: sqlite3.Connection, fake_embedder: FakeEmbedder) -> None:
    embed_all(corpus_conn, fake_embedder)
    [gq] = gold_queries(corpus_conn, [card("płatnicy składek zgłoszenie płatnika 7 dni", ["art. 43 ust. 1"])])
    [score] = evaluate(corpus_conn, [gq], "vector", k=1)
    assert score.recall == 1.0 and score.first_rank == 1


def test_default_chunks_fixture_is_consistent() -> None:
    assert [c.unit_path for c in default_chunks()] == ["art. 1", "art. 36 ust. 2", "art. 43 ust. 1"]


def test_model_cached_looks_for_the_pinned_revision(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from navigator_search.embed import MODEL_REVISION, model_cached

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert not model_cached()
    (tmp_path / "models--BAAI--bge-m3" / "snapshots" / MODEL_REVISION).mkdir(parents=True)
    assert model_cached()
