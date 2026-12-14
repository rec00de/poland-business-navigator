"""Search methods: functions (conn, query, k) -> chunk ids, registered by name in METHODS.

- fts_and: the main tool's word search today (BM25, every word must occur)
- fts_or:  word search where any word may match
- vector:  BGE-M3 cosine similarity (needs `navigator-search embed` first)

The eval and the `query` command look methods up here, so every method is
scored by the same code.
"""

import re
import sqlite3
from collections.abc import Callable

from navigator.corpus import fold
from navigator.corpus import search as fts_search
from navigator_search.embed import BgeM3, Embedder, VectorIndex

Method = Callable[[sqlite3.Connection, str, int], list[str]]


def fts_and(conn: sqlite3.Connection, query: str, k: int) -> list[str]:
    return [row["id"] for row in fts_search(conn, query, k)]


def fts_or(conn: sqlite3.Connection, query: str, k: int) -> list[str]:
    words = re.findall(r"\w+", fold(query))
    if not words:
        return []
    rows = conn.execute(
        "SELECT c.id FROM chunk_fts JOIN chunk c ON c.id = chunk_fts.chunk_id "
        "JOIN source_version sv ON sv.id = c.version_id "
        "WHERE chunk_fts MATCH ? AND sv.status = 'active' ORDER BY bm25(chunk_fts) LIMIT ?",
        (" OR ".join(f'"{w}"' for w in words), k),
    ).fetchall()
    return [row[0] for row in rows]


# The embedder and the in-memory index are built once per process, on first use.
_embedder: Embedder | None = None
_indexes: dict[tuple[int, str], VectorIndex] = {}


def set_embedder(embedder: Embedder | None) -> None:
    """Use another embedder (tests use a fake one); clears cached indexes."""
    global _embedder
    _embedder = embedder
    _indexes.clear()


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = BgeM3()
    return _embedder


def vector(conn: sqlite3.Connection, query: str, k: int) -> list[str]:
    embedder = get_embedder()
    key = (id(conn), embedder.name)
    index = _indexes.get(key) or VectorIndex(conn, embedder.name)
    if not len(index):  # not cached, so embeddings added later are picked up
        raise RuntimeError("No embeddings in the corpus yet: run `navigator-search embed` first.")
    _indexes[key] = index
    return [chunk_id for chunk_id, _ in index.search(embedder.encode([query])[0], k)]


METHODS: dict[str, Method] = {"fts_and": fts_and, "fts_or": fts_or, "vector": vector}
