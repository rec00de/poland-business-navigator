"""Polish lemmas with spaCy (pl_core_news_md), so word search matches inflected forms.

"przedsiębiorcy", "przedsiębiorców" and "przedsiębiorca" all become
"przedsiębiorca". `navigator-search lemmatize` fills the chunk.lemmas column
and a full-text index over it (chunk_lemma_fts, BM25); queries are
lemmatized the same way, without stop words such as "w", "i", "na".

Chunks are lemmatized with their heading path, because headings carry the
topic ("Zgłoszenia do ubezpieczeń") that the article text often leaves out.
Lemmas are folded like the plain index (ł -> l, diacritics ignored).

spaCy is loaded on first use; it runs locally, nothing leaves the machine.
A chunk with lemmas IS NULL is new or re-ingested and gets lemmatized on
the next run.
"""

import re
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol

from navigator.corpus import fold

MODEL_NAME = "pl_core_news_md"
BATCH_SIZE = 64

SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_lemma_fts USING fts5(
    chunk_id UNINDEXED, lemmas, tokenize = "unicode61 remove_diacritics 2"
);
"""


class Lemmatizer(Protocol):
    def lemmas(self, texts: Sequence[str], *, drop_stop_words: bool = False) -> list[list[str]]:
        """One list of lowercase, folded lemmas per text (words and numbers only)."""
        ...


class SpacyLemmatizer:
    def __init__(self) -> None:
        self._nlp = None

    def _load(self):  # type: ignore[no-untyped-def]
        if self._nlp is None:
            import spacy

            # The parser and named entities are not needed for lemmas; skipping them is ~2x faster.
            self._nlp = spacy.load(MODEL_NAME, exclude=["parser", "ner"])
            self._nlp.max_length = 2_000_000
        return self._nlp

    def lemmas(self, texts: Sequence[str], *, drop_stop_words: bool = False) -> list[list[str]]:
        out = []
        for doc in self._load().pipe(texts, batch_size=BATCH_SIZE):
            words = []
            for token in doc:
                if not (token.is_alpha or token.like_num) or (drop_stop_words and token.is_stop):
                    continue
                words.append(fold((token.lemma_ or token.text).lower()))
            out.append(words)
        return out


_lemmatizer: Lemmatizer | None = None


def set_lemmatizer(lemmatizer: Lemmatizer | None) -> None:
    """Use another lemmatizer (tests use a fake one)."""
    global _lemmatizer
    _lemmatizer = lemmatizer


def get_lemmatizer() -> Lemmatizer:
    global _lemmatizer
    if _lemmatizer is None:
        _lemmatizer = SpacyLemmatizer()
    return _lemmatizer


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def lemma_source(heading_path: str, text: str) -> str:
    return f"{heading_path}\n{text}" if heading_path else text


def plan_lemmas(conn: sqlite3.Connection, *, force: bool = False) -> list[tuple[str, str]]:
    """(chunk_id, text) of active chunks that need lemmas; removes index rows of deleted chunks."""
    ensure_schema(conn)
    with conn:
        conn.execute("DELETE FROM chunk_lemma_fts WHERE chunk_id NOT IN (SELECT id FROM chunk)")
    where = "" if force else " AND c.lemmas IS NULL"
    rows = conn.execute(
        "SELECT c.id, c.heading_path, c.text_pl FROM chunk c JOIN source_version sv ON sv.id = c.version_id "
        f"WHERE sv.status = 'active'{where} ORDER BY c.id"
    ).fetchall()
    return [(chunk_id, lemma_source(heading, text)) for chunk_id, heading, text in rows]


def lemmatize_chunks(
    conn: sqlite3.Connection,
    lemmatizer: Lemmatizer,
    todo: list[tuple[str, str]],
    *,
    batch_size: int = BATCH_SIZE,
    progress: Callable[[int], None] = lambda _n: None,
) -> int:
    """Lemmatize and index `todo`, committing each batch, so an interrupted run resumes."""
    ensure_schema(conn)
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        results = lemmatizer.lemmas([text for _, text in batch])
        with conn:
            for (chunk_id, _), words in zip(batch, results, strict=True):
                joined = " ".join(words)
                conn.execute("UPDATE chunk SET lemmas = ? WHERE id = ?", (joined, chunk_id))
                conn.execute("DELETE FROM chunk_lemma_fts WHERE chunk_id = ?", (chunk_id,))
                conn.execute("INSERT INTO chunk_lemma_fts (chunk_id, lemmas) VALUES (?, ?)", (chunk_id, joined))
        progress(len(batch))
    return len(todo)


def lemma_coverage(conn: sqlite3.Connection) -> tuple[int, int]:
    """(active chunks with lemmas, active chunks)."""
    row = conn.execute(
        "SELECT COUNT(c.lemmas), COUNT(*) FROM chunk c JOIN source_version sv ON sv.id = c.version_id "
        "WHERE sv.status = 'active'"
    ).fetchone()
    return int(row[0]), int(row[1])


def query_terms(query: str, lemmatizer: Lemmatizer | None = None) -> list[str]:
    """Distinct lemmas of a query, without stop words, in order."""
    words = (lemmatizer or get_lemmatizer()).lemmas([query], drop_stop_words=True)[0]
    return list(dict.fromkeys(w for w in words if re.fullmatch(r"\w+", w)))


def search_lemmas(conn: sqlite3.Connection, terms: Iterable[str], k: int) -> list[str]:
    """BM25 over lemmas; any term may match, chunks matching more (and rarer) terms rank first."""
    terms = list(terms)
    if not terms:
        return []
    ensure_schema(conn)
    rows = conn.execute(
        "SELECT c.id FROM chunk_lemma_fts f JOIN chunk c ON c.id = f.chunk_id "
        "JOIN source_version sv ON sv.id = c.version_id "
        "WHERE chunk_lemma_fts MATCH ? AND sv.status = 'active' ORDER BY bm25(chunk_lemma_fts) LIMIT ?",
        (" OR ".join(f'"{t}"' for t in terms), k),
    ).fetchall()
    return [row[0] for row in rows]
