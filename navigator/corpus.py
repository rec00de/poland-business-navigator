"""The shared legal corpus in corpus.sqlite: schema, writing an act version, and lookups.

Tables follow the design doc: `source` (one row per act), `source_version`
(one consolidated text of it, with its legal-state date and the amendments
published after it), `chunk` (retrieval passages), `chunk_fts` (full-text
search, diacritics-insensitive until lemmas exist) and `unit_index` (every
address like "art. 113 ust. 1" -> the chunk holding it).
"""

import json
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from navigator.ingest.chunker import Chunk, normalize_unit_path
from navigator.ingest.eli import ResolvedText
from navigator.ingest.sources import SourceManifest

SCHEMA = """
CREATE TABLE IF NOT EXISTS source (
    id             TEXT PRIMARY KEY,
    kind           TEXT    NOT NULL,
    authority_rank INTEGER NOT NULL,
    title          TEXT    NOT NULL,
    eli_id         TEXT    NOT NULL,
    url            TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS source_version (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id             TEXT    NOT NULL REFERENCES source(id),
    text_eli              TEXT    NOT NULL,  -- document parsed: consolidated text or the act itself
    consolidated          INTEGER NOT NULL,
    legal_state_date      TEXT,              -- "stan prawny na dzień" from the announcement, if stated
    announced_on          TEXT,              -- announcement date of text_eli
    amendments_after_json TEXT    NOT NULL,  -- amendments published after this text: not reflected in it
    retrieved_at          TEXT    NOT NULL,
    content_hash          TEXT    NOT NULL,  -- sha256 of the PDF
    parser_version        TEXT    NOT NULL,
    status                TEXT    NOT NULL CHECK (status IN ('active', 'superseded'))
);
CREATE TABLE IF NOT EXISTS chunk (
    id           TEXT PRIMARY KEY,
    version_id   INTEGER NOT NULL REFERENCES source_version(id),
    seq          INTEGER NOT NULL,
    unit_path    TEXT    NOT NULL,
    heading_path TEXT    NOT NULL,
    page         INTEGER,
    text_pl      TEXT    NOT NULL,
    text_en      TEXT,               -- machine translation, later
    lemmas       TEXT                -- for FTS over lemmas, later
);
CREATE TABLE IF NOT EXISTS unit_index (
    version_id INTEGER NOT NULL,
    unit_path  TEXT    NOT NULL,
    chunk_id   TEXT    NOT NULL,
    PRIMARY KEY (version_id, unit_path)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(  -- text_pl here is fold()ed: ł -> l
    chunk_id UNINDEXED, text_pl, tokenize = "unicode61 remove_diacritics 2"
);
"""

ELI_URL = "https://eli.gov.pl/eli/"


def open_corpus_db(path: Path | str) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def active_version(conn: sqlite3.Connection, source_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM source_version WHERE source_id = ? AND status = 'active'", (source_id,)
    ).fetchone()


def is_current(conn: sqlite3.Connection, source_id: str, text_eli: str, content_hash: str, parser_version: str) -> bool:
    row = active_version(conn, source_id)
    return bool(
        row
        and row["text_eli"] == text_eli
        and row["content_hash"] == content_hash
        and row["parser_version"] == parser_version
    )


def fold(text: str) -> str:
    """Text as indexed for search. FTS5 strips diacritics (ą->a, ś->s) but treats ł as its own letter."""
    return text.replace("ł", "l").replace("Ł", "L")


def _slug(unit_path: str) -> str:
    return re.sub(r"[^0-9a-z^–]+", "-", unit_path.lower()).strip("-")


def store_version(
    conn: sqlite3.Connection,
    manifest: SourceManifest,
    resolved: ResolvedText,
    *,
    legal_state_date: str | None,
    content_hash: str,
    parser_version: str,
    chunks: Sequence[Chunk],
) -> tuple[int, list[str]]:
    """Write one parsed act version and make it active. Returns its id and index warnings.

    Re-ingesting the same document replaces its previous rows; a different
    document (a newer consolidated text) supersedes the old version.
    """
    warnings: list[str] = []
    now = datetime.now(UTC).isoformat(timespec="seconds")
    with conn:
        conn.execute(
            "INSERT INTO source (id, kind, authority_rank, title, eli_id, url) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET kind=excluded.kind, authority_rank=excluded.authority_rank, "
            "title=excluded.title, eli_id=excluded.eli_id, url=excluded.url",
            (manifest.id, manifest.kind, manifest.authority_rank, manifest.title, manifest.eli, ELI_URL + manifest.eli),
        )
        for old in conn.execute(
            "SELECT id FROM source_version WHERE source_id = ? AND text_eli = ?", (manifest.id, resolved.text_eli)
        ).fetchall():
            _delete_version(conn, old["id"])
        conn.execute("UPDATE source_version SET status = 'superseded' WHERE source_id = ?", (manifest.id,))
        cur = conn.execute(
            "INSERT INTO source_version (source_id, text_eli, consolidated, legal_state_date, announced_on, "
            "amendments_after_json, retrieved_at, content_hash, parser_version, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active')",
            (
                manifest.id,
                resolved.text_eli,
                int(resolved.consolidated),
                legal_state_date,
                resolved.announced_on.isoformat() if resolved.announced_on else None,
                json.dumps([asdict(a) for a in resolved.amendments_after], ensure_ascii=False),
                now,
                content_hash,
                parser_version,
            ),
        )
        version_id = int(cur.lastrowid)
        prefix = f"{manifest.id}:{resolved.text_eli.replace('/', '-')}"
        used: set[str] = set()
        for seq, chunk in enumerate(chunks):
            chunk_id, n = f"{prefix}:{_slug(chunk.unit_path)}", 2
            while chunk_id in used:
                chunk_id, n = f"{prefix}:{_slug(chunk.unit_path)}~{n}", n + 1
            used.add(chunk_id)
            conn.execute(
                "INSERT INTO chunk (id, version_id, seq, unit_path, heading_path, page, text_pl) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (chunk_id, version_id, seq, chunk.unit_path, " > ".join(chunk.heading_path), chunk.page, chunk.text),
            )
            conn.execute("INSERT INTO chunk_fts (chunk_id, text_pl) VALUES (?, ?)", (chunk_id, fold(chunk.text)))
            for path in chunk.paths:
                inserted = conn.execute(
                    "INSERT OR IGNORE INTO unit_index (version_id, unit_path, chunk_id) VALUES (?, ?, ?)",
                    (version_id, path, chunk_id),
                ).rowcount
                if not inserted:
                    warnings.append(f"{path} appears more than once; the index keeps the first")
    return version_id, warnings


def _delete_version(conn: sqlite3.Connection, version_id: int) -> None:
    conn.execute(
        "DELETE FROM chunk_fts WHERE chunk_id IN (SELECT id FROM chunk WHERE version_id = ?)", (version_id,)
    )
    conn.execute("DELETE FROM unit_index WHERE version_id = ?", (version_id,))
    conn.execute("DELETE FROM chunk WHERE version_id = ?", (version_id,))
    conn.execute("DELETE FROM source_version WHERE id = ?", (version_id,))


# A chunk with what a citation needs from its act and version.
_CHUNK_WITH_SOURCE = (
    "SELECT c.*, sv.source_id, sv.text_eli, sv.legal_state_date, sv.announced_on, sv.amendments_after_json, "
    "s.title AS act_title, s.kind AS source_kind, s.authority_rank "
    "FROM chunk c JOIN source_version sv ON sv.id = c.version_id JOIN source s ON s.id = sv.source_id "
)


def get_unit(conn: sqlite3.Connection, source_id: str, unit_path: str) -> sqlite3.Row | None:
    """The chunk holding `unit_path` in the active version of a source, or None."""
    return conn.execute(
        _CHUNK_WITH_SOURCE + "JOIN unit_index u ON u.chunk_id = c.id AND u.version_id = sv.id "
        "WHERE sv.source_id = ? AND sv.status = 'active' AND u.unit_path = ?",
        (source_id, normalize_unit_path(unit_path)),
    ).fetchone()


def get_active_chunk(conn: sqlite3.Connection, chunk_id: str) -> sqlite3.Row | None:
    """A chunk of an active version, with its source columns (as get_unit), or None."""
    return conn.execute(_CHUNK_WITH_SOURCE + "WHERE c.id = ? AND sv.status = 'active'", (chunk_id,)).fetchone()


def get_chunk(conn: sqlite3.Connection, chunk_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM chunk WHERE id = ?", (chunk_id,)).fetchone()


def snapshot(conn: sqlite3.Connection) -> dict[str, dict[str, object]]:
    """Which text of each act is active: stored with every run so a report can be dated."""
    rows = conn.execute(
        "SELECT source_id, text_eli, legal_state_date, announced_on, amendments_after_json "
        "FROM source_version WHERE status = 'active' ORDER BY source_id"
    ).fetchall()
    return {
        r["source_id"]: {
            "text_eli": r["text_eli"],
            "legal_state_date": r["legal_state_date"],
            "announced_on": r["announced_on"],
            "amendments_after": len(json.loads(r["amendments_after_json"])),
        }
        for r in rows
    }


def search(conn: sqlite3.Connection, query: str, limit: int = 6) -> list[sqlite3.Row]:
    """Full-text search (BM25) over active chunks. Words are matched as given, diacritics ignored."""
    terms = " ".join(f'"{t}"' for t in re.findall(r"\w+", fold(query)))
    if not terms:
        return []
    return conn.execute(
        "SELECT c.*, sv.source_id, bm25(chunk_fts) AS score FROM chunk_fts "
        "JOIN chunk c ON c.id = chunk_fts.chunk_id JOIN source_version sv ON sv.id = c.version_id "
        "WHERE chunk_fts MATCH ? AND sv.status = 'active' ORDER BY score LIMIT ?",
        (terms, limit),
    ).fetchall()
