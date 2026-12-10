"""Ingests one source end to end: resolve its current text, download, parse, chunk, store.

Skips the work when the same PDF was already stored with the same parser version.
"""

import hashlib
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from navigator import corpus
from navigator.ingest.chunker import chunk_article
from navigator.ingest.eli import Amendment, EliClient
from navigator.ingest.parser import PARSER_VERSION, parse_pdf
from navigator.ingest.sources import SourceManifest


@dataclass
class IngestResult:
    source_id: str
    text_eli: str
    status: str  # "stored" or "unchanged"
    legal_state_date: str | None = None
    announced_on: str | None = None
    articles: int = 0
    repealed: int = 0
    chunks: int = 0
    amendments_after: list[Amendment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def ingest_source(
    manifest: SourceManifest, conn: sqlite3.Connection, eli: EliClient, raw_dir: Path, *, force: bool = False
) -> IngestResult:
    resolved = eli.resolve(manifest.eli)
    pdf = eli.download_pdf(resolved.text_eli, raw_dir)
    content_hash = hashlib.sha256(pdf.read_bytes()).hexdigest()
    announced = resolved.announced_on.isoformat() if resolved.announced_on else None

    if not force and corpus.is_current(conn, manifest.id, resolved.text_eli, content_hash, PARSER_VERSION):
        row = corpus.active_version(conn, manifest.id)
        return IngestResult(
            manifest.id,
            resolved.text_eli,
            "unchanged",
            legal_state_date=row["legal_state_date"] if row else None,
            announced_on=announced,
            amendments_after=resolved.amendments_after,
        )

    parsed = parse_pdf(pdf)
    if not parsed.articles:
        raise ValueError(f"{manifest.id}: no articles parsed from {pdf.name}")
    chunks = [chunk for article in parsed.articles for chunk in chunk_article(article)]
    legal_state = parsed.legal_state_date.isoformat() if parsed.legal_state_date else None
    _, index_warnings = corpus.store_version(
        conn,
        manifest,
        resolved,
        legal_state_date=legal_state,
        content_hash=content_hash,
        parser_version=PARSER_VERSION,
        chunks=chunks,
    )
    return IngestResult(
        manifest.id,
        resolved.text_eli,
        "stored",
        legal_state_date=legal_state,
        announced_on=announced,
        articles=len(parsed.articles),
        repealed=sum(a.repealed for a in parsed.articles),
        chunks=len(chunks),
        amendments_after=resolved.amendments_after,
        warnings=parsed.warnings + index_warnings,
    )
