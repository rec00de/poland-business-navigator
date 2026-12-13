"""Local run storage in runs.sqlite.

Opens the database, creates tables on first use, and writes the log of LLM
calls plus each run's facts, claims and report, so every report sentence can
be traced back to a claim, its quote and the chunk it came from.
Everything here stays on this machine (*.sqlite is git-ignored).
"""

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_call (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at        TEXT    NOT NULL,
    run_id            TEXT,
    role              TEXT    NOT NULL,
    model             TEXT    NOT NULL,
    prompt_version    TEXT    NOT NULL,
    request_json      TEXT    NOT NULL,
    response_text     TEXT,
    status            TEXT    NOT NULL,  -- ok | error | api_error
    attempts          INTEGER NOT NULL,
    error             TEXT,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd          REAL,
    latency_ms        INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS llm_call_run ON llm_call(run_id);

CREATE TABLE IF NOT EXISTS run (
    id              TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    as_of_date      TEXT NOT NULL,
    corpus_json     TEXT NOT NULL,  -- source id -> text_eli and legal-state date used
    catalog_git_sha TEXT,
    config_json     TEXT NOT NULL,  -- role -> model id
    total_cost_usd  REAL
);
CREATE TABLE IF NOT EXISTS fact (
    run_id            TEXT    NOT NULL REFERENCES run(id),
    key               TEXT    NOT NULL,
    value_json        TEXT,
    status            TEXT    NOT NULL,  -- known | unknown | declined
    confirmed_by_user INTEGER NOT NULL,
    PRIMARY KEY (run_id, key)
);
CREATE TABLE IF NOT EXISTS claim (
    id            TEXT    NOT NULL,  -- C1, C2, ... unique within a run
    run_id        TEXT    NOT NULL REFERENCES run(id),
    obligation_id TEXT    NOT NULL,
    section       TEXT    NOT NULL,
    text_en       TEXT    NOT NULL,
    claim_type    TEXT    NOT NULL,
    citations_json TEXT   NOT NULL,  -- [{chunk_id, unit_path, quote}]
    attempt       INTEGER NOT NULL,  -- 1, or 2 after a regeneration
    final_label   TEXT    NOT NULL,  -- quote_checked | dropped (confidence labels come with verification)
    note          TEXT,              -- why it was dropped
    PRIMARY KEY (run_id, id)
);
CREATE TABLE IF NOT EXISTS report (
    run_id                 TEXT PRIMARY KEY REFERENCES run(id),
    markdown               TEXT NOT NULL,
    claim_ids_in_order_json TEXT NOT NULL,
    disclaimer_version     TEXT NOT NULL
);
"""


@dataclass
class LLMCallLog:
    run_id: str | None
    role: str
    model: str
    prompt_version: str
    request: dict[str, Any]
    response_text: str | None
    status: str
    attempts: int
    error: str | None
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None
    latency_ms: int


def open_runs_db(path: Path | str) -> sqlite3.Connection:
    """Open (or create) runs.sqlite and make sure all tables exist."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def insert_llm_call(conn: sqlite3.Connection, log: LLMCallLog) -> int:
    """Write one LLM call row and return its id."""
    row = asdict(log)
    row["request_json"] = json.dumps(row.pop("request"), ensure_ascii=False)
    row["created_at"] = datetime.now(UTC).isoformat(timespec="milliseconds")
    cols = ", ".join(row)
    marks = ", ".join(f":{c}" for c in row)
    with conn:
        cur = conn.execute(f"INSERT INTO llm_call ({cols}) VALUES ({marks})", row)
    return int(cur.lastrowid)


def insert_run(
    conn: sqlite3.Connection,
    run_id: str,
    *,
    as_of_date: str,
    corpus: dict[str, Any],
    catalog_git_sha: str | None,
    config: dict[str, str],
) -> None:
    with conn:
        conn.execute(
            "INSERT INTO run (id, created_at, as_of_date, corpus_json, catalog_git_sha, config_json) VALUES (?, ?, ?, ?, ?, ?)",
            (
                run_id,
                datetime.now(UTC).isoformat(timespec="seconds"),
                as_of_date,
                json.dumps(corpus, ensure_ascii=False),
                catalog_git_sha,
                json.dumps(config),
            ),
        )


def finish_run(conn: sqlite3.Connection, run_id: str) -> float:
    """Store the run's total cost, summed from its logged calls, and return it."""
    total = conn.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM llm_call WHERE run_id = ?", (run_id,)).fetchone()[0]
    with conn:
        conn.execute("UPDATE run SET total_cost_usd = ? WHERE id = ?", (total, run_id))
    return float(total)


def save_facts(conn: sqlite3.Connection, run_id: str, facts: dict[str, dict[str, Any]]) -> None:
    """`facts`: FactSheet.model_dump(mode="json"). Replaces earlier facts of the run."""
    with conn:
        conn.execute("DELETE FROM fact WHERE run_id = ?", (run_id,))
        conn.executemany(
            "INSERT INTO fact (run_id, key, value_json, status, confirmed_by_user) VALUES (?, ?, ?, ?, ?)",
            [
                (run_id, key, json.dumps(f["value"], ensure_ascii=False), f["status"], int(f["confirmed_by_user"]))
                for key, f in facts.items()
            ],
        )


@dataclass
class ClaimRow:
    id: str
    obligation_id: str
    section: str
    text_en: str
    claim_type: str
    citations: list[dict[str, str]]
    attempt: int
    final_label: str
    note: str | None = None


def save_claims(conn: sqlite3.Connection, run_id: str, claims: list[ClaimRow]) -> None:
    with conn:
        conn.executemany(
            "INSERT INTO claim (id, run_id, obligation_id, section, text_en, claim_type, citations_json, attempt, "
            "final_label, note) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (c.id, run_id, c.obligation_id, c.section, c.text_en, c.claim_type,
                 json.dumps(c.citations, ensure_ascii=False), c.attempt, c.final_label, c.note)
                for c in claims
            ],  # fmt: skip
        )


def save_report(
    conn: sqlite3.Connection, run_id: str, markdown: str, claim_ids_in_order: list[str], disclaimer_version: str
) -> None:
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO report (run_id, markdown, claim_ids_in_order_json, disclaimer_version) VALUES (?, ?, ?, ?)",
            (run_id, markdown, json.dumps(claim_ids_in_order), disclaimer_version),
        )
