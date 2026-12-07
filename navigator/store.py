"""Local run storage in runs.sqlite.

Opens the database, creates tables on first use, and writes the log of LLM
calls. Everything here stays on this machine (*.sqlite is git-ignored).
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
