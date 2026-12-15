"""Query rewriting: an English research question -> 2 Polish queries in statutory wording.

Statutes never say "withhold tax from salaries"; they say "płatnik oblicza i
pobiera zaliczki na podatek". The `utility` role (a cheap model) writes the
question the way the act would, which helps both search methods: vectors
compare Polish with Polish, and word search finds the actual words.

Only the question goes to the model (in the pipeline: a card title and the
research task, never the user's description). Answers are cached in
runs.sqlite per (question, prompt version, model), so evals and repeated
runs cost nothing after the first call, and every call is logged in llm_call
like the rest of the pipeline.
"""

import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from navigator.config import ROLES, Role
from navigator.llm import LLMClient

PROMPT_VERSION = "rewrite@1"
N_QUERIES = 2

SYSTEM = """You write search queries for a search engine over Polish statutes (full text and semantic search).
You get a research question, usually in English, about an obligation under Polish law.
Write 2 queries in Polish, each 5 to 15 words, in the wording the statute itself would use:
- statutory terms, e.g. "płatnik składek", "podatnik", "obowiązany", "zgłoszenie", "zezwolenie na pracę", "zakład pracy", "osoba prawna"
- the two queries should approach the obligation from different sides (who must do it; what must be done or what it is called)
- no article numbers, no act names, no English words, no answer to the question
"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS query_rewrite (
    question       TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model          TEXT NOT NULL,
    queries_json   TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    PRIMARY KEY (question, prompt_version, model)
);
"""

Rewriter = Callable[[str], list[str]]


class RewriteOutput(BaseModel):
    queries: list[str] = Field(description="Exactly 2 Polish search queries in statutory wording.")


def build_messages(question: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Research question: {question}"}]


class LLMRewriter:
    """Rewrites through the `utility` role, with a cache table in runs.sqlite."""

    def __init__(self, client: LLMClient, runs_conn: sqlite3.Connection) -> None:
        self._client = client
        self._db = runs_conn
        self._db.executescript(SCHEMA)
        self._model = ROLES[Role.UTILITY].model

    def __call__(self, question: str) -> list[str]:
        key = (question, PROMPT_VERSION, self._model)
        row = self._db.execute(
            "SELECT queries_json FROM query_rewrite WHERE question = ? AND prompt_version = ? AND model = ?", key
        ).fetchone()
        if row is not None:
            return json.loads(row[0])
        result = self._client.structured(
            Role.UTILITY, build_messages(question), RewriteOutput, prompt_version=PROMPT_VERSION
        )
        if not result.ok or result.parsed is None:
            raise RuntimeError(f"Query rewriting failed: {result.error}")
        queries = [q.strip() for q in result.parsed.queries if q.strip()][:N_QUERIES]
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO query_rewrite VALUES (?, ?, ?, ?, ?)",
                (*key, json.dumps(queries, ensure_ascii=False), datetime.now(UTC).isoformat(timespec="seconds")),
            )
        return queries


_rewriter: Rewriter | None = None


def set_rewriter(rewriter: Rewriter | None) -> None:
    """Use another rewriter (tests use a fake one)."""
    global _rewriter
    _rewriter = rewriter


def get_rewriter() -> Rewriter:
    global _rewriter
    if _rewriter is None:
        from navigator.settings import get_settings
        from navigator.store import open_runs_db

        settings = get_settings()
        runs = open_runs_db(settings.runs_db)
        _rewriter = LLMRewriter(LLMClient(runs, settings=settings), runs)
    return _rewriter


def rewrite(question: str) -> list[str]:
    """The Polish rewrites of `question`; raises RuntimeError when the model call fails."""
    try:
        return get_rewriter()(question)
    except RuntimeError:
        raise
    except Exception as exc:  # no API key, network, credits: one clear message for the CLI
        raise RuntimeError(f"Query rewriting failed: {type(exc).__name__}: {exc}") from exc
