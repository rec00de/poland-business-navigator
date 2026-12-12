"""Tests for LLMClient with a fake OpenAI client: parsing, retry, error handling, routing and SQLite logging."""

import json
import sqlite3
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, Field

from navigator.config import Role, RoleConfig
from navigator.llm import CallStatus, LLMClient, strict_json_schema
from navigator.store import open_runs_db


class Verdict(BaseModel):
    label: Literal["supported", "partial", "not_mentioned", "contradicted"]
    reason: str
    quote: str | None = None


def completion(content: str, *, cost: float = 0.001) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "gen-1",
            "object": "chat.completion",
            "created": 0,
            "model": "openai/gpt-6.2-sol-20261201",
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "cost": cost},
        }
    )


class FakeCompletions:
    def __init__(self, replies: list[ChatCompletion | Exception]) -> None:
        self.replies = replies
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> ChatCompletion:
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_client(replies: list[ChatCompletion | Exception]) -> tuple[LLMClient, FakeCompletions, sqlite3.Connection]:
    fake = FakeCompletions(replies)
    db = open_runs_db(":memory:")
    client = LLMClient(db, openai_client=SimpleNamespace(chat=SimpleNamespace(completions=fake)))  # type: ignore[arg-type]
    return client, fake, db


MESSAGES = [{"role": "user", "content": "check this"}]
GOOD = '{"label": "supported", "reason": "art. 22 says so", "quote": "art. 22"}'


def rows(db: sqlite3.Connection) -> list[sqlite3.Row]:
    return db.execute("SELECT * FROM llm_call ORDER BY id").fetchall()


def test_valid_reply_is_parsed_and_logged() -> None:
    client, _, db = make_client([completion(GOOD)])
    result = client.structured(Role.CHECKER, MESSAGES, Verdict, prompt_version="support@1", run_id="r1")

    assert result.ok and result.attempts == 1
    assert result.parsed == Verdict(label="supported", reason="art. 22 says so", quote="art. 22")
    assert result.model == "openai/gpt-6.2-sol-20261201"
    [row] = rows(db)
    assert row["id"] == result.call_id
    assert (row["status"], row["role"], row["run_id"], row["prompt_version"]) == ("ok", "checker", "r1", "support@1")
    assert (row["prompt_tokens"], row["completion_tokens"], row["cost_usd"]) == (100, 20, 0.001)
    assert row["response_text"] == GOOD


def test_invalid_then_valid_retries_once() -> None:
    client, fake, db = make_client([completion("not json"), completion(GOOD)])
    result = client.structured(Role.CHECKER, MESSAGES, Verdict, prompt_version="v1")

    assert result.ok and result.attempts == 2
    assert len(fake.calls) == 2
    [row] = rows(db)
    assert row["attempts"] == 2 and row["prompt_tokens"] == 200
    assert row["cost_usd"] == pytest.approx(0.002)


def test_invalid_twice_returns_error_without_raising() -> None:
    bad_label = '{"label": "maybe", "reason": "x", "quote": null}'
    client, _, db = make_client([completion("not json"), completion(bad_label)])
    result = client.structured(Role.CHECKER, MESSAGES, Verdict, prompt_version="v1")

    assert result.status is CallStatus.ERROR and result.parsed is None
    assert result.attempts == 2 and "schema validation failed" in (result.error or "")
    [row] = rows(db)
    assert row["status"] == "error" and row["response_text"] == bad_label


def test_api_error_is_logged_and_raised() -> None:
    client, _, db = make_client([RuntimeError("no ZDR endpoint")])
    with pytest.raises(RuntimeError):
        client.structured(Role.CHECKER, MESSAGES, Verdict, prompt_version="v1")
    [row] = rows(db)
    assert row["status"] == "api_error" and "no ZDR endpoint" in row["error"]


def test_every_request_carries_privacy_routing_and_schema() -> None:
    client, fake, db = make_client([completion(GOOD)])
    client.structured(Role.CHECKER, MESSAGES, Verdict, prompt_version="v1")

    [request] = fake.calls
    assert request["model"] == "openai/gpt-6.2-sol"
    assert "temperature" not in request and "seed" not in request  # unsupported by these models
    assert request["extra_body"]["provider"] == {"data_collection": "deny", "zdr": True, "require_parameters": True}
    fmt = request["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert json.loads(rows(db)[0]["request_json"])["extra_body"]["provider"]["zdr"] is True


class Inner(BaseModel):
    title: str  # a field literally named "title" must survive
    n: int = 3


class Outer(BaseModel):
    inner: Inner = Field(description="kept after inlining")
    items: list[Inner]
    note: str | None = None


def test_strict_json_schema() -> None:
    schema = strict_json_schema(Outer)

    assert "$defs" not in json.dumps(schema) and "$ref" not in json.dumps(schema)
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["inner", "items", "note"]
    inner = schema["properties"]["inner"]
    assert inner["required"] == ["title", "n"] and inner["additionalProperties"] is False
    assert inner["description"] == "kept after inlining"
    assert "default" not in inner["properties"]["n"]
    assert schema["properties"]["items"]["items"]["additionalProperties"] is False


def test_sampling_params_sent_only_when_configured() -> None:
    fake = FakeCompletions([completion(GOOD)])
    roles = {Role.CHECKER: RoleConfig(model="x/y", temperature=0.0, seed=7)}
    client = LLMClient(open_runs_db(":memory:"), roles=roles, openai_client=SimpleNamespace(chat=SimpleNamespace(completions=fake)))  # type: ignore[arg-type]
    client.structured(Role.CHECKER, MESSAGES, Verdict, prompt_version="v1")
    assert fake.calls[0]["temperature"] == 0.0 and fake.calls[0]["seed"] == 7
