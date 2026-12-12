"""LLMClient: every model call goes through here.

Picks the model for a role, sends one structured-output request to OpenRouter
with the privacy routing from config.py, validates the reply against a
Pydantic model (one retry on failure), and logs the call to runs.sqlite with
tokens, cost and latency.
"""

import copy
import sqlite3
import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from navigator.config import PROVIDER_PREFS, ROLES, Role, RoleConfig
from navigator.settings import Settings, get_settings
from navigator.store import LLMCallLog, insert_llm_call

MAX_ATTEMPTS = 2  # first try + one retry on schema-validation failure


class CallStatus(StrEnum):
    OK = "ok"
    ERROR = "error"  # reply never matched the schema; later steps treat this as `uncertain`
    API_ERROR = "api_error"  # request itself failed; logged, then raised


@dataclass
class CallResult[T: BaseModel]:
    call_id: int
    status: CallStatus
    parsed: T | None
    raw_text: str | None
    model: str
    attempts: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None
    latency_ms: int
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is CallStatus.OK


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON Schema for `model` in the form strict structured outputs accept.

    Inlines $defs, marks every property required, forbids extra properties,
    and drops `title`/`default`. Recursive models are not supported.
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            # Keep keys set next to the $ref (e.g. a field's description).
            target = copy.deepcopy(defs[node["$ref"].rsplit("/", 1)[-1]])
            target.update({k: v for k, v in node.items() if k != "$ref"})
            return walk(target)
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key == "properties":
                out[key] = {name: walk(sub) for name, sub in value.items()}
            elif key not in ("title", "default"):
                out[key] = walk(value)
        if out.get("type") == "object":
            out["required"] = list(out.get("properties", {}))
            out["additionalProperties"] = False
        return out

    return walk(schema)


class LLMClient:
    """Role-based client over OpenRouter that logs every call."""

    def __init__(
        self,
        db: sqlite3.Connection,
        *,
        settings: Settings | None = None,
        roles: Mapping[Role, RoleConfig] = ROLES,
        openai_client: OpenAI | None = None,
    ) -> None:
        self._db = db
        self._roles = roles
        if openai_client is None:
            settings = settings or get_settings()
            headers = {"X-Title": settings.openrouter_app_name}
            if settings.openrouter_app_url:
                headers["HTTP-Referer"] = settings.openrouter_app_url
            openai_client = OpenAI(
                api_key=settings.require_api_key(),
                base_url=settings.openrouter_base_url,
                default_headers=headers,
            )
        self._client = openai_client

    def structured[T: BaseModel](
        self,
        role: Role,
        messages: list[dict[str, str]],
        schema: type[T],
        *,
        prompt_version: str,
        run_id: str | None = None,
    ) -> CallResult[T]:
        """Send one structured-output request and return the validated answer.

        Returns status `error` (not an exception) when the reply fails schema
        validation twice. Raises when the API call itself fails.
        """
        cfg = self._roles[role]
        request = self._build_request(cfg, messages, schema)

        model = cfg.model
        raw: str | None = None
        parsed: T | None = None
        error: str | None = None
        attempts = prompt_tokens = completion_tokens = 0
        cost: float | None = None
        start = time.perf_counter()

        def log(status: CallStatus) -> int:
            return insert_llm_call(
                self._db,
                LLMCallLog(
                    run_id=run_id,
                    role=role.value,
                    model=model,
                    prompt_version=prompt_version,
                    request=request,
                    response_text=raw,
                    status=status.value,
                    attempts=attempts,
                    error=error,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost,
                    latency_ms=int((time.perf_counter() - start) * 1000),
                ),
            )

        try:
            while attempts < MAX_ATTEMPTS:
                attempts += 1
                response = self._client.chat.completions.create(**request)
                model = response.model or model
                if response.usage is not None:
                    prompt_tokens += response.usage.prompt_tokens
                    completion_tokens += response.usage.completion_tokens
                    call_cost = getattr(response.usage, "cost", None)  # OpenRouter extension
                    if call_cost is not None:
                        cost = (cost or 0.0) + float(call_cost)
                raw = response.choices[0].message.content if response.choices else None
                try:
                    parsed = schema.model_validate_json(raw or "")
                    error = None
                    break
                except ValidationError as exc:
                    error = f"schema validation failed: {exc.error_count()} error(s): {exc.errors()[0]['msg']}"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            log(CallStatus.API_ERROR)
            raise

        status = CallStatus.OK if parsed is not None else CallStatus.ERROR
        call_id = log(status)
        return CallResult(
            call_id=call_id,
            status=status,
            parsed=parsed,
            raw_text=raw,
            model=model,
            attempts=attempts,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
            latency_ms=int((time.perf_counter() - start) * 1000),
            error=error,
        )

    @staticmethod
    def _build_request(
        cfg: RoleConfig, messages: list[dict[str, str]], schema: type[BaseModel]
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "max_tokens": cfg.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "strict": True, "schema": strict_json_schema(schema)},
            },
            "extra_body": {"provider": dict(PROVIDER_PREFS), "usage": {"include": True}},
        }
        # Only send sampling params a role opts into (see RoleConfig).
        if cfg.temperature is not None:
            request["temperature"] = cfg.temperature
        if cfg.seed is not None:
            request["seed"] = cfg.seed
        return request
