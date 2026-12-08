"""Model roles and request settings.

Maps each role (writer, checker, classifier, utility) to a pinned OpenRouter
model id, and defines the privacy routing sent with every request. Pipeline
code names a role, never a model, so models can be swapped here alone.
"""

from enum import StrEnum
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel


class Role(StrEnum):
    WRITER = "writer"  # intake, section drafting, final report
    CHECKER = "checker"  # verifier, applicability, sentence check (different family from writer)
    CLASSIFIER = "classifier"  # profile, scenario, catalog applicability (cheap, same family as checker)
    UTILITY = "utility"  # query rewriting, translation for display (cheap)


class RoleConfig(BaseModel, frozen=True):
    """Per-role request settings. `None` means the parameter is not sent at all.

    Because PROVIDER_PREFS sets require_parameters, every parameter we send must
    be supported by the endpoint, or OpenRouter returns 404 "No endpoints found".
    Only set temperature/seed for models whose endpoints list them in
    openrouter.ai/api/v1/models/<id>/endpoints.
    """

    model: str
    max_tokens: int = 2048
    temperature: float | None = None
    seed: int | None = None


# Checked against openrouter.ai/api/v1/models on 2026-12-07: all support
# structured outputs and have zero-data-retention endpoints. They are reasoning
# models and none of their endpoints accept temperature (Claude: nor seed), so
# both stay unset; output is not fully deterministic.
ROLES: MappingProxyType[Role, RoleConfig] = MappingProxyType(
    {
        Role.WRITER: RoleConfig(model="anthropic/claude-opus-5.5", max_tokens=8192),
        Role.CHECKER: RoleConfig(model="openai/gpt-6.2-sol"),
        Role.CLASSIFIER: RoleConfig(model="openai/gpt-6-luna", max_tokens=512),
        Role.UTILITY: RoleConfig(model="anthropic/claude-haiku-5.5"),
    }
)

# Sent as `provider` on every request; LLMClient always adds it.
# data_collection=deny: skip providers that store or train on prompts.
# zdr: only zero-data-retention endpoints (the call fails if none exist).
# require_parameters: only endpoints that honour response_format json_schema.
PROVIDER_PREFS: MappingProxyType[str, Any] = MappingProxyType(
    {"data_collection": "deny", "zdr": True, "require_parameters": True}
)
