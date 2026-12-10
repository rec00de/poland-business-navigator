"""Obligation catalog: the card format and the loader for data/pl/catalog/*.yaml.

A card names one obligation, the condition on FactSheet facts under which it
applies (`applies_when`), and its legal basis. Loading validates every card:
unknown facts, impossible values, unknown acts and duplicate ids fail here,
not in the middle of a run.
"""

from collections.abc import Collection
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "pl"


# --- Conditions --------------------------------------------------------------


class FactCondition(BaseModel):
    """Compare one fact with a value, using exactly one operator.

    eq / ne: equal, not equal          gt / gte / lt / lte: numbers only
    in: value is one of a list         contains: a list fact includes the value
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    fact: str
    eq: Any = None
    ne: Any = None
    gt: int | None = None
    gte: int | None = None
    lt: int | None = None
    lte: int | None = None
    in_: list[Any] | None = Field(default=None, alias="in")
    contains: Any = None

    @model_validator(mode="after")
    def _one_operator(self) -> "FactCondition":
        ops = self.model_fields_set - {"fact"}
        if len(ops) != 1:
            raise ValueError(f"condition on {self.fact!r} needs exactly one operator, got {sorted(ops) or 'none'}")
        return self

    @property
    def operator(self) -> tuple[str, Any]:
        (name,) = self.model_fields_set - {"fact"}
        return name, getattr(self, name)


class AllOf(BaseModel):
    model_config = ConfigDict(extra="forbid")
    all: list["Condition"] = Field(min_length=1)


class AnyOf(BaseModel):
    model_config = ConfigDict(extra="forbid")
    any: list["Condition"] = Field(min_length=1)


class NotOf(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    not_: "Condition" = Field(alias="not")


Condition = AllOf | AnyOf | NotOf | FactCondition
for _model in (AllOf, AnyOf, NotOf):
    _model.model_rebuild()


# --- Cards -------------------------------------------------------------------


class LegalBasis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    act: str = Field(description="Source id from data/pl/sources/, e.g. vat")
    unit: str = Field(description="Unit path as in the corpus, e.g. 'art. 96 ust. 1'")


class ObligationCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^pl(\.[a-z0-9_]+)+$")
    title: str
    section: str
    scenarios: list[str] = Field(min_length=1)
    status: Literal["draft", "reviewed"]  # draft: legal basis not yet checked against the text
    applies_when: Condition
    legal_basis: list[LegalBasis] = Field(min_length=1)
    authority: str
    flags: list[Literal["always_review"]] = []
    reviewed_on: date | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _reviewed_has_date(self) -> "ObligationCard":
        if self.status == "reviewed" and self.reviewed_on is None:
            raise ValueError(f"{self.id}: a reviewed card needs reviewed_on")
        return self


def load_catalog(directory: Path = DATA_DIR / "catalog", acts: Collection[str] | None = None) -> list[ObligationCard]:
    """Load and validate every card. Raises ValueError naming the file at fault.

    `acts` are the valid `legal_basis.act` values; by default the ids of the
    source manifests in data/pl/sources/.
    """
    from navigator.ingest.sources import load_sources
    from navigator.rules import check_condition  # rules imports this module

    acts = set(load_sources()) if acts is None else set(acts)
    cards: list[ObligationCard] = []
    seen: dict[str, Path] = {}
    for path in sorted(directory.glob("*.yaml")):
        try:
            card = ObligationCard.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
            check_condition(card.applies_when)
            for basis in card.legal_basis:
                if basis.act not in acts:
                    raise ValueError(f"unknown act {basis.act!r}; add a manifest to data/pl/sources/")
        except ValueError as exc:  # pydantic's ValidationError is a ValueError
            raise ValueError(f"{path.name}: {exc}") from exc
        if card.id in seen:
            raise ValueError(f"{path.name}: duplicate card id {card.id!r} (also in {seen[card.id].name})")
        seen[card.id] = path
        cards.append(card)
    return cards
