"""Decides which obligation cards apply, by testing their conditions against a FactSheet.

Plain code, no model: this is where "a model never decides which obligations
exist" is enforced. Each card gets one of three results:

- applies: the condition holds on known facts
- does_not_apply: the condition fails on known facts
- depends_on_missing_fact: the answer hinges on facts that are unknown or
  declined; those facts become follow-up questions or open questions

Logic is three-valued: in `all`, one false wins over missing facts; in `any`,
one true wins over missing facts. So we only ask about facts that matter.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from navigator.catalog import AllOf, AnyOf, Condition, FactCondition, NotOf, ObligationCard
from navigator.schemas import Fact, FactSheet, FactStatus

# EU member states, EEA (IS, LI, NO) and Switzerland: their citizens have the
# same right to do business in Poland as Poles.
EU_EEA_CH = frozenset(
    "AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE IS LI NO CH".split()
)


def _in_eu_eea(source: Fact[str]) -> Fact[bool]:
    if not source.known:
        return Fact(status=source.status)
    return Fact(value=source.value in EU_EEA_CH, status=FactStatus.KNOWN)


def _citizenship_eu_eea(sheet: FactSheet) -> Fact[bool]:
    return _in_eu_eea(sheet.citizenship_country)


def _company_eu_eea(sheet: FactSheet) -> Fact[bool]:
    return _in_eu_eea(sheet.company_country)


# Facts computed in code from other facts, usable in conditions like stored ones.
DERIVED_FACTS: dict[str, tuple[type, Callable[[FactSheet], Fact[Any]]]] = {
    "citizenship_eu_eea": (bool, _citizenship_eu_eea),
    "company_eu_eea": (bool, _company_eu_eea),
}

# The stored fact each derived fact comes from: what to ask, or report as missing.
DERIVED_FROM: dict[str, str] = {"citizenship_eu_eea": "citizenship_country", "company_eu_eea": "company_country"}


class Applicability(StrEnum):
    APPLIES = "applies"
    DOES_NOT_APPLY = "does_not_apply"
    DEPENDS_ON_MISSING_FACT = "depends_on_missing_fact"


@dataclass(frozen=True)
class RuleResult:
    status: Applicability
    missing_facts: tuple[str, ...] = ()


def lookup_fact(sheet: FactSheet, key: str) -> Fact[Any]:
    if key in DERIVED_FACTS:
        return DERIVED_FACTS[key][1](sheet)
    return sheet.get(key)


def evaluate(condition: Condition, sheet: FactSheet) -> RuleResult:
    """Evaluate one condition against the facts."""
    missing: set[str] = set()
    value = _eval(condition, sheet, missing)
    if value is True:
        return RuleResult(Applicability.APPLIES)
    if value is False:
        return RuleResult(Applicability.DOES_NOT_APPLY)
    return RuleResult(Applicability.DEPENDS_ON_MISSING_FACT, tuple(sorted(missing)))


def evaluate_catalog(cards: Iterable[ObligationCard], sheet: FactSheet) -> dict[str, RuleResult]:
    """Evaluate every card; keys are card ids, in catalog order."""
    return {card.id: evaluate(card.applies_when, sheet) for card in cards}


def _eval(cond: Condition, sheet: FactSheet, missing: set[str]) -> bool | None:
    """True, False, or None when it depends on missing facts (collected in `missing`)."""
    if isinstance(cond, FactCondition):
        return _eval_leaf(cond, sheet, missing)
    if isinstance(cond, NotOf):
        inner = _eval(cond.not_, sheet, missing)
        return None if inner is None else not inner
    if isinstance(cond, AllOf):
        results = [_eval(c, sheet, set()) for c in cond.all]
        if False in results:
            return False
        if None in results:
            for c, r in zip(cond.all, results, strict=True):
                if r is None:
                    _eval(c, sheet, missing)
            return None
        return True
    if isinstance(cond, AnyOf):
        results = [_eval(c, sheet, set()) for c in cond.any]
        if True in results:
            return True
        if None in results:
            for c, r in zip(cond.any, results, strict=True):
                if r is None:
                    _eval(c, sheet, missing)
            return None
        return False
    raise TypeError(f"unknown condition {cond!r}")


def _eval_leaf(cond: FactCondition, sheet: FactSheet, missing: set[str]) -> bool | None:
    fact = lookup_fact(sheet, cond.fact)
    if not fact.known:
        missing.add(cond.fact)
        return None
    value = fact.value
    op, arg = cond.operator
    match op:
        case "eq":
            return value == arg
        case "ne":
            return value != arg
        case "gt":
            return value > arg
        case "gte":
            return value >= arg
        case "lt":
            return value < arg
        case "lte":
            return value <= arg
        case "in_":
            return value in arg
        case "contains":
            return arg in value
    raise ValueError(f"unknown operator {op!r}")


# --- Load-time checks ----------------------------------------------------------


def check_condition(cond: Condition) -> None:
    """Raise ValueError if a condition names an unknown fact or a value the fact can never take."""
    if isinstance(cond, AllOf):
        for c in cond.all:
            check_condition(c)
    elif isinstance(cond, AnyOf):
        for c in cond.any:
            check_condition(c)
    elif isinstance(cond, NotOf):
        check_condition(cond.not_)
    else:
        _check_leaf(cond)


def _check_leaf(cond: FactCondition) -> None:
    op, arg = cond.operator
    key = cond.fact

    if key in DERIVED_FACTS:
        expected = DERIVED_FACTS[key][0]
        args = arg if op == "in_" else [arg]
        if op in ("gt", "gte", "lt", "lte", "contains") or not all(isinstance(a, expected) for a in args):
            raise ValueError(f"{key}: operator {op} with {arg!r} does not fit a {expected.__name__} fact")
        return

    if key not in FactSheet.model_fields:
        raise ValueError(f"unknown fact {key!r}")

    if op in ("gt", "gte", "lt", "lte"):
        if FactSheet.model_fields[key].annotation is not Fact[int]:
            raise ValueError(f"{key}: {op} needs a number fact")
        samples = [arg]
    elif op == "in_":
        samples = list(arg)
    elif op == "contains":
        samples = [[arg]]
    else:
        samples = [arg]

    for sample in samples:
        try:
            FactSheet.model_validate({key: sample})
        except ValidationError as exc:
            raise ValueError(f"{key}: {sample!r} is not a possible value ({exc.errors()[0]['msg']})") from None
