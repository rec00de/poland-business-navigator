"""Eval cases and scoring. Intake for now; later stages add their own scorers.

An eval case (evals/cases/IT-*.yaml) holds the user's description and the
FactSheet we expect from it. Intake scoring compares the two field by field:

- correct: same status and value (lists compared as sets)
- wrong:   both set, but different
- missed:  expected known/declined, got unknown
- extra:   expected unknown, got known/declined (may be a gap in the case: review it)

Fields unknown on both sides are not counted.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from navigator.schemas import Fact, FactSheet, FactStatus

CASES_DIR = Path(__file__).resolve().parent.parent / "evals" / "cases"

Outcome = Literal["correct", "wrong", "missed", "extra"]


@dataclass
class EvalCase:
    id: str
    description: str
    expected: FactSheet
    raw: dict[str, Any]


def load_cases(directory: Path = CASES_DIR, only: list[str] | None = None) -> list[EvalCase]:
    cases = []
    for path in sorted(directory.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if only and raw["id"] not in only:
            continue
        cases.append(EvalCase(raw["id"], raw["description"].strip(), FactSheet.model_validate(raw["expected_factsheet"]), raw))
    return cases


@dataclass
class FieldScore:
    fact: str
    outcome: Outcome
    expected: str
    got: str


def show(fact: Fact[Any]) -> str:
    if fact.status is FactStatus.KNOWN:
        return ", ".join(map(str, fact.value)) if isinstance(fact.value, list) else str(fact.value)
    return fact.status.value


def _same(a: Fact[Any], b: Fact[Any]) -> bool:
    if a.status is not b.status:
        return False
    if isinstance(a.value, list) and isinstance(b.value, list):
        return set(a.value) == set(b.value)
    return a.value == b.value


def score_intake(expected: FactSheet, got: FactSheet) -> list[FieldScore]:
    scores = []
    for name in FactSheet.model_fields:
        want, have = expected.get(name), got.get(name)
        want_set, have_set = want.status is not FactStatus.UNKNOWN, have.status is not FactStatus.UNKNOWN
        if not want_set and not have_set:
            continue
        if want_set and not have_set:
            outcome: Outcome = "missed"
        elif not want_set:
            outcome = "extra"
        else:
            outcome = "correct" if _same(want, have) else "wrong"
        scores.append(FieldScore(name, outcome, show(want), show(have)))
    return scores


@dataclass
class Totals:
    correct: int = 0
    wrong: int = 0
    missed: int = 0
    extra: int = 0

    def add(self, scores: list[FieldScore]) -> None:
        for s in scores:
            setattr(self, s.outcome, getattr(self, s.outcome) + 1)

    @property
    def recall(self) -> float:
        """Share of expected facts we got right."""
        expected = self.correct + self.wrong + self.missed
        return self.correct / expected if expected else 1.0

    @property
    def precision(self) -> float:
        """Share of extracted facts that match the case."""
        extracted = self.correct + self.wrong + self.extra
        return self.correct / extracted if extracted else 1.0
