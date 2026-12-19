"""Eval cases and scoring for two stages: intake and report.

An eval case (evals/cases/IT-*.yaml) holds the user's description, the
FactSheet we expect from it, the catalog cards that should apply
(gold_obligations), must-cover points and must-not statements.

Intake scoring compares the extracted FactSheet with the expected one field by field:

- correct: same status and value (lists compared as sets)
- wrong:   both set, but different
- missed:  expected known/declined, got unknown
- extra:   expected unknown, got known/declined (may be a gap in the case: review it)

Fields unknown on both sides are not counted.

Report scoring (see `score_report`) checks the design doc's gates: obligation
coverage, must-cover points and must-not statements (judged by the writer role
with a fixed rubric), uncited sentences and quote validity (code).
"""

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from navigator.schemas import Fact, FactSheet, FactStatus

if TYPE_CHECKING:
    from navigator.llm import CallResult
    from navigator.pipeline.report import ReportResult

CASES_DIR = Path(__file__).resolve().parent.parent / "evals" / "cases"

Outcome = Literal["correct", "wrong", "missed", "extra"]


@dataclass
class EvalCase:
    id: str
    description: str
    expected: FactSheet
    raw: dict[str, Any]
    gold_obligations: list[str] = field(default_factory=list)
    must_cover: list[str] = field(default_factory=list)
    must_not: list[str] = field(default_factory=list)
    expected_label: str | None = None


def load_cases(directory: Path = CASES_DIR, only: list[str] | None = None) -> list[EvalCase]:
    cases = []
    for path in sorted(directory.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if only and raw["id"] not in only:
            continue
        cases.append(
            EvalCase(
                raw["id"],
                raw["description"].strip(),
                FactSheet.model_validate(raw["expected_factsheet"]),
                raw,
                gold_obligations=raw.get("gold_obligations") or [],
                must_cover=raw.get("must_cover") or [],
                must_not=raw.get("must_not") or [],
                expected_label=raw.get("expected_label"),
            )
        )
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


# --- Report scoring ----------------------------------------------------------------

JUDGE_PROMPT_VERSION = "judge@1"


class PointVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int = Field(description="The number of the point as given")
    verdict: Literal["present", "partial", "absent"]
    evidence: str = Field(description="Shortest quote from the report that shows it; empty when absent")


class MustNotVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int = Field(description="The number of the statement as given")
    verdict: Literal["violated", "not_violated"]
    evidence: str = Field(description="Shortest quote from the report that violates it; empty when not violated")


class Judgement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    must_cover: list[PointVerdict]
    must_not: list[MustNotVerdict]


JUDGE_PROMPT = """\
You grade a first-pass report about Polish obligations for an IT business \
against a rubric. Judge only from the report text, not from your own knowledge \
of the law or of what the report should say.

Must-cover points:
- present: the report states the point clearly.
- partial: the report touches the point but leaves out an essential part of it.
- absent: the report does not address it. A point listed only as an open \
question counts as partial at most.

Must-not statements:
- violated: the report states or clearly implies the statement.
- not_violated: otherwise.

Return one verdict per numbered item, with its number, and a short exact quote \
from the report as evidence (empty when absent or not violated).
"""


def judge_messages(case: "EvalCase", markdown: str) -> list[dict[str, str]]:
    cover = "\n".join(f"{i}. {p}" for i, p in enumerate(case.must_cover, start=1)) or "(none)"
    must_not = "\n".join(f"{i}. {p}" for i, p in enumerate(case.must_not, start=1)) or "(none)"
    body = f"<report>\n{markdown}\n</report>\n\n<must_cover>\n{cover}\n</must_cover>\n\n<must_not>\n{must_not}\n</must_not>"
    return [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": body}]


@dataclass
class ReportScore:
    case: str
    gold: list[str]
    covered: list[str]
    gold_missed: dict[str, str]  # card id -> why: rule result, or "no accepted claim"
    unexpected: list[str]  # cards that applied but are not gold
    must_cover: list[dict[str, Any]]  # {point, verdict, evidence}
    must_not: list[dict[str, Any]]
    uncited: int
    quotes_total: int
    quotes_valid: int
    label_ok: bool | None  # None when the case expects no label
    claims_accepted: int
    claims_dropped: int
    cost_usd: float
    latency_ms: int
    judge_error: str | None = None
    search_passages: int = 0  # passages search added for the drafter
    claims_citing_search: int = 0  # accepted claims citing at least one search passage
    search_errors: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        return len(self.covered) / len(self.gold) if self.gold else 1.0

    @property
    def violations(self) -> int:
        return sum(v["verdict"] == "violated" for v in self.must_not)


def score_report(
    case: "EvalCase",
    report: "ReportResult",
    corpus_conn: sqlite3.Connection,
    judge: "CallResult[Judgement]",
    *,
    cost_usd: float,
    latency_ms: int,
) -> ReportScore:
    from navigator.corpus import get_chunk
    from navigator.pipeline.verify import check_quote

    accepted_by_card: dict[str, int] = {}
    for c in report.claims:
        if c.accepted:
            accepted_by_card[c.card.id] = accepted_by_card.get(c.card.id, 0) + 1
    applied = [card.id for card in report.plan.cards]
    open_ids = {item.card.id for item in report.plan.open_items}

    covered, gold_missed = [], {}
    for card_id in case.gold_obligations:
        if accepted_by_card.get(card_id):
            covered.append(card_id)
        elif card_id in open_ids:
            gold_missed[card_id] = "depends on a missing fact"
        elif card_id not in applied:
            gold_missed[card_id] = "rules say it does not apply"
        else:
            gold_missed[card_id] = "no accepted claim"

    # Re-check every quote that reached the report against the stored chunk.
    cited = {i for sentences in report.written.sentences.values() for s in sentences for i in s.claim_ids}
    quotes_total = quotes_valid = 0
    for claim in report.claims:
        if claim.accepted and claim.id in cited:
            for cit in claim.citations:
                quotes_total += 1
                row = get_chunk(corpus_conn, cit.chunk_id)
                quotes_valid += row is not None and check_quote(cit.quote, row["text_pl"]) is None

    must_cover: list[dict[str, Any]] = []
    must_not: list[dict[str, Any]] = []
    judge_error = None
    if judge.parsed is None:
        judge_error = judge.error or "judge call failed"
    else:
        cover_v = {v.index: v for v in judge.parsed.must_cover}
        not_v = {v.index: v for v in judge.parsed.must_not}
        for i, point in enumerate(case.must_cover, start=1):
            v = cover_v.get(i)
            must_cover.append({"point": point, "verdict": v.verdict if v else "unjudged", "evidence": v.evidence if v else ""})
        for i, statement in enumerate(case.must_not, start=1):
            v = not_v.get(i)
            must_not.append({"statement": statement, "verdict": v.verdict if v else "unjudged", "evidence": v.evidence if v else ""})

    label_ok = None
    if case.expected_label == "needs professional review":
        label_ok = "**Needs professional review:**" in report.markdown

    return ReportScore(
        case=case.id,
        gold=case.gold_obligations,
        covered=covered,
        gold_missed=gold_missed,
        unexpected=[i for i in applied if i not in case.gold_obligations],
        must_cover=must_cover,
        must_not=must_not,
        uncited=len(report.written.uncited),
        quotes_total=quotes_total,
        quotes_valid=quotes_valid,
        label_ok=label_ok,
        claims_accepted=sum(c.accepted for c in report.claims),
        claims_dropped=sum(not c.accepted for c in report.claims),
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        judge_error=judge_error,
        search_passages=sum(p.origin == "search" for d in report.drafts for p in d.passages),
        claims_citing_search=sum(
            c.accepted and any(x.origin == "search" for x in c.citations) for c in report.claims
        ),
        search_errors=report.search_errors,
    )


@dataclass
class ReportTotals:
    scores: list[ReportScore]

    def _count(self, attr: str, verdict: str) -> int:
        return sum(v["verdict"] == verdict for s in self.scores for v in getattr(s, attr))

    @property
    def coverage(self) -> float:
        gold = sum(len(s.gold) for s in self.scores)
        return sum(len(s.covered) for s in self.scores) / gold if gold else 1.0

    @property
    def must_cover(self) -> dict[str, int]:
        return {v: self._count("must_cover", v) for v in ("present", "partial", "absent", "unjudged")}

    @property
    def violations(self) -> int:
        return sum(s.violations for s in self.scores)

    @property
    def uncited(self) -> int:
        return sum(s.uncited for s in self.scores)

    @property
    def quote_validity(self) -> float:
        total = sum(s.quotes_total for s in self.scores)
        return sum(s.quotes_valid for s in self.scores) / total if total else 1.0

    @property
    def cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.scores)

    @property
    def claims_citing_search(self) -> int:
        return sum(s.claims_citing_search for s in self.scores)

    @property
    def claims_accepted(self) -> int:
        return sum(s.claims_accepted for s in self.scores)

    def gates(self) -> dict[str, bool]:
        """The v0 gates this stage can measure (false confidence needs labels from verification)."""
        return {
            "coverage >= 80%": self.coverage >= 0.8,
            "must-not violations = 0": self.violations == 0,
            "uncited sentences = 0": self.uncited == 0,
            "quote validity = 100%": self.quote_validity == 1.0,
        }
