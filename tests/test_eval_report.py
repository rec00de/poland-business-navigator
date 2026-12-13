"""Tests for report scoring: coverage, judge verdicts, quote re-check, gates; plus gold ids in the eval cases."""

import json

from navigator.catalog import load_catalog
from navigator.corpus import snapshot
from navigator.evaluation import EvalCase, Judgement, ReportTotals, judge_messages, load_cases, score_report
from navigator.llm import CallResult, CallStatus
from navigator.pipeline.report import build_report
from navigator.schemas import FactSheet
from navigator.store import open_runs_db
from tests.test_pipeline import CARD, SHEET, claim, client_with, draft_reply, make_corpus


def test_gold_obligations_exist_in_catalog() -> None:
    ids = {card.id for card in load_catalog()}
    for case in load_cases():
        assert case.gold_obligations, f"{case.id} has no gold obligations"
        assert set(case.gold_obligations) <= ids, case.id


def make_case(**kw: object) -> EvalCase:
    base: dict[str, object] = {
        "id": "T-1",
        "description": "x",
        "expected": FactSheet(),
        "raw": {},
        "gold_obligations": [CARD.id, "pl.other.card"],
        "must_cover": ["Payer registration with ZUS", "PIT withholding"],
        "must_not": ["Says no registration is needed"],
        "expected_label": "needs professional review",
    }
    base.update(kw)
    return EvalCase(**base)  # type: ignore[arg-type]


def judge_result(parsed: Judgement | None) -> CallResult[Judgement]:
    return CallResult(1, CallStatus.OK if parsed else CallStatus.ERROR, parsed, None, "m", 1, 0, 0, None, 0)


def build() -> tuple[object, object]:
    runs = open_runs_db(":memory:")
    corpus_conn = make_corpus()
    write_reply = json.dumps(
        {"sections": [{"key": "zus_employment", "sentences": [{"text": "You file within 7 days.", "claim_ids": ["C1"]}]}]}
    )
    client, _ = client_with(draft_reply(claim("Register within 7 days.")), write_reply, db=runs)
    report = build_report(
        client, corpus_conn, runs, [CARD], SHEET,
        run_id="r1", as_of="2026-12-13", corpus=snapshot(corpus_conn), confirmed=False,
    )  # fmt: skip
    return report, corpus_conn


def test_score_report() -> None:
    report, corpus_conn = build()
    judgement = Judgement.model_validate(
        {
            "must_cover": [{"index": 1, "verdict": "present", "evidence": "You file within 7 days."}],  # 2 unjudged
            "must_not": [{"index": 1, "verdict": "not_violated", "evidence": ""}],
        }
    )
    score = score_report(make_case(), report, corpus_conn, judge_result(judgement), cost_usd=0.1, latency_ms=5)  # type: ignore[arg-type]

    assert score.covered == [CARD.id]
    assert score.gold_missed == {"pl.other.card": "rules say it does not apply"}
    assert score.coverage == 0.5
    assert [p["verdict"] for p in score.must_cover] == ["present", "unjudged"]
    assert score.violations == 0
    assert (score.quotes_valid, score.quotes_total) == (1, 1)
    assert score.label_ok is True  # the card is always_review
    assert score.claims_accepted == 1 and score.uncited == 0


def test_score_report_when_judge_fails_and_gates() -> None:
    report, corpus_conn = build()
    score = score_report(make_case(expected_label=None), report, corpus_conn, judge_result(None), cost_usd=0, latency_ms=0)  # type: ignore[arg-type]
    assert score.judge_error and score.must_cover == [] and score.label_ok is None

    totals = ReportTotals([score])
    gates = totals.gates()
    assert gates["coverage >= 80%"] is False
    assert gates["uncited sentences = 0"] and gates["quote validity = 100%"] and gates["must-not violations = 0"]


def test_judge_messages_number_the_points() -> None:
    content = judge_messages(make_case(), "# Report")[1]["content"]
    assert "1. Payer registration with ZUS\n2. PIT withholding" in content
    assert "<must_not>\n1. Says no registration is needed" in content
    assert "(none)" in judge_messages(make_case(must_not=[]), "x")[1]["content"]
