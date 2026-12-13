"""Tests for intake (fake model replies), follow-up questions, eval scoring and `navigator run --no-input`."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from navigator import cli
from navigator.catalog import load_catalog
from navigator.config import ROLES, Role
from navigator.evaluation import Totals, load_cases, score_intake
from navigator.pipeline.intake import (
    PROMPT_VERSION,
    QUESTIONS,
    SYSTEM_PROMPT,
    IntakeExtraction,
    confirm_all,
    extract,
    follow_up_questions,
    is_grounded,
    merge,
    parse_value,
    to_factsheet,
)
from navigator.llm import LLMClient, strict_json_schema
from navigator.schemas import FactSheet, FactStatus
from navigator.store import open_runs_db
from tests.test_llm import FakeCompletions, completion

TEXT = (
    "I'm an Indian citizen living in India. I want to start a software house in "
    "Warsaw. I’d rather not say how much I expect to earn."
)


def reply(*facts: dict[str, Any]) -> str:
    """A model reply listing the given facts."""
    return json.dumps({"facts": list(facts)})


def known(fact: str, value: str, evidence: str) -> dict[str, Any]:
    return {"fact": fact, "status": "known", "value": value, "evidence": evidence}


GOOD_REPLY = reply(
    known("applicant_type", "person", "I want to start"),
    known("citizenship_country", "in", "Indian citizen"),  # lowercase: code uppercases it
    known("residence_basis", "not_resident", "living in India"),
    known("city", "Warsaw", "in Warsaw"),
    {"fact": "expected_annual_revenue_pln", "status": "declined", "value": "", "evidence": "I'd rather not say how much"},
)


def fake_client(*contents: str) -> tuple[LLMClient, FakeCompletions]:
    fake = FakeCompletions([completion(c) for c in contents])
    client = LLMClient(open_runs_db(":memory:"), openai_client=SimpleNamespace(chat=SimpleNamespace(completions=fake)))  # type: ignore[arg-type]
    return client, fake


def test_extraction_schema_has_every_fact_and_no_unions() -> None:
    schema = strict_json_schema(IntakeExtraction)
    item = schema["properties"]["facts"]["items"]
    assert item["properties"]["fact"]["enum"] == list(FactSheet.model_fields)
    assert item["required"] == ["fact", "status", "value", "evidence"]
    # Providers cap nullable/union fields in strict schemas (Anthropic: 16).
    assert "anyOf" not in json.dumps(schema) and "null" not in json.dumps(schema)
    for name in FactSheet.model_fields:
        assert f"- {name} (" in SYSTEM_PROMPT


@pytest.mark.parametrize(
    ("fact", "raw", "value"),
    [
        ("employees_in_poland", " 1 200 ", 1200),
        ("office_in_poland", "No", False),
        ("manages_polish_company", "true", True),
        ("clients_in", "eu, non_eu, eu", ["eu", "non_eu"]),
        ("company_country", "nl", "NL"),
        ("city", " Gdańsk ", "Gdańsk"),
    ],
)
def test_parse_value(fact: str, raw: str, value: Any) -> None:
    assert parse_value(fact, raw) == value


@pytest.mark.parametrize(("fact", "raw"), [("founders", "two"), ("office_in_poland", "maybe"), ("city", "  ")])
def test_parse_value_rejects(fact: str, raw: str) -> None:
    with pytest.raises(ValueError):
        parse_value(fact, raw)


def test_extract_builds_factsheet_and_logs_call() -> None:
    client, fake = fake_client(GOOD_REPLY)
    result = extract(client, TEXT, run_id="r1")

    sheet = result.sheet
    assert result.issues == []
    assert sheet.citizenship_country.value == "IN"
    assert sheet.city.value == "Warsaw"
    assert sheet.expected_annual_revenue_pln.status is FactStatus.DECLINED  # curly apostrophe in text still matches
    assert sheet.activity.status is FactStatus.UNKNOWN
    [request] = fake.calls
    assert request["model"] == ROLES[Role.WRITER].model
    assert request["response_format"]["json_schema"]["name"] == "IntakeExtraction"
    assert TEXT in request["messages"][1]["content"]
    assert result.call.ok


def test_ungrounded_and_invalid_facts_are_dropped() -> None:
    extraction = IntakeExtraction.model_validate_json(
        reply(
            known("activity", "software_development", "builds mobile apps"),  # not in the text: a guess
            known("company_country", "India", "Indian citizen"),  # not an ISO code
            known("founders", "", "I want to start"),  # known without a value
            known("client_type", "b2g", "software house"),  # not one of the options
            known("city", "Warsaw", "in Warsaw"),
            known("city", "Kraków", "in Warsaw"),  # listed twice
        )
    )
    sheet, issues = to_factsheet(extraction, TEXT)
    assert sheet.city.value == "Warsaw"
    assert sheet.unknown_keys() == [k for k in FactSheet.model_fields if k != "city"]
    assert [i.fact for i in issues] == ["activity", "company_country", "founders", "client_type", "city"]
    assert "evidence not found" in issues[0].reason


def test_failed_call_gives_empty_sheet() -> None:
    client, _ = fake_client("not json", "still not json")
    result = extract(client, TEXT)
    assert not result.call.ok
    assert result.sheet == FactSheet()
    assert result.issues[0].fact == "*"


def test_is_grounded() -> None:
    assert is_grounded("  INDIAN   citizen. ", TEXT)
    assert not is_grounded("", TEXT)
    assert not is_grounded(None, TEXT)
    assert not is_grounded("German citizen", TEXT)


def test_merge_and_confirm() -> None:
    before = FactSheet.model_validate({"city": "Warsaw", "founders": 1})
    after = FactSheet.model_validate({"founders": 2, "activity": "saas"})
    merged = merge(before, after)
    assert (merged.city.value, merged.founders.value, merged.activity.value) == ("Warsaw", 2, "saas")

    confirmed = confirm_all(merged)
    assert confirmed.city.confirmed_by_user and confirmed.founders.confirmed_by_user
    assert not confirmed.office_in_poland.confirmed_by_user  # unknown facts stay unconfirmed


def test_every_fact_has_a_question() -> None:
    assert set(QUESTIONS) == set(FactSheet.model_fields)


def test_follow_up_questions_ask_blocking_facts_first() -> None:
    cards = load_catalog()
    # Non-EU person, nothing about the form: forms_considered blocks the most cards.
    sheet = FactSheet.model_validate({"applicant_type": "person", "citizenship_country": "IN"})
    questions = follow_up_questions(cards, sheet)
    assert questions[0].fact == "forms_considered"
    assert len(questions[0].cards) >= 3
    assert all(q.text == QUESTIONS[q.fact] for q in questions)

    # Citizenship unknown: the derived fact citizenship_eu_eea is asked as citizenship_country.
    sheet = FactSheet.model_validate({"applicant_type": "person", "forms_considered": ["sole_proprietorship"]})
    assert "citizenship_country" in {q.fact for q in follow_up_questions(cards, sheet)}

    # Declined facts are not asked again.
    sheet = FactSheet.model_validate(
        {"applicant_type": "person", "forms_considered": ["sole_proprietorship"], "citizenship_country": {"status": "declined"}}
    )
    assert "citizenship_country" not in {q.fact for q in follow_up_questions(cards, sheet)}


def test_score_intake() -> None:
    expected = FactSheet.model_validate(
        {"city": "Warsaw", "clients_in": ["eu", "non_eu"], "founders": 1, "expected_annual_revenue_pln": {"status": "declined"}}
    )
    got = FactSheet.model_validate({"city": "Kraków", "clients_in": ["non_eu", "eu"], "activity": "saas", "expected_annual_revenue_pln": {"status": "declined"}})
    outcomes = {s.fact: s.outcome for s in score_intake(expected, got)}
    assert outcomes == {
        "city": "wrong",
        "clients_in": "correct",  # order does not matter
        "founders": "missed",
        "activity": "extra",
        "expected_annual_revenue_pln": "correct",
    }
    totals = Totals()
    totals.add(score_intake(expected, got))
    assert totals.recall == pytest.approx(2 / 4) and totals.precision == pytest.approx(2 / 4)


def test_eval_cases_load_and_score_perfectly_against_themselves() -> None:
    cases = load_cases()
    assert [c.id for c in cases] == [f"IT-0{n}" for n in range(1, 9)]
    for c in cases:
        assert all(s.outcome == "correct" for s in score_intake(c.expected, c.expected))
    assert [c.id for c in load_cases(only=["IT-03"])] == ["IT-03"]


def test_run_facts_only_writes_trace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    client, _ = fake_client(GOOD_REPLY)
    monkeypatch.setattr(cli, "make_llm_client", lambda db: client)
    monkeypatch.setenv("NAVIGATOR_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("NAVIGATOR_RUNS_DB", str(tmp_path / "runs.sqlite"))
    monkeypatch.setenv("NAVIGATOR_CORPUS_DB", str(tmp_path / "corpus.sqlite"))  # empty: fine with --facts-only
    cli.get_settings.cache_clear()
    try:
        result = CliRunner().invoke(cli.app, ["run", "--no-input", "--facts-only", TEXT])
    finally:
        cli.get_settings.cache_clear()

    assert result.exit_code == 0, result.output
    assert "Warsaw" in result.output
    [trace_file] = (tmp_path / "runs").glob("*.json")
    trace = json.loads(trace_file.read_text())
    assert trace["prompt_versions"]["intake"] == PROMPT_VERSION
    assert trace["confirmed_by_user"] is False
    assert trace["factsheet"]["citizenship_country"]["value"] == "IN"
    assert trace["cards"]["pl.ceidg.foreigner_eligibility"]["status"] == "depends_on_missing_fact"
