"""Tests for the rules engine, the card loader, and which cards apply to each eval case."""

from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter

from navigator.catalog import Condition, load_catalog
from navigator.rules import Applicability, evaluate, evaluate_catalog
from navigator.schemas import FactSheet

A, N, M = Applicability.APPLIES, Applicability.DOES_NOT_APPLY, Applicability.DEPENDS_ON_MISSING_FACT
CASES_DIR = Path(__file__).parent.parent / "evals" / "cases"


def cond(data: object) -> Condition:
    return TypeAdapter(Condition).validate_python(data)


def sheet(**facts: object) -> FactSheet:
    return FactSheet.model_validate(facts)


# --- Operators ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ({"fact": "employees_in_poland", "eq": 2}, A),
        ({"fact": "employees_in_poland", "ne": 2}, N),
        ({"fact": "employees_in_poland", "gt": 0}, A),
        ({"fact": "employees_in_poland", "gte": 3}, N),
        ({"fact": "employees_in_poland", "lt": 3}, A),
        ({"fact": "employees_in_poland", "lte": 1}, N),
        ({"fact": "polish_entity", "in": ["none", "branch"]}, A),
        ({"fact": "forms_considered", "contains": "psa"}, A),
        ({"fact": "forms_considered", "contains": "branch"}, N),
        ({"not": {"fact": "polish_entity", "eq": "none"}}, N),
    ],
)
def test_operators(condition: dict, expected: Applicability) -> None:
    facts = sheet(employees_in_poland=2, polish_entity="none", forms_considered=["sp_zoo", "psa"])
    assert evaluate(cond(condition), facts).status is expected


# --- Three-valued logic --------------------------------------------------------


def test_unknown_fact_is_missing() -> None:
    result = evaluate(cond({"fact": "employees_in_poland", "gt": 0}), sheet())
    assert result.status is M and result.missing_facts == ("employees_in_poland",)


def test_declined_fact_is_missing() -> None:
    facts = sheet(expected_annual_revenue_pln={"status": "declined"})
    result = evaluate(cond({"fact": "expected_annual_revenue_pln", "lte": 200000}), facts)
    assert result.status is M


def test_all_false_wins_over_missing() -> None:
    c = cond({"all": [{"fact": "applicant_type", "eq": "company"}, {"fact": "employees_in_poland", "gt": 0}]})
    assert evaluate(c, sheet(applicant_type="person")).status is N  # no question about employees


def test_any_true_wins_over_missing() -> None:
    c = cond({"any": [{"fact": "office_in_poland", "eq": True}, {"fact": "employees_in_poland", "gt": 0}]})
    assert evaluate(c, sheet(employees_in_poland=1)).status is A


def test_missing_lists_only_facts_that_matter() -> None:
    c = cond(
        {
            "all": [
                {"fact": "applicant_type", "eq": "company"},
                {"any": [{"fact": "office_in_poland", "eq": True}, {"fact": "employees_in_poland", "gt": 0}]},
            ]
        }
    )
    result = evaluate(c, sheet(applicant_type="company"))
    assert result.status is M
    assert result.missing_facts == ("employees_in_poland", "office_in_poland")


def test_not_keeps_missing() -> None:
    assert evaluate(cond({"not": {"fact": "office_in_poland", "eq": True}}), sheet()).status is M


# --- Derived facts -----------------------------------------------------------


@pytest.mark.parametrize(("country", "expected"), [("DE", True), ("NO", True), ("CH", True), ("UA", False), ("IN", False)])
def test_citizenship_eu_eea(country: str, expected: bool) -> None:
    c = cond({"fact": "citizenship_eu_eea", "eq": True})
    assert evaluate(c, sheet(citizenship_country=country)).status is (A if expected else N)


def test_derived_fact_unknown_when_source_unknown() -> None:
    result = evaluate(cond({"fact": "citizenship_eu_eea", "eq": False}), sheet())
    assert result.status is M and result.missing_facts == ("citizenship_eu_eea",)


# --- Loader validation -------------------------------------------------------

CARD = {
    "id": "pl.test.card",
    "title": "Test",
    "section": "test",
    "scenarios": ["it_services"],
    "status": "draft",
    "legal_basis": [{"act": "vat", "unit": "art. 1"}],
    "authority": "Test",
}


def write_card(tmp_path: Path, name: str, **overrides: object) -> None:
    (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump({**CARD, **overrides}), encoding="utf-8")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"applies_when": {"fact": "full_name", "eq": "x"}}, "unknown fact"),
        ({"applies_when": {"fact": "polish_entity", "eq": "llc"}}, "not a possible value"),
        ({"applies_when": {"fact": "city", "gt": 3}}, "needs a number fact"),
        ({"applies_when": {"fact": "forms_considered", "contains": "gmbh"}}, "not a possible value"),
        ({"applies_when": {"fact": "citizenship_eu_eea", "eq": "yes"}}, "does not fit"),
        ({"applies_when": {"fact": "city", "eq": "Kraków", "ne": "Łódź"}}, "exactly one operator"),
        ({"applies_when": {"fact": "city", "eq": "Kraków"}, "legal_basis": [{"act": "nope", "unit": "art. 1"}]}, "unknown act"),
        ({"applies_when": {"fact": "city", "eq": "Kraków"}, "status": "reviewed"}, "needs reviewed_on"),
    ],
)
def test_loader_rejects_bad_cards(tmp_path: Path, overrides: dict, message: str) -> None:
    write_card(tmp_path, "bad", **overrides)
    with pytest.raises(ValueError, match=message):
        load_catalog(tmp_path, acts={"vat"})


def test_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    for name in ("a", "b"):
        write_card(tmp_path, name, applies_when={"fact": "city", "eq": "Kraków"})
    with pytest.raises(ValueError, match="duplicate card id"):
        load_catalog(tmp_path, acts={"vat"})


# --- The real catalog against the eval cases ----------------------------------

# Rows: card ids. Columns: IT-01 … IT-08.
EXPECTED = {
    "pl.branch.registration":                      [M, N, M, A, N, M, M, N],
    "pl.ceidg.foreigner_eligibility":              [N, N, M, N, A, N, N, N],
    "pl.ceidg.registration":                       [N, A, M, N, A, N, N, N],
    "pl.cit.permanent_establishment_risk":         [A, N, N, A, N, A, A, N],
    "pl.cit.polish_company":                       [M, N, A, A, N, M, M, A],
    "pl.cross_border.eu_temporary_services":       [N, N, N, N, N, A, N, N],
    "pl.krs.sp_zoo_registration":                  [M, N, M, A, N, M, M, A],
    "pl.ksh.psa_formation":                        [M, N, M, N, N, M, M, A],
    "pl.ksh.sp_zoo_capital":                       [M, N, M, A, N, M, M, A],
    "pl.legal_form.non_eu_company_forms_only":     [N, N, A, N, N, N, N, N],
    "pl.pit.employer_withholding":                 [M, N, M, A, N, N, M, M],
    "pl.pit.foreign_employer_employees":           [A, N, N, A, N, N, A, N],
    "pl.pit.sole_trader_tax_form":                 [N, A, M, N, A, N, N, N],
    "pl.residence.managing_director":              [N, N, A, N, M, N, N, N],
    "pl.vat.registration_or_exemption":            [M, A, M, A, A, M, M, A],
    "pl.vat.reverse_charge_foreign_supplier":      [N, N, N, N, N, A, M, N],
    "pl.work.permit_non_eu_employees":             [N, N, M, M, N, N, A, M],
    "pl.zus.foreign_employer_registration":        [A, N, N, A, N, N, A, N],
    "pl.zus.sole_trader_contributions":            [N, A, M, N, A, N, N, N],
}  # fmt: skip


def test_real_catalog_loads() -> None:
    assert {card.id for card in load_catalog()} == set(EXPECTED)


@pytest.mark.parametrize("case_no", range(1, 9), ids=lambda n: f"IT-0{n}")
def test_catalog_on_eval_case(case_no: int) -> None:
    case = yaml.safe_load((CASES_DIR / f"IT-0{case_no}.yaml").read_text(encoding="utf-8"))
    results = evaluate_catalog(load_catalog(), FactSheet.model_validate(case["expected_factsheet"]))
    got = {card_id: r.status for card_id, r in results.items()}
    want = {card_id: row[case_no - 1] for card_id, row in EXPECTED.items()}
    assert got == want
