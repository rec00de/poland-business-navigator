"""Tests for the FactSheet schema and the expected FactSheets in the eval cases."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from navigator.llm import strict_json_schema
from navigator.schemas import Fact, FactSheet, FactStatus

CASES = sorted((Path(__file__).parent.parent / "evals" / "cases").glob("IT-*.yaml"))


def test_all_eight_cases_present() -> None:
    assert [p.stem for p in CASES] == [f"IT-0{i}" for i in range(1, 9)]


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_case_factsheet_is_valid(path: Path) -> None:
    case = yaml.safe_load(path.read_text())
    assert case["id"] == path.stem
    assert {"profile", "description", "expected_factsheet", "must_cover", "must_not"} <= case.keys()
    sheet = FactSheet.model_validate(case["expected_factsheet"])
    assert sheet.applicant_type.known


def test_shorthand_and_defaults() -> None:
    sheet = FactSheet.model_validate({"employees_in_poland": 2, "expected_annual_revenue_pln": {"status": "declined"}})
    assert sheet.employees_in_poland == Fact(value=2, status=FactStatus.KNOWN)
    assert sheet.expected_annual_revenue_pln.status is FactStatus.DECLINED
    assert sheet.city.status is FactStatus.UNKNOWN
    assert "city" in sheet.unknown_keys() and "employees_in_poland" not in sheet.unknown_keys()


def test_get_by_key() -> None:
    sheet = FactSheet.model_validate({"polish_entity": "none"})
    assert sheet.get("polish_entity").value == "none"
    with pytest.raises(KeyError):
        sheet.get("full_name")


@pytest.mark.parametrize(
    "data",
    [
        {"full_name": "Jan Kowalski"},  # no fields for personal data
        {"polish_entity": "llc"},  # not in the option list
        {"citizenship_country": "Germany"},  # must be ISO alpha-2
        {"employees_in_poland": -1},
        {"city": {"status": "known"}},  # known needs a value
        {"city": {"status": "declined", "value": "Kraków"}},  # declined must not have one
    ],
)
def test_rejects_invalid(data: dict) -> None:
    with pytest.raises(ValidationError):
        FactSheet.model_validate(data)


def test_round_trip_and_strict_schema() -> None:
    sheet = FactSheet.model_validate(yaml.safe_load(CASES[0].read_text())["expected_factsheet"])
    assert FactSheet.model_validate_json(sheet.model_dump_json()) == sheet
    schema = strict_json_schema(FactSheet)  # intake will send this as response_format
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(FactSheet.model_fields)
