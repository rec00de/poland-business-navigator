"""Intake: turns the user's free-text description into a FactSheet.

One structured call (writer role). The model lists only the facts it found:
fact name, status (known or declined), the value as text, and `evidence`, the
exact words from the user's text that state the fact. Anything not listed
stays `unknown`. Code then checks each fact before it enters the FactSheet:

- the evidence must appear in the text, otherwise the fact was guessed and
  stays `unknown`;
- the value must parse into the field's type and pass FactSheet validation
  (e.g. ISO country codes).

Values travel as text because providers limit how many nullable or union
fields a strict schema may have; a flat list with plain strings has none.

Rejected facts are reported as issues, never silently kept. After extraction,
the rules engine says which unknown facts block a card; those become
follow-up questions (see `follow_up_questions`).
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from navigator.catalog import ObligationCard
from navigator.config import Role
from navigator.llm import CallResult, LLMClient
from navigator.rules import Applicability, evaluate_catalog
from navigator.schemas import Fact, FactSheet, FactStatus

PROMPT_VERSION = "intake@1"

FactName = Literal[tuple(FactSheet.model_fields)]  # type: ignore[valid-type]


class ExtractedFact(BaseModel):
    """One fact the model found in the text."""

    model_config = ConfigDict(extra="forbid")

    fact: FactName  # type: ignore[valid-type]
    status: Literal["known", "declined"]
    value: str = Field(description="The value in the format given for this fact; empty when declined")
    evidence: str = Field(description="Exact words copied from the user's text that state this fact")


class IntakeExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    facts: list[ExtractedFact] = Field(description="Only facts found in the text; leave out everything else")


def _fact_type(name: str) -> Any:
    """The value type inside a FactSheet field, e.g. int for Fact[int]."""
    return FactSheet.model_fields[name].annotation.__pydantic_generic_metadata__["args"][0]  # type: ignore[union-attr]


def _format_hint(tp: Any) -> str:
    if tp is int:
        return "whole number"
    if tp is bool:
        return "true or false"
    if get_origin(tp) is list:
        return "comma-separated list of: " + _format_hint(get_args(tp)[0])
    if get_origin(tp) is Literal:
        return " | ".join(get_args(tp))
    return "text"


def _fact_catalog() -> str:
    """One line per fact: name, value format, description. Built from FactSheet so it never drifts."""
    lines = []
    for name, info in FactSheet.model_fields.items():
        line = f"- {name} ({_format_hint(_fact_type(name))})"
        if info.description:
            line += f": {info.description}"
        lines.append(line)
    return "\n".join(lines)


SYSTEM_PROMPT = f"""\
You fill in a fact sheet for a tool that lists Polish legal and tax obligations \
for people and companies starting IT services in Poland. Read the user's \
description and extract facts. Do not answer legal questions and do not give advice.

Facts and value formats:
{_fact_catalog()}

Rules:
- List only facts you find; leave everything else out. Each fact at most once.
- known: the user states the fact or it follows directly from their words. \
Give the value in the format above and copy the shortest exact words from the \
user's text that show it as evidence.
- declined: the user explicitly refuses to give this information. Value is empty; \
evidence is the refusal.
- Never guess and never fill in typical values.
- Evidence must be copied character for character from the user's text, not paraphrased.

Field guidance:
- applicant_type: person if an individual starts the business; company if an \
existing company (usually foreign) acts in Poland.
- citizenship_country, company_country: ISO 3166 alpha-2, uppercase ("Dutch" -> NL, \
"Indian citizen" -> IN).
- residence_basis: not_resident if the person lives outside Poland; otherwise the \
permit they name. EU/EEA/Swiss citizens living in Poland: eu_registered_residence.
- activity: software_development (building software, developer work), it_consulting \
(advice, consulting), saas (selling a hosted product), other_it.
- client_type: b2b if the clients are businesses, b2c if consumers.
- clients_in: poland, eu (other EU/EEA countries), non_eu (e.g. UK, US, Switzerland).
- city: the Polish city only, never a street address. Use Warsaw for Warszawa; \
otherwise the Polish name with diacritics (Kraków, Gdańsk, Wrocław).
- polish_entity: the Polish entity that exists today; none if the user is only \
planning one or says they have none.
- forms_considered: Polish forms the user names or clearly means: sole trader, \
freelancing as a sole trader, JDG, CEIDG -> sole_proprietorship; Polish limited \
company -> sp_zoo; simple joint-stock company -> psa; branch -> branch; none if \
they want to work without a Polish entity.
- employees_in_poland: people who will work for the business in Poland; 0 if they \
say no staff or that they work alone.
- founders: number of people founding a new Polish business.
- manages_polish_company: true if the person will be managing director or board member.
- expected_annual_revenue_pln: only an amount given in PLN; for other currencies \
leave unknown.
"""


@dataclass
class Issue:
    """A fact the model returned that did not enter the FactSheet, and why."""

    fact: str
    reason: str
    value: Any = None


@dataclass
class IntakeResult:
    sheet: FactSheet
    issues: list[Issue]
    call: CallResult[Any]


def _norm(text: str) -> str:
    text = text.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip(" .,;:!?\"'")


def is_grounded(evidence: str | None, text: str) -> bool:
    """True if the evidence occurs in the text (case, quotes and spacing ignored)."""
    return bool(evidence) and _norm(evidence) in _norm(text)  # type: ignore[arg-type]


def parse_value(name: str, raw: str) -> Any:
    """Turn the model's text value into the field's type. Raises ValueError if it does not fit."""
    tp, raw = _fact_type(name), raw.strip()
    if not raw:
        raise ValueError("empty value")
    if tp is int:
        return int(re.sub(r"[\s_,']", "", raw))
    if tp is bool:
        if raw.lower() in ("true", "yes"):
            return True
        if raw.lower() in ("false", "no"):
            return False
        raise ValueError(f"not true or false: {raw!r}")
    if get_origin(tp) is list:
        return list(dict.fromkeys(part.strip() for part in raw.split(",") if part.strip()))
    if name in ("citizenship_country", "company_country"):
        return raw.upper()
    return raw


def to_factsheet(extraction: IntakeExtraction, text: str) -> tuple[FactSheet, list[Issue]]:
    """Turn the model's extraction into a FactSheet, keeping only grounded, valid facts."""
    data: dict[str, dict[str, Any]] = {}
    issues: list[Issue] = []
    for item in extraction.facts:
        name = item.fact
        if name in data:
            issues.append(Issue(name, "listed twice; kept the first", item.value))
            continue
        if not is_grounded(item.evidence, text):
            issues.append(Issue(name, f"evidence not found in the text: {item.evidence!r}", item.value))
            continue
        if item.status == "declined":
            candidate: dict[str, Any] = {"status": FactStatus.DECLINED}
        else:
            try:
                candidate = {"value": parse_value(name, item.value), "status": FactStatus.KNOWN}
                FactSheet.model_validate({name: candidate})
            except (ValueError, ValidationError) as exc:
                msg = exc.errors()[0]["msg"] if isinstance(exc, ValidationError) else str(exc)
                issues.append(Issue(name, msg, item.value))
                continue
        data[name] = candidate
    return FactSheet.model_validate(data), issues


def build_messages(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"<description>\n{text}\n</description>"},
    ]


def extract(client: LLMClient, text: str, *, run_id: str | None = None) -> IntakeResult:
    """Extract a FactSheet from free text. On a failed call the sheet is empty (all unknown)."""
    call = client.structured(
        Role.WRITER, build_messages(text), IntakeExtraction, prompt_version=PROMPT_VERSION, run_id=run_id
    )
    if call.parsed is None:
        return IntakeResult(FactSheet(), [Issue("*", f"extraction failed: {call.error}")], call)
    sheet, issues = to_factsheet(call.parsed, text)
    return IntakeResult(sheet, issues, call)


def merge(previous: FactSheet, new: FactSheet) -> FactSheet:
    """Facts from `new` win unless they are unknown; used after follow-up answers and corrections."""
    data = {}
    for name in FactSheet.model_fields:
        fact: Fact[Any] = getattr(new, name)
        data[name] = fact if fact.status is not FactStatus.UNKNOWN else getattr(previous, name)
    return FactSheet.model_validate({k: v.model_dump() for k, v in data.items()})


def confirm_all(sheet: FactSheet) -> FactSheet:
    """Mark every known or declined fact as confirmed by the user."""
    data = {}
    for name in FactSheet.model_fields:
        fact: Fact[Any] = getattr(sheet, name)
        dumped = fact.model_dump()
        if fact.status is not FactStatus.UNKNOWN:
            dumped["confirmed_by_user"] = True
        data[name] = dumped
    return FactSheet.model_validate(data)


# --- Follow-up questions ------------------------------------------------------

# One plain question per FactSheet field. Categories only: never ask for names,
# ID numbers or addresses.
QUESTIONS: dict[str, str] = {
    "applicant_type": "Are you starting this as an individual, or is an existing company acting in Poland?",
    "citizenship_country": "What is your citizenship?",
    "residence_basis": "Do you live in Poland, and if so, on what basis (e.g. EU citizen, temporary or permanent residence permit, visa)?",
    "company_country": "In which country is your company registered?",
    "home_entity_form": "What is your company's legal form at home (e.g. GmbH, LLC, BV)?",
    "activity": "What kind of IT work will you do: software development, IT consulting, SaaS, or something else?",
    "client_type": "Will your clients be businesses, consumers, or both?",
    "clients_in": "Where are your clients: Poland, other EU countries, outside the EU?",
    "city": "In which Polish city will you work?",
    "polish_entity": "Do you already have a business or company in Poland? If yes, what kind?",
    "forms_considered": "Which form are you considering in Poland: sole proprietorship, sp. z o.o., PSA, a branch, or no Polish entity?",
    "office_in_poland": "Will you have an office or other fixed place of work in Poland?",
    "employees_in_poland": "How many people will work for you in Poland?",
    "employees_non_eu": "How many of them are citizens of countries outside the EU/EEA?",
    "founders": "How many people are founding the business?",
    "manages_polish_company": "Will you be a managing director or board member of a Polish company?",
    "plans_equity_incentives": "Do you plan to give employees shares or options?",
    "expected_annual_revenue_pln": "Roughly what annual revenue do you expect, in PLN?",
}

# Derived facts are asked through the fact they come from.
_ASK_INSTEAD = {"citizenship_eu_eea": "citizenship_country"}


@dataclass
class Question:
    fact: str
    text: str
    cards: list[str] = field(default_factory=list)  # card ids this answer would decide


def follow_up_questions(cards: list[ObligationCard], sheet: FactSheet, limit: int = 3) -> list[Question]:
    """Questions for unknown facts that block a card, most cards first.

    Declined facts are never asked again: they go to the open questions instead.
    """
    blocked: dict[str, list[str]] = {}
    for card_id, result in evaluate_catalog(cards, sheet).items():
        if result.status is not Applicability.DEPENDS_ON_MISSING_FACT:
            continue
        for fact in result.missing_facts:
            fact = _ASK_INSTEAD.get(fact, fact)
            if sheet.get(fact).status is FactStatus.UNKNOWN:
                blocked.setdefault(fact, []).append(card_id)
    order = list(FactSheet.model_fields)
    counts = Counter({fact: len(ids) for fact, ids in blocked.items()})
    ranked = sorted(blocked, key=lambda f: (-counts[f], order.index(f)))
    return [Question(fact, QUESTIONS[fact], blocked[fact]) for fact in ranked[:limit]]
