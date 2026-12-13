"""Tests for plan, pinned retrieval, draft with the quote check, write and the assembled report (fake model replies)."""

import json
import sqlite3
from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest

from navigator import corpus
from navigator.catalog import ObligationCard, load_catalog
from navigator.ingest.chunker import Chunk
from navigator.ingest.eli import Amendment, ResolvedText
from navigator.ingest.sources import SourceManifest
from navigator.llm import LLMClient
from navigator.pipeline.draft import Claim, draft_card
from navigator.pipeline.plan import make_plan
from navigator.pipeline.report import build_report
from navigator.pipeline.verify import check_quote
from navigator.pipeline.write import write_sections
from navigator.retrieval import pinned_passages
from navigator.schemas import FactSheet
from navigator.store import open_runs_db
from tests.test_llm import FakeCompletions, completion

ART_43 = (
    "Art. 43.\n1. Płatnicy składek, z zastrzeżeniem ust. 5a–5d, są zobowiązani do złożenia \n"
    "druku – zgłoszenie płatnika składek w Zakładzie w terminie 7 dni od:\n"
    "1) daty zatrudnienia pierwszego pracownika;"
)
ART_36 = (
    "Art. 36.\n1. Każda osoba objęta obowiązkowo ubezpieczeniami podlega zgłoszeniu.\n"
    "2. Obowiązek zgłoszenia do ubezpieczeń społecznych osób należy do płatnika składek."
)
SUS_ID_43 = "sus:DU-2026-1474:art-43-ust-1"
SUS_ID_36 = "sus:DU-2026-1474:art-36-ust-1–2"
GOOD_QUOTE = "zgłoszenie płatnika składek w Zakładzie w terminie 7 dni"


def make_corpus() -> sqlite3.Connection:
    conn = corpus.open_corpus_db(":memory:")
    manifest = SourceManifest(id="sus", kind="statute", authority_rank=1, title="Social insurance act", eli="DU/1998/887")
    resolved = ResolvedText("DU/1998/887", "DU/2026/1474", True, date(2026, 10, 4), [Amendment("DU/2026/1600", "x")])
    chunks = [
        Chunk("art. 43 ust. 1", ("Rozdział 4",), 49, ART_43, ["art. 43", "art. 43 ust. 1"]),
        Chunk("art. 36 ust. 1–2", ("Rozdział 4",), 34, ART_36, ["art. 36", "art. 36 ust. 1", "art. 36 ust. 2"]),
    ]
    corpus.store_version(
        conn, manifest, resolved, legal_state_date="2026-10-04", content_hash="h", parser_version="2", chunks=chunks
    )
    return conn


CARD = ObligationCard.model_validate(
    {
        "id": "pl.zus.test",
        "title": "Register as a contribution payer with ZUS",
        "section": "zus_employment",
        "scenarios": ["it_services"],
        "status": "draft",
        "applies_when": {"fact": "employees_in_poland", "gt": 0},
        "legal_basis": [
            {"act": "sus", "unit": "art. 43 ust. 1"},
            {"act": "sus", "unit": "art. 36 ust. 2"},
            {"act": "sus", "unit": "art. 99 ust. 1"},  # not in the corpus
        ],
        "authority": "ZUS",
        "flags": ["always_review"],
        "notes": "Payer registration within 7 days.",
    }
)
SHEET = FactSheet.model_validate({"applicant_type": "company", "employees_in_poland": 2, "polish_entity": "none"})


def client_with(*replies: str, db: sqlite3.Connection | None = None) -> tuple[LLMClient, FakeCompletions]:
    fake = FakeCompletions([completion(r) for r in replies])
    client = LLMClient(db or open_runs_db(":memory:"), openai_client=SimpleNamespace(chat=SimpleNamespace(completions=fake)))  # type: ignore[arg-type]
    return client, fake


def draft_reply(*claims: dict[str, Any], not_covered: list[str] | None = None) -> str:
    return json.dumps({"claims": list(claims), "not_covered": not_covered or []})


def claim(text: str, chunk_id: str = SUS_ID_43, quote: str = GOOD_QUOTE) -> dict[str, Any]:
    return {"text": text, "claim_type": "deadline", "citations": [{"chunk_id": chunk_id, "quote": quote}]}


# --- verify: quote check ----------------------------------------------------------


def test_quote_check_ignores_layout_only() -> None:
    assert check_quote("są zobowiązani do złożenia druku - zgłoszenie płatnika", ART_43) is None  # line break, dash
    assert check_quote("w terminie 14 dni", ART_43) == "quote not found word for word in the passage"
    assert "too short" in (check_quote("7 dni", ART_43) or "")
    assert "ellipsis" in (check_quote("Płatnicy składek ... w terminie 7 dni", ART_43) or "")


# --- plan ---------------------------------------------------------------------------


def test_plan_groups_sections_and_lists_open_items() -> None:
    cards = load_catalog()
    sheet = FactSheet.model_validate(
        {"applicant_type": "company", "employees_in_poland": 2, "polish_entity": "none", "office_in_poland": False}
    )
    plan = make_plan(cards, sheet)
    assert [s.key for s in plan.sections] == ["tax", "zus_employment"]  # fixed section order
    assert {c.id for c in plan.cards} == {
        "pl.cit.permanent_establishment_risk",
        "pl.zus.foreign_employer_registration",
        "pl.pit.foreign_employer_employees",
    }
    open_ids = {i.card.id: i for i in plan.open_items}
    assert open_ids["pl.krs.sp_zoo_registration"].unknown_facts == ["forms_considered"]
    # Every card lands in exactly one place.
    assert len(plan.cards) + len(plan.open_items) + len(plan.not_applicable) == len(cards)


def test_open_item_separates_declined_facts() -> None:
    sheet = FactSheet.model_validate(
        {"applicant_type": "person", "forms_considered": ["sole_proprietorship"], "citizenship_country": {"status": "declined"}}
    )
    [item] = [i for i in make_plan(load_catalog(), sheet).open_items if i.card.id == "pl.ceidg.foreigner_eligibility"]
    assert item.declined_facts == ["citizenship_country"] and item.unknown_facts == []
    assert "not provided: citizenship_country" in item.question


# --- retrieval ----------------------------------------------------------------------


def test_pinned_passages() -> None:
    passages, missing = pinned_passages(make_corpus(), CARD)
    assert [p.chunk_id for p in passages] == [SUS_ID_43, SUS_ID_36]
    assert passages[1].cited_units == ("art. 36 ust. 2",)
    assert passages[0].act_title == "Social insurance act" and passages[0].amendments_after == 1
    assert missing == ["sus art. 99 ust. 1"]
    assert f'chunk_id="{SUS_ID_43}"' in passages[0].as_prompt()


# --- draft --------------------------------------------------------------------------


def test_draft_accepts_checked_claims() -> None:
    passages, _ = pinned_passages(make_corpus(), CARD)
    client, fake = client_with(draft_reply(claim("Register within 7 days."), not_covered=["EU rules on who pays."]))
    result = draft_card(client, CARD, passages, SHEET)

    assert [c.text for c in result.accepted] == ["Register within 7 days."]
    assert result.accepted[0].citations[0].unit_path == "sus art. 43 ust. 1"
    assert result.not_covered == ["EU rules on who pays."]
    assert len(fake.calls) == 1
    prompt = fake.calls[0]["messages"][1]["content"]
    assert '"employees_in_poland": 2' not in prompt and "- employees_in_poland: 2" in prompt
    assert "always needs professional review" in prompt and GOOD_QUOTE in prompt


def test_draft_regenerates_failed_claims_once() -> None:
    passages, _ = pinned_passages(make_corpus(), CARD)
    client, fake = client_with(
        draft_reply(claim("Good."), claim("Bad quote.", quote="w terminie 14 dni od zatrudnienia"), claim("Bad id.", chunk_id="vat:x")),
        draft_reply(claim("Fixed.", SUS_ID_36, "należy do płatnika składek"), claim("Still bad.", quote="nie ma takiego tekstu")),
    )
    result = draft_card(client, CARD, passages, SHEET)

    assert [c.text for c in result.accepted] == ["Good.", "Fixed."]
    assert [c.attempt for c in result.accepted] == [1, 2]
    rejected = [c for c in result.claims if not c.accepted]
    assert [c.text for c in rejected] == ["Bad quote.", "Bad id.", "Still bad."]
    assert "not one of the given passages" in (rejected[1].note or "")
    retry_prompt = fake.calls[1]["messages"][-1]["content"]
    assert "Bad quote." in retry_prompt and "Good." not in retry_prompt


def test_draft_without_passages_or_with_failed_call() -> None:
    client, fake = client_with("not json", "not json")
    assert draft_card(client, CARD, [], SHEET).failed and not fake.calls
    passages, _ = pinned_passages(make_corpus(), CARD)
    result = draft_card(client, CARD, passages, SHEET)
    assert result.failed and "drafting failed" in result.failed and result.claims == []


# --- write --------------------------------------------------------------------------


def make_claims() -> list[Claim]:
    return [Claim(CARD, f"Claim {n}.", "deadline", [], 1, True, id=f"C{n}") for n in (1, 2, 3)]


def test_write_drops_uncited_sentences_and_keeps_every_claim() -> None:
    plan = make_plan([CARD], SHEET)
    reply = json.dumps(
        {
            "sections": [
                {
                    "key": "zus_employment",
                    "sentences": [
                        {"text": "You register within 7 days.", "claim_ids": ["C1", "C1"]},
                        {"text": "Good luck with your company!", "claim_ids": []},
                        {"text": "Invented.", "claim_ids": ["C9"]},
                    ],
                }
            ]
        }
    )
    client, _ = client_with(reply)
    result = write_sections(client, plan, {"zus_employment": make_claims()}, SHEET)

    sentences = result.sentences["zus_employment"]
    assert [(s.text, s.claim_ids, s.verbatim) for s in sentences] == [
        ("You register within 7 days.", ["C1"], False),
        ("Claim 2.", ["C2"], True),
        ("Claim 3.", ["C3"], True),
    ]
    assert result.uncited == ["Good luck with your company!", "Invented."]


def test_write_falls_back_to_claims_when_call_fails() -> None:
    client, _ = client_with("not json", "not json")
    result = write_sections(client, make_plan([CARD], SHEET), {"zus_employment": make_claims()}, SHEET)
    assert [s.text for s in result.sentences["zus_employment"]] == ["Claim 1.", "Claim 2.", "Claim 3."]


# --- the assembled report -------------------------------------------------------------


def test_build_report_end_to_end() -> None:
    runs = open_runs_db(":memory:")
    runs.execute("INSERT INTO run (id, created_at, as_of_date, corpus_json, config_json) VALUES ('r1', '', '', '{}', '{}')")
    corpus_conn = make_corpus()
    write_reply = json.dumps(
        {"sections": [{"key": "zus_employment", "sentences": [{"text": "You file within 7 days.", "claim_ids": ["C1"]}]}]}
    )
    client, _ = client_with(
        draft_reply(claim("Register within 7 days."), claim("Bad.", quote="zupełnie inny tekst tutaj")),
        draft_reply(),  # the retry drops the bad claim
        write_reply,
        db=runs,
    )
    report = build_report(
        client, corpus_conn, runs, [CARD], SHEET,
        run_id="r1", as_of="2026-12-12", corpus=corpus.snapshot(corpus_conn), confirmed=True,
    )  # fmt: skip

    md = report.markdown
    assert "## Social insurance and payroll" in md
    assert "**Needs professional review:** Register as a contribution payer with ZUS." in md
    assert "- You file within 7 days. [C1]" in md
    assert f"**[C1]** sus art. 43 ust. 1 (DU/2026/1474, legal state 2026-10-04): „{GOOD_QUOTE}”" in md
    assert "legal basis not found in the corpus: sus art. 99 ust. 1" in md
    assert "does not reflect 1 later amendment(s)" in md
    assert "- employees in poland: 2" in md
    assert "- applicant type: company" in md

    rows = runs.execute("SELECT id, final_label, attempt FROM claim WHERE run_id = 'r1' ORDER BY id").fetchall()
    assert [tuple(r) for r in rows] == [("C1", "quote_checked", 1), ("X1", "dropped", 1)]
    saved = runs.execute("SELECT markdown, claim_ids_in_order_json FROM report WHERE run_id = 'r1'").fetchone()
    assert saved["markdown"] == md and json.loads(saved["claim_ids_in_order_json"]) == ["C1"]


@pytest.mark.parametrize("confirmed", [True, False])
def test_report_says_whether_facts_were_confirmed(confirmed: bool) -> None:
    runs = open_runs_db(":memory:")
    client, _ = client_with(draft_reply(), db=runs)
    report = build_report(
        client, make_corpus(), runs, [CARD], SHEET,
        run_id="r2", as_of="2026-12-12", corpus={}, confirmed=confirmed,
    )  # fmt: skip
    assert ("(not confirmed by you)" in report.markdown) is not confirmed
    assert "_No checked statement could be made" in report.markdown


def test_renumber_follows_report_order() -> None:
    from navigator.pipeline.draft import DraftResult
    from navigator.pipeline.report import renumber
    from navigator.pipeline.write import Sentence, WriteResult

    claims = make_claims()  # C1, C2, C3
    written = WriteResult({"zus_employment": [Sentence("b", ["C3"]), Sentence("a", ["C1", "C3"]), Sentence("c", ["C2"])]})
    renumber([DraftResult(CARD, claims, [])], written)
    assert [c.id for c in claims] == ["C2", "C3", "C1"]  # old C1 is cited second
    assert [s.claim_ids for s in written.sentences["zus_employment"]] == [["C1"], ["C2", "C1"], ["C3"]]
