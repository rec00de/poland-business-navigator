"""Builds the report from confirmed facts: plan -> passages (pinned + search) -> draft -> write.

Called by `navigator run` after the user confirms the FactSheet. Stores the
claims (accepted and rejected) and the report in runs.sqlite.
"""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field

from navigator.catalog import ObligationCard
from navigator.llm import LLMClient
from navigator.pipeline.draft import Claim, DraftResult, draft_card
from navigator.pipeline.plan import Plan, make_plan
from navigator.pipeline.write import (
    DISCLAIMER_VERSION,
    WriteResult,
    render,
    write_sections,
)
from navigator.retrieval import SearchFn, card_passages
from navigator.schemas import FactSheet
from navigator.store import ClaimRow, save_claims, save_report


def renumber(drafts: list[DraftResult], written: WriteResult) -> None:
    """Give accepted claims ids C1, C2, ... in the order the report first cites them."""
    order = [i for sentences in written.sentences.values() for s in sentences for i in s.claim_ids]
    new_ids = {old: f"C{n}" for n, old in enumerate(dict.fromkeys(order), start=1)}
    for draft in drafts:
        for claim in draft.accepted:
            claim.id = new_ids.get(claim.id, claim.id)
    for sentences in written.sentences.values():
        for sentence in sentences:
            sentence.claim_ids = [new_ids.get(i, i) for i in sentence.claim_ids]


@dataclass
class ReportResult:
    markdown: str
    plan: Plan
    drafts: list[DraftResult]
    written: WriteResult
    search_errors: list[str] = field(default_factory=list)  # search failed: those cards used pinned passages

    @property
    def claims(self) -> list[Claim]:
        return [c for d in self.drafts for c in d.claims]


def build_report(
    client: LLMClient,
    corpus_conn: sqlite3.Connection,
    runs_conn: sqlite3.Connection,
    cards: list[ObligationCard],
    sheet: FactSheet,
    *,
    run_id: str,
    as_of: str,
    corpus: dict[str, dict[str, object]],
    confirmed: bool,
    progress: Callable[[str], None] = lambda _msg: None,
    search: SearchFn | None = None,
) -> ReportResult:
    """`search` adds passages beyond the card's legal basis; None = pinned passages only."""
    plan = make_plan(cards, sheet)

    drafts: list[DraftResult] = []
    search_errors: list[str] = []
    for card in plan.cards:
        progress(f"Drafting: {card.title}")
        found = card_passages(corpus_conn, card, search)
        if found.search_error:
            search_errors.append(f"{card.id}: {found.search_error}")
            search = None  # the cause (key, credits, network) would hit every card: stop searching
        draft = draft_card(client, card, found.passages, sheet, run_id=run_id)
        if found.missing and not draft.failed:
            draft.not_covered.append(f"legal basis not found in the corpus: {', '.join(found.missing)}")
        drafts.append(draft)

    # Claim ids in report order: C1, C2, ... for accepted claims, X1, X2, ... for rejected ones.
    accepted = rejected = 0
    for claim in (c for d in drafts for c in d.claims):
        if claim.accepted:
            accepted += 1
            claim.id = f"C{accepted}"
        else:
            rejected += 1
            claim.id = f"X{rejected}"

    claims_by_section: dict[str, list[Claim]] = {}
    for draft in drafts:
        claims_by_section.setdefault(draft.card.section, []).extend(draft.accepted)

    progress("Writing the report")
    written = write_sections(client, plan, claims_by_section, sheet, run_id=run_id)
    renumber(drafts, written)
    markdown = render(
        run_id=run_id,
        as_of=as_of,
        sheet=sheet,
        confirmed=confirmed,
        corpus=corpus,  # type: ignore[arg-type]
        plan=plan,
        drafts=drafts,
        written=written,
        catalog_size=len(cards),
    )

    result = ReportResult(markdown, plan, drafts, written, search_errors)
    save_claims(
        runs_conn,
        run_id,
        [
            ClaimRow(
                id=c.id,
                obligation_id=c.card.id,
                section=c.card.section,
                text_en=c.text,
                claim_type=c.claim_type,
                citations=[
                    {"chunk_id": x.chunk_id, "unit_path": x.unit_path, "quote": x.quote, "origin": x.origin}
                    for x in c.citations
                ],
                attempt=c.attempt,
                final_label="quote_checked" if c.accepted else "dropped",
                note=c.note,
            )
            for c in result.claims
        ],
    )
    order = [i for key in written.sentences for s in written.sentences[key] for i in s.claim_ids]
    save_report(runs_conn, run_id, markdown, list(dict.fromkeys(order)), DISCLAIMER_VERSION)
    return result
