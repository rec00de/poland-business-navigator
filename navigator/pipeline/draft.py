"""Step 5: atomic claims with chunk_id and exact quote.

For one obligation card, the writer gets the user's facts, the card (title,
authority, reviewed guidance note) and the pinned law passages. It returns
atomic claims, each citing a passage by chunk_id with an exact Polish quote,
plus `not_covered`: points it considers important that the passages do not
support. Those become open questions instead of unsupported claims.

Every citation goes through the quote check. Claims that fail are sent back
once with the reasons; failing again drops them.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from navigator.catalog import ObligationCard
from navigator.config import Role
from navigator.llm import CallResult, LLMClient
from navigator.pipeline.verify import check_quote
from navigator.retrieval import Passage
from navigator.schemas import FactSheet, FactStatus

PROMPT_VERSION = "draft@2"  # @2: search passages, marked as such

ClaimType = Literal["requirement", "deadline", "condition", "exception", "threshold", "authority", "definition"]


class DraftCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str = Field(description="chunk_id of one of the given passages")
    quote: str = Field(description="Exact Polish words copied from that passage")


class DraftClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="One requirement, deadline, condition, exception, threshold, authority or definition, in English")
    claim_type: ClaimType
    citations: list[DraftCitation]


class DraftOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[DraftClaim]
    not_covered: list[str] = Field(description="Important points for this obligation that the passages do not support")


SYSTEM_PROMPT = """\
You draft claims for one section of a first-pass report for someone starting \
IT services in Poland. You get the user's facts, one obligation and passages \
from Polish law.

Write atomic claims:
- Each claim states exactly one requirement, deadline, condition, exception, \
threshold, authority or definition, in plain English, as it applies to this user.
- Name the legal basis in the text, e.g. "Under art. 43 ust. 1 of the social insurance act, ...".
- Every number, amount, date, deadline and article reference in a claim must also \
appear in its quote.
- Do not write "must" or "is required"; write what the law says ("the act requires", \
"under art. X ..."). Do not predict how an authority will decide.
- Write 2 to 6 claims, most important first.

Citations:
- Cite only the passages given, by their chunk_id. Use no outside knowledge.
- Passages "cited by the card" are the obligation's legal basis: build the claims \
on them. Passages "found by search" are extra context and may be off topic: cite \
one only when it directly states the claim for this obligation (for example a \
deadline, exception or definition the card's passages refer to), never just \
because it is there.
- quote: copy the exact Polish words from that passage that support the claim, \
character for character: one sentence or part of one, at least 3 words, no \
ellipsis, no joined fragments.

If something important for this obligation is not in the passages (for example \
a point in the guidance note), do not make a claim of it: add one short English \
sentence to not_covered instead. Do not mention later amendments there: the \
report lists them separately.
"""


def facts_for_prompt(sheet: FactSheet) -> str:
    lines = []
    for name in FactSheet.model_fields:
        fact = sheet.get(name)
        if fact.status is FactStatus.KNOWN:
            lines.append(f"- {name}: {json.dumps(fact.value, ensure_ascii=False)}")
        elif fact.status is FactStatus.DECLINED:
            lines.append(f"- {name}: (the user chose not to say)")
    return "\n".join(lines) or "(none)"


def build_messages(card: ObligationCard, passages: list[Passage], sheet: FactSheet) -> list[dict[str, str]]:
    obligation = f"Title: {card.title}\nAuthority: {card.authority}"
    if card.notes:
        obligation += f"\nGuidance note (reviewed, for orientation only; claims need passages): {card.notes.strip()}"
    if "always_review" in card.flags:
        obligation += "\nThis obligation always needs professional review: keep claims to what the text says."
    body = (
        f"<facts>\n{facts_for_prompt(sheet)}\n</facts>\n\n"
        f"<obligation>\n{obligation}\n</obligation>\n\n"
        + "\n\n".join(p.as_prompt() for p in passages)
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": body}]


@dataclass
class Citation:
    chunk_id: str
    source_id: str
    unit_path: str  # what the cited chunk covers, e.g. "sus art. 43 ust. 1–5aa"
    quote: str
    origin: str = "card"  # "card" (pinned legal basis) or "search"


@dataclass
class Claim:
    card: ObligationCard
    text: str
    claim_type: str
    citations: list[Citation]
    attempt: int
    accepted: bool
    note: str | None = None  # why it was rejected
    id: str = ""  # C1, C2, ... assigned when the report is assembled


@dataclass
class DraftResult:
    card: ObligationCard
    claims: list[Claim]  # accepted and rejected, in order
    not_covered: list[str]
    calls: list[CallResult[Any]] = field(default_factory=list)
    failed: str | None = None  # set when no usable draft came back
    passages: list[Passage] = field(default_factory=list)  # what the drafter was given

    @property
    def accepted(self) -> list[Claim]:
        return [c for c in self.claims if c.accepted]


def _check(draft: DraftClaim, passages: dict[str, Passage]) -> tuple[list[Citation], list[str]]:
    citations, problems = [], []
    if not draft.citations:
        problems.append("no citation")
    for cit in draft.citations:
        passage = passages.get(cit.chunk_id)
        if passage is None:
            problems.append(f"{cit.chunk_id}: not one of the given passages")
            continue
        reason = check_quote(cit.quote, passage.text_pl)
        if reason:
            problems.append(f"{cit.chunk_id}: {reason}: {cit.quote!r}")
            continue
        unit = f"{passage.source_id} {passage.unit_path}"
        citations.append(Citation(passage.chunk_id, passage.source_id, unit, cit.quote, passage.origin))
    return citations, problems


def draft_card(
    client: LLMClient, card: ObligationCard, passages: list[Passage], sheet: FactSheet, *, run_id: str | None = None
) -> DraftResult:
    """Draft and quote-check claims for one card, regenerating failed claims once."""
    if not passages:
        return DraftResult(card, [], [], failed="none of the card's legal basis was found in the corpus")
    by_id = {p.chunk_id: p for p in passages}
    messages = build_messages(card, passages, sheet)
    result = DraftResult(card, [], [], passages=passages)

    call = client.structured(Role.WRITER, messages, DraftOutput, prompt_version=PROMPT_VERSION, run_id=run_id)
    result.calls.append(call)
    if call.parsed is None:
        result.failed = f"drafting failed: {call.error}"
        return result
    result.not_covered.extend(call.parsed.not_covered)

    failed: list[tuple[DraftClaim, list[str]]] = []
    for draft in call.parsed.claims:
        citations, problems = _check(draft, by_id)
        if problems:
            failed.append((draft, problems))
        else:
            result.claims.append(Claim(card, draft.text, draft.claim_type, citations, 1, True))
    if not failed:
        return result
    for draft, problems in failed:  # kept for the trace, even if the retry fixes them
        result.claims.append(Claim(card, draft.text, draft.claim_type, [], 1, False, "; ".join(problems)))

    # One regeneration, told exactly what failed.
    feedback = "\n".join(
        f"- Claim: {d.text}\n  Problems: {'; '.join(p)}" for d, p in failed
    )
    retry_messages = [
        *messages,
        {"role": "assistant", "content": call.raw_text or ""},
        {
            "role": "user",
            "content": "These claims failed the quote check:\n" + feedback + "\n\nReturn corrected versions of only "
            "these claims, with quotes copied exactly from the passages. Drop a claim if no passage supports it, "
            "and put it in not_covered instead.",
        },
    ]
    retry = client.structured(Role.WRITER, retry_messages, DraftOutput, prompt_version=PROMPT_VERSION, run_id=run_id)
    result.calls.append(retry)
    retried: list[DraftClaim] = []
    if retry.parsed is not None:
        result.not_covered.extend(retry.parsed.not_covered)
        retried = retry.parsed.claims
    for draft in retried:
        citations, problems = _check(draft, by_id)
        if problems:
            result.claims.append(Claim(card, draft.text, draft.claim_type, [], 2, False, "; ".join(problems)))
        else:
            result.claims.append(Claim(card, draft.text, draft.claim_type, citations, 2, True))
    return result
