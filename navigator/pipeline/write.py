"""Step 7: report with claim ids per sentence.

The writer turns each section's accepted claims into readable sentences for
this user. Every sentence must list the claim ids it states. Code then
enforces the rules, whatever the model wrote:

- a sentence with no claim id, or an id that is not an accepted claim of that
  section, is dropped (counted as `uncited`);
- an accepted claim that no kept sentence cites is added verbatim, so nothing
  checked is lost;
- if the writer call fails, every section falls back to its claims verbatim.

Everything else in the report (header, facts, sources, open questions, what
was ruled out, what was not checked) is rendered by code, not by the model.
"""

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from navigator.config import Role
from navigator.llm import CallResult, LLMClient
from navigator.pipeline.draft import Claim, DraftResult, facts_for_prompt
from navigator.pipeline.plan import Plan
from navigator.schemas import FactSheet, FactStatus

PROMPT_VERSION = "write@1"
DISCLAIMER_VERSION = "disclaimer@1"
DISCLAIMER = (
    "This is a first-pass navigator, not legal or tax advice. It covers only the obligations in its catalog, "
    "and its claims have so far passed only an exact-quote check against the law. "
    "Confirm everything with a Polish lawyer or accountant before acting."
)


class WrittenSentence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    claim_ids: list[str] = Field(description="Ids of the claims this sentence states, e.g. ['C1', 'C2']")


class WrittenSection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(description="The section key as given")
    sentences: list[WrittenSentence]


class WrittenReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sections: list[WrittenSection]


SYSTEM_PROMPT = """\
You write the sections of a first-pass report for someone starting IT services \
in Poland, from claims that have already been checked against the law.

Rules:
- Write each section as a few short, plain-English sentences addressed to the user ("you").
- Every sentence states only what its claims say, and lists their ids in claim_ids. \
You may combine claims of the same section, reorder them and adapt the wording to \
the user's facts, but keep every condition, exception, number, deadline and \
article reference.
- Add nothing else: no advice, no extra facts, no obligations, no introductions \
or summaries without claim ids.
- Do not write "must" or "is required"; keep the claims' wording ("under art. X, ...").
- Return one entry per section key given, using the same keys.
"""


def build_messages(plan: Plan, claims_by_section: dict[str, list[Claim]], sheet: FactSheet) -> list[dict[str, str]]:
    parts = [f"<facts>\n{facts_for_prompt(sheet)}\n</facts>"]
    for section in plan.sections:
        claims = claims_by_section.get(section.key, [])
        if not claims:
            continue
        lines = [f"[{c.id}] ({c.card.title}) {c.text}" for c in claims]
        parts.append(f'<section key="{section.key}" title="{section.title}">\n' + "\n".join(lines) + "\n</section>")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "\n\n".join(parts)}]


@dataclass
class Sentence:
    text: str
    claim_ids: list[str]
    verbatim: bool = False  # True when it is a claim's own text (writer skipped it or failed)


@dataclass
class WriteResult:
    sentences: dict[str, list[Sentence]]  # section key -> sentences
    uncited: list[str] = field(default_factory=list)  # sentences dropped for missing or wrong claim ids
    call: CallResult[Any] | None = None


def write_sections(
    client: LLMClient, plan: Plan, claims_by_section: dict[str, list[Claim]], sheet: FactSheet, *, run_id: str | None = None
) -> WriteResult:
    if not any(claims_by_section.values()):
        return WriteResult({})
    call = client.structured(
        Role.WRITER, build_messages(plan, claims_by_section, sheet), WrittenReport, prompt_version=PROMPT_VERSION, run_id=run_id
    )
    written = {s.key: s.sentences for s in call.parsed.sections} if call.parsed else {}
    result = WriteResult({}, call=call)

    for key, claims in claims_by_section.items():
        allowed = {c.id for c in claims}
        kept: list[Sentence] = []
        for s in written.get(key, []):
            ids = list(dict.fromkeys(s.claim_ids))
            if ids and all(i in allowed for i in ids):
                kept.append(Sentence(s.text.strip(), ids))
            else:
                result.uncited.append(s.text)
        cited = {i for s in kept for i in s.claim_ids}
        kept += [Sentence(c.text, [c.id], verbatim=True) for c in claims if c.id not in cited]
        result.sentences[key] = kept
    return result


# --- Rendering ------------------------------------------------------------------


def _fact_line(name: str, sheet: FactSheet) -> str | None:
    fact = sheet.get(name)
    if fact.status is FactStatus.UNKNOWN:
        return None
    if fact.status is FactStatus.DECLINED:
        value = "not provided"
    elif isinstance(fact.value, bool):
        value = "yes" if fact.value else "no"
    elif isinstance(fact.value, list):
        value = ", ".join(map(str, fact.value))
    else:
        value = str(fact.value)
    return f"- {name.replace('_', ' ')}: {value}"


def render(
    *,
    run_id: str,
    as_of: str,
    sheet: FactSheet,
    confirmed: bool,
    corpus: dict[str, dict[str, Any]],
    plan: Plan,
    drafts: list[DraftResult],
    written: WriteResult,
    catalog_size: int,
) -> str:
    claims = {c.id: c for d in drafts for c in d.accepted}
    out = [
        "# Poland Business Navigator: first-pass report",
        "",
        f"As of {as_of} · run `{run_id}`",
        "",
        f"> {DISCLAIMER}",
        "",
        "## Your situation",
        "",
        "Facts this report assumes" + ("" if confirmed else " (not confirmed by you)") + ":",
        "",
    ]
    out += [line for name in FactSheet.model_fields if (line := _fact_line(name, sheet))]

    for section in plan.sections:
        sentences = written.sentences.get(section.key, [])
        out += ["", f"## {section.title}", ""]
        review = [c.title for c in section.cards if "always_review" in c.flags]
        if review:
            out += [f"**Needs professional review:** {'; '.join(review)}.", ""]
        if not sentences:
            out.append("_No checked statement could be made from the law text for this section; see the open questions._")
        out += [f"- {s.text} " + "".join(f"[{i}]" for i in s.claim_ids) for s in sentences]

    used = [i for key in written.sentences for s in written.sentences[key] for i in s.claim_ids]
    if used:
        out += ["", "## Sources", ""]
        for cid in dict.fromkeys(used):
            claim = claims[cid]
            for cit in claim.citations:
                info = corpus.get(cit.source_id, {})
                state = info.get("legal_state_date") or f"announced {info.get('announced_on')}"
                found = ", found by search" if cit.origin == "search" else ""
                out.append(f"- **[{cid}]** {cit.unit_path} ({info.get('text_eli', '?')}, legal state {state}{found}): „{cit.quote}”")

    out += ["", "## Open questions for a Polish lawyer or accountant", ""]
    questions = [f"- {item.question}" for item in plan.open_items]
    for d in drafts:
        if d.failed:
            questions.append(f"- {d.card.title}: not covered by this report ({d.failed}).")
        questions += [f"- {d.card.title}: {text}" for text in d.not_covered]
    cited_sources = {cit.source_id for c in claims.values() for cit in c.citations}
    for source_id in sorted(cited_sources):
        n = corpus.get(source_id, {}).get("amendments_after", 0)
        if n:
            questions.append(f"- The text of `{source_id}` used here does not reflect {n} later amendment(s): check them.")
    questions.append("- Anything about your situation that the facts above do not capture.")
    out += questions

    if plan.not_applicable:
        out += ["", "## Ruled out for your situation", ""]
        out += [f"- {card.title}" for card in plan.not_applicable]

    out += [
        "",
        "## What this report did not check",
        "",
        f"- Only the {catalog_size} obligations in the catalog were considered; others may apply.",
        "- Claims passed an exact-quote check only. Whether each passage fully supports its claim, and "
        "whether it applies to you, has not been checked yet.",
        "- Double tax treaties, EU regulations and official guidance are not in the corpus yet.",
        "",
    ]
    return "\n".join(out)
