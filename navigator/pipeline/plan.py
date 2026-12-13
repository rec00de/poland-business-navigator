"""Plan: turns the rules engine's results into report sections and open questions. Code only, no model.

- Cards that apply become research tasks, grouped into sections in a fixed order.
- Cards that depend on a missing fact become open questions, naming the facts.
- Cards that do not apply are listed, so the report can say what was ruled out.

Nothing outside the catalog enters the plan: "a model never decides which
obligations exist".
"""

from dataclasses import dataclass, field

from navigator.catalog import ObligationCard
from navigator.rules import Applicability, evaluate_catalog
from navigator.schemas import FactSheet, FactStatus

# Section key (a card's `section`) -> heading, in report order.
SECTIONS: dict[str, str] = {
    "legal_form": "Legal form",
    "registration": "Registration",
    "tax": "Income tax",
    "vat": "VAT",
    "zus_employment": "Social insurance and employment",
}


@dataclass
class Section:
    key: str
    title: str
    cards: list[ObligationCard] = field(default_factory=list)


@dataclass
class OpenItem:
    """A card we could not decide, and why."""

    card: ObligationCard
    unknown_facts: list[str]  # never answered
    declined_facts: list[str]  # the user chose not to say

    @property
    def question(self) -> str:
        parts = []
        if self.unknown_facts:
            parts.append(f"unknown: {', '.join(self.unknown_facts)}")
        if self.declined_facts:
            parts.append(f"not provided: {', '.join(self.declined_facts)}")
        return f"Whether this applies to you: {self.card.title} ({'; '.join(parts)})."


@dataclass
class Plan:
    sections: list[Section]
    open_items: list[OpenItem]
    not_applicable: list[ObligationCard]

    @property
    def cards(self) -> list[ObligationCard]:
        return [card for section in self.sections for card in section.cards]


# Derived facts are reported as the fact they come from.
_SOURCE_FACT = {"citizenship_eu_eea": "citizenship_country"}


def make_plan(cards: list[ObligationCard], sheet: FactSheet) -> Plan:
    results = evaluate_catalog(cards, sheet)
    by_id = {card.id: card for card in cards}
    sections: dict[str, Section] = {}
    open_items: list[OpenItem] = []
    not_applicable: list[ObligationCard] = []

    for card_id, result in results.items():
        card = by_id[card_id]
        if result.status is Applicability.APPLIES:
            title = SECTIONS.get(card.section, card.section.replace("_", " ").capitalize())
            sections.setdefault(card.section, Section(card.section, title)).cards.append(card)
        elif result.status is Applicability.DEPENDS_ON_MISSING_FACT:
            facts = list(dict.fromkeys(_SOURCE_FACT.get(f, f) for f in result.missing_facts))
            declined = [f for f in facts if sheet.get(f).status is FactStatus.DECLINED]
            open_items.append(OpenItem(card, [f for f in facts if f not in declined], declined))
        else:
            not_applicable.append(card)

    order = list(SECTIONS)
    ordered = sorted(sections.values(), key=lambda s: (order.index(s.key) if s.key in order else len(order), s.key))
    return Plan(ordered, open_items, not_applicable)
