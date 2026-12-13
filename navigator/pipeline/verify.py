"""Step 6: guards, checks and decision rules.

v0 milestone 2 has only check 1, the quote check: every quote a claim gives
must appear word for word in the passage it cites. Comparison ignores only
layout differences from the PDF (line breaks, spacing, dash and quote-mark
variants), never wording. The number guard, support, applicability and
sentence checks come with milestone 3.
"""

import re

MIN_QUOTE_WORDS = 3

_DASHES = str.maketrans({"–": "-", "—": "-", "‑": "-", " ": " ", "„": '"', "”": '"', "“": '"', "’": "'"})


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_DASHES)).strip()


def check_quote(quote: str, passage_text: str) -> str | None:
    """None if the quote is a valid, exact excerpt of the passage; otherwise the reason it fails."""
    q = normalize(quote).strip(" .,;:")
    if len(q.split()) < MIN_QUOTE_WORDS:
        return f"quote too short (fewer than {MIN_QUOTE_WORDS} words)"
    if "..." in q or "…" in q:
        return "quote joins separate pieces with an ellipsis"
    if q not in normalize(passage_text):
        return "quote not found word for word in the passage"
    return None
