"""Client for the Sejm ELI API (api.sejm.gov.pl/eli).

Resolves an act to its latest consolidated text (tekst jednolity), lists the
amendments published after that text, and downloads the PDF into a local
cache so re-runs do not download again.
"""

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import httpx

BASE_URL = "https://api.sejm.gov.pl/eli/acts/"
USER_AGENT = "poland-business-navigator/0.1 (ingestion)"

REF_CONSOLIDATED = "Inf. o tekście jednolitym"  # on the original act: its consolidated texts
REF_AMENDED_AFTER = "Nowelizacje po tekście jednolitym"  # on a consolidated text: later amendments


@dataclass(frozen=True)
class Amendment:
    eli: str
    title: str


@dataclass(frozen=True)
class ResolvedText:
    """Which document holds the current text of an act."""

    act_eli: str  # the original act, e.g. DU/2004/535
    text_eli: str  # the document whose PDF we parse
    consolidated: bool  # True when text_eli is a consolidated text announcement
    announced_on: date | None = None  # announcement date of text_eli
    amendments_after: list[Amendment] = field(default_factory=list)


def _eli_key(eli: str) -> tuple[int, int]:
    _, year, pos = eli.split("/")
    return int(year), int(pos)


def _date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def cache_name(eli: str) -> str:
    return eli.replace("/", "_") + ".pdf"


class EliClient:
    def __init__(self, client: httpx.Client | None = None) -> None:
        self._http = client or httpx.Client(
            base_url=BASE_URL, headers={"User-Agent": USER_AGENT}, timeout=60.0, follow_redirects=True
        )

    def act(self, eli: str) -> dict[str, Any]:
        response = self._http.get(eli)
        response.raise_for_status()
        return response.json()

    def resolve(self, act_eli: str) -> ResolvedText:
        """Find the newest consolidated text of an act, or the act itself if it has none."""
        meta = self.act(act_eli)
        consolidated = [ref["id"] for ref in meta.get("references", {}).get(REF_CONSOLIDATED, [])]
        if not consolidated:
            return ResolvedText(
                act_eli=act_eli, text_eli=act_eli, consolidated=False, announced_on=_date(meta.get("announcementDate"))
            )
        latest = max(consolidated, key=_eli_key)
        latest_meta = self.act(latest)
        after = [ref["id"] for ref in latest_meta.get("references", {}).get(REF_AMENDED_AFTER, [])]
        amendments = [Amendment(eli=eli, title=self.act(eli).get("title", "")) for eli in sorted(after, key=_eli_key)]
        return ResolvedText(
            act_eli=act_eli,
            text_eli=latest,
            consolidated=True,
            announced_on=_date(latest_meta.get("announcementDate")),
            amendments_after=amendments,
        )

    def download_pdf(self, eli: str, cache_dir: Path) -> Path:
        """Return the cached PDF for `eli`, downloading it on first use."""
        path = cache_dir / cache_name(eli)
        if path.exists() and path.stat().st_size > 0:
            return path
        response = self._http.get(f"{eli}/text.pdf")
        response.raise_for_status()
        if not response.content.startswith(b"%PDF"):
            raise ValueError(f"{eli}: text.pdf did not return a PDF")
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(response.content)
        tmp.replace(path)
        return path
