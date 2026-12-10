"""Parses the PDF of a Polish act (Dziennik Ustaw layout) into articles and their units.

Works from PyMuPDF spans (text plus font size, bold and superscript flags):

- skips the announcement (obwieszczenie) pages before "Załącznik do obwieszczenia"
  and the act's own annexes after "Załącznik(i) do ustawy"
- drops page headers, footnote markers like "29)" and footnote text
- keeps superscript unit numbers as "300^1"
- splits text into paragraphs by line gaps, then builds
  Art. -> ust. / § -> pkt -> lit., with heading paths (DZIAŁ, Rozdział, ...)
"""

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

import pymupdf

PARSER_VERSION = "2"  # bump when stored output changes, so `navigator ingest` re-parses

BODY_MIN_SIZE = 9.5  # body text is 10 pt; footnotes 9 pt, markers 6-6.5 pt
HEADER_MAX_Y = 60.0  # page header "Dziennik Ustaw – 12 – Poz. 1263" sits above this
SAME_LINE_Y = 3.0  # spans this close vertically are one visual line
PARAGRAPH_GAP = 14.5  # line spacing is 12 pt inside a paragraph, about 17 between

_NUM = r"\d+[a-z]*(?:\^\d+[a-z]*)?"  # 22, 22a, 42ha, 300^1
ART_RE = re.compile(rf"^Art\.\s*({_NUM}(?:\s*[–-]\s*{_NUM})?)\.\s*(.*)$", re.S)
UST_RE = re.compile(rf"^({_NUM})\.\s+(.*)$", re.S)
UST_FIRST_RE = re.compile(rf"^({_NUM})\.\s*(?=[A-ZĄĆĘŁŃÓŚŹŻ(„])(.*)$", re.S)  # "Art. 96b. 1.Szef" (no space)
PAR_RE = re.compile(rf"^§\s*({_NUM})\.\s+(.*)$", re.S)
PKT_RE = re.compile(rf"^({_NUM})\)\s*(.*)$", re.S)
LIT_RE = re.compile(r"^([a-z]{1,3}(?:\^\d+)?)\)\s+(.*)$", re.S)
HEADING_RE = re.compile(
    r"^(KSIĘGA|Księga|TYTUŁ|Tytuł|DZIAŁ|Dział|ROZDZIAŁ|Rozdział|ODDZIAŁ|Oddział)\s+"
    r"([IVXLCDM]+[A-Z]?|\d+[a-z]*)(?:\^\d+[a-z]*)?$"  # DZIAŁ XII, DZIAŁ IA, Rozdział 2a, Rozdział 1^1
)
HEADING_LEVEL = {"księga": 0, "tytuł": 1, "dział": 2, "rozdział": 3, "oddział": 4}
REPEALED_RE = re.compile(r"^\(uchylon[yae]\)$")
FOOTNOTE_MARK_RE = re.compile(r"^\d+\)$")
START_MARK = "Załącznik do obwieszczenia"
END_RE = re.compile(r"^Załącznik(i)?( nr \d+)? do ustawy")
LEGAL_STATE_RE = re.compile(r"stanu prawnego na dzień (\d{1,2}) (\w+) (\d{4}) r\.")
MONTHS = {
    m: i
    for i, m in enumerate(
        "stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października listopada grudnia".split(), 1
    )
}


# --- Result model ------------------------------------------------------------


@dataclass
class Block:
    """One paragraph inside a unit. `text` keeps its own marker, e.g. '1) wewnątrz…'."""

    kind: Literal["text", "pkt", "lit"]
    label: str | None
    text: str


@dataclass
class Unit:
    """An ustęp ('ust.') or paragraf ('§'), or the unnumbered body of an article (marker None)."""

    marker: Literal["ust.", "§"] | None
    label: str | None
    blocks: list[Block] = field(default_factory=list)

    @property
    def repealed(self) -> bool:
        if len(self.blocks) != 1:
            return False
        text = self.blocks[0].text
        if self.label is not None:
            text = re.sub(rf"^(§\s*)?{re.escape(self.label)}\.\s*", "", text)
        return bool(REPEALED_RE.match(text.strip()))


@dataclass
class Article:
    label: str  # "113", "22a", "300^1"
    heading_path: tuple[str, ...]
    page: int
    units: list[Unit] = field(default_factory=list)

    @property
    def repealed(self) -> bool:
        return bool(self.units) and all(u.repealed for u in self.units)

    def body(self) -> str:
        return "\n".join(b.text for u in self.units for b in u.blocks)


@dataclass
class ParsedAct:
    articles: list[Article]
    legal_state_date: date | None
    warnings: list[str] = field(default_factory=list)


# --- Lines -------------------------------------------------------------------


@dataclass
class _Line:
    page: int
    y: float
    text: str
    bold: bool
    small: bool  # no body-size text: footnotes, annex labels


def _span_text(spans: list[dict[str, Any]]) -> tuple[str, bool | None, bool]:
    """Text of one PyMuPDF line, its first body span's bold flag, and whether it has body text."""
    parts: list[str] = []
    bold: bool | None = None
    has_body = False
    for span in spans:
        text, size, flags = span["text"], span["size"], span["flags"]
        if flags & 1:  # superscript
            stripped = text.strip()
            if not stripped or FOOTNOTE_MARK_RE.match(stripped):
                continue  # footnote marker
            if size < BODY_MIN_SIZE:
                if parts:
                    parts[-1] = parts[-1].rstrip()
                parts.append("^" + stripped)  # unit number like 300^1
            else:
                parts.append(text)  # formulas
            continue
        if size < BODY_MIN_SIZE:
            parts.append(text)
            continue
        if text.strip():
            has_body = True
            if bold is None:
                bold = bool(flags & 16)
        parts.append(text)
    return "".join(parts), bold, has_body


def _page_lines(page: pymupdf.Page, page_no: int) -> list[_Line]:
    raw: list[tuple[float, float, list[dict[str, Any]]]] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            if line["spans"]:
                raw.append((line["bbox"][1], line["bbox"][0], line["spans"]))
    raw.sort(key=lambda r: (r[0], r[1]))

    groups: list[list[tuple[float, float, list[dict[str, Any]]]]] = []
    for item in raw:
        if groups and abs(groups[-1][0][0] - item[0]) <= SAME_LINE_Y:
            groups[-1].append(item)
        else:
            groups.append([item])

    lines: list[_Line] = []
    for group in groups:
        y = group[0][0]
        if y < HEADER_MAX_Y:
            continue
        texts, bold, has_body = [], None, False
        for _, _, spans in sorted(group, key=lambda r: r[1]):
            text, b, body = _span_text(spans)
            texts.append(text)
            bold = b if bold is None else bold
            has_body = has_body or body
        text = re.sub(r"\s+", " ", " ".join(texts)).strip()
        if text:
            lines.append(_Line(page_no, y, text, bool(bold), small=not has_body))
    return lines


# --- Paragraphs ----------------------------------------------------------------


@dataclass
class _Para:
    page: int
    text: str
    bold: bool
    heading: bool = False


def _starts_unit(text: str) -> bool:
    return any(r.match(text) for r in (ART_RE, UST_RE, PAR_RE, PKT_RE, LIT_RE, HEADING_RE)) or text.startswith("– ")


def _join(a: str, b: str) -> str:
    if a.endswith("-") and len(a) > 1 and a[-2].isalpha():
        if b[:1].islower():
            return a[:-1] + b  # hyphenated word: "gospodar-" + "czej"
        return a + b
    return f"{a} {b}"


def _paragraphs(lines: list[_Line]) -> list[_Para]:
    paras: list[_Para] = []
    prev: _Line | None = None
    for line in lines:
        is_heading = bool(HEADING_RE.match(line.text))
        new = (
            prev is None
            or is_heading
            or paras[-1].heading
            or (line.bold and ART_RE.match(line.text) is not None)
            or (line.page == prev.page and line.y - prev.y > PARAGRAPH_GAP)
            or (line.page != prev.page and _starts_unit(line.text))
        )
        if new:
            paras.append(_Para(line.page, line.text, line.bold, heading=is_heading))
        else:
            paras[-1].text = _join(paras[-1].text, line.text)
        prev = line
    return paras


# --- Structure -----------------------------------------------------------------


def _norm_label(label: str) -> str:
    return re.sub(r"\s+", "", label)


def _add_paragraph(article: Article, text: str, first: bool) -> None:
    if m := PAR_RE.match(text):
        article.units.append(Unit("§", _norm_label(m.group(1)), [Block("text", None, text)]))
        return
    m = (UST_RE.match(text) or UST_FIRST_RE.match(text)) if first else UST_RE.match(text)
    if m and (first or (article.units and article.units[-1].marker == "ust.")):
        article.units.append(Unit("ust.", _norm_label(m.group(1)), [Block("text", None, text)]))
        return
    if not article.units:
        article.units.append(Unit(None, None))
    unit = article.units[-1]
    if m := PKT_RE.match(text):
        unit.blocks.append(Block("pkt", _norm_label(m.group(1)), text))
    elif m := LIT_RE.match(text):
        unit.blocks.append(Block("lit", m.group(1), text))
    else:
        unit.blocks.append(Block("text", None, text))


def _structure(paras: list[_Para]) -> list[Article]:
    articles: list[Article] = []
    headings: list[tuple[int, str]] = []
    expect_title = False
    article: Article | None = None
    for para in paras:
        text = para.text
        if para.heading:
            m = HEADING_RE.match(text)
            assert m is not None
            level = HEADING_LEVEL[m.group(1).lower()]
            headings = [h for h in headings if h[0] < level] + [(level, text)]
            expect_title = True
            continue
        art = ART_RE.match(text) if para.bold else None
        if expect_title and para.bold and art is None:
            level, name = headings[-1]
            headings[-1] = (level, f"{name} {text}")
            expect_title = False
            continue
        expect_title = False
        if art is not None:
            article = Article(_norm_label(art.group(1)), tuple(h for _, h in headings), para.page)
            articles.append(article)
            rest = art.group(2).strip()
            if rest:
                _add_paragraph(article, rest, first=True)
            continue
        if article is not None:
            _add_paragraph(article, text, first=False)
    return articles


# --- Entry point -----------------------------------------------------------------


def legal_state_date(text: str) -> date | None:
    """'z uwzględnieniem stanu prawnego na dzień 26 sierpnia 2026 r.' -> 2026-08-26."""
    m = LEGAL_STATE_RE.search(re.sub(r"\s+", " ", text))
    if not m or m.group(2) not in MONTHS:
        return None
    return date(int(m.group(3)), MONTHS[m.group(2)], int(m.group(1)))


def parse_pdf(path: Path) -> ParsedAct:
    with pymupdf.open(path) as doc:
        first_page = doc[0].get_text() if doc.page_count else ""
        lines = [line for i, page in enumerate(doc) for line in _page_lines(page, i + 1)]

    start = next((i + 1 for i, line in enumerate(lines) if line.text.startswith(START_MARK)), 0)
    end = next((i for i in range(start, len(lines)) if lines[i].small and END_RE.match(lines[i].text)), len(lines))
    body = [line for line in lines[start:end] if not line.small]

    articles = _structure(_paragraphs(body))
    warnings: list[str] = []
    seen: set[str] = set()
    for article in articles:
        if article.label in seen:
            warnings.append(f"duplicate article label art. {article.label} (page {article.page})")
        seen.add(article.label)
        unit_labels = [u.label for u in article.units if u.label]
        for label in sorted({x for x in unit_labels if unit_labels.count(x) > 1}):
            marker = next(u.marker for u in article.units if u.label == label)
            warnings.append(f"art. {article.label} has {marker} {label} more than once (versions in force at different dates?)")
    if not articles:
        warnings.append("no articles found")
    return ParsedAct(articles, legal_state_date(first_page), warnings)
