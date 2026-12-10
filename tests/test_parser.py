"""Parser and chunker tests on real sample pages (golden files) plus targeted checks.

Fixtures are a few pages cut from the real consolidated texts: the announcement
pages, the annex start, articles with points/lit./superscripts/repealed units,
an omitted article range, and the act's own annexes.

To regenerate golden files after an intended parser change:
    UPDATE_GOLDEN=1 uv run pytest tests/test_parser.py
and review the diff in tests/golden/ before committing.
"""

import json
import os
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pytest

from navigator.ingest.chunker import MAX_CHARS, chunk_article, normalize_unit_path
from navigator.ingest.parser import Article, Block, Unit, legal_state_date, parse_pdf

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = Path(__file__).parent / "golden"


def snapshot(pdf: Path) -> dict:
    act = parse_pdf(pdf)
    return {
        "legal_state_date": act.legal_state_date.isoformat() if act.legal_state_date else None,
        "warnings": act.warnings,
        "articles": [asdict(a) for a in act.articles],
        "chunks": [
            {"unit_path": c.unit_path, "paths": c.paths, "text": c.text}
            for a in act.articles
            for c in chunk_article(a)
        ],
    }


@pytest.mark.parametrize("name", ["vat", "ksh"])
def test_golden(name: str) -> None:
    # Note: fixture pages are not contiguous, so text at the top of a page can attach to
    # the last article of the previous fixture page (e.g. the "ust. 11 more than once"
    # warning for VAT art. 113). The golden file records that as-is.
    got = json.loads(json.dumps(snapshot(FIXTURES / f"{name}_sample.pdf")))
    golden = GOLDEN / f"{name}_sample.json"
    if os.environ.get("UPDATE_GOLDEN"):
        golden.parent.mkdir(exist_ok=True)
        golden.write_text(json.dumps(got, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    assert got == json.loads(golden.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def vat() -> dict[str, Article]:
    return {a.label: a for a in parse_pdf(FIXTURES / "vat_sample.pdf").articles}


@pytest.fixture(scope="module")
def ksh() -> dict[str, Article]:
    return {a.label: a for a in parse_pdf(FIXTURES / "ksh_sample.pdf").articles}


def test_skips_announcement_and_annexes(vat: dict[str, Article]) -> None:
    # The announcement quotes "Art. 14.", "Art. 15." of another act; the annex lists goods.
    assert next(iter(vat)) == "1"
    assert "14" not in vat and "15" not in vat


def test_vat_article_113(vat: dict[str, Article]) -> None:
    art = vat["113"]
    assert art.heading_path == (
        "DZIAŁ XII Procedury szczególne",
        "Rozdział 1 Szczególne procedury dotyczące drobnych przedsiębiorców",
    )
    ust1 = art.units[0]
    assert (ust1.marker, ust1.label) == ("ust.", "1")
    assert ust1.blocks[0].text.startswith("1. Zwalnia się")  # footnote marker "29)" removed
    assert "240 000 zł" in ust1.blocks[0].text
    assert "gospodarczej" in ust1.blocks[0].text  # hyphenated "gospodar-" + "czej" joined
    ust2 = art.units[1]
    assert [(b.kind, b.label) for b in ust2.blocks][:6] == [
        ("text", None), ("pkt", "1"), ("pkt", "1a"), ("pkt", "2"), ("lit", "a"), ("lit", "b"),
    ]  # fmt: skip
    assert {u.label for u in art.units if u.repealed} >= {"3", "6", "7", "8"}


def test_ust_without_space(vat: dict[str, Article]) -> None:
    art = vat["96b"]  # "Art. 96b. 1.Szef" in the PDF
    assert (art.units[0].marker, art.units[0].label) == ("ust.", "1")


def test_omitted_range(vat: dict[str, Article]) -> None:
    assert "139–145" in vat
    assert vat["139–145"].body() == "(pominięte)"


def test_ksh_superscripts_and_paragraphs(ksh: dict[str, Article]) -> None:
    art = ksh["300^1"]
    assert art.heading_path[1] == "DZIAŁ IA Prosta spółka akcyjna"
    assert [(u.marker, u.label) for u in art.units][:2] == [("§", "1"), ("§", "2")]
    assert "art. 158 § 1^1" in ksh["163"].body()  # superscript inside the text


def test_legal_state_date() -> None:
    text = "z uwzględnieniem stanu prawnego na dzień\n26 sierpnia 2026 r. oraz zmian"
    assert legal_state_date(text) == date(2026, 8, 26)
    assert legal_state_date("ogłasza się jednolity tekst") is None


# --- Unit paths ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("art. 113 ust. 1", "art. 113 ust. 1"),
        ("Art. 113 ust 1", "art. 113 ust. 1"),
        ("art 4a pkt. 11", "art. 4a pkt 11"),
        ("Art. 300¹ §1", "art. 300^1 § 1"),
        ("art. 300 ^1 § 1", "art. 300^1 § 1"),
        ("art. 2 pkt 3 lit a", "art. 2 pkt 3 lit. a"),
    ],
)
def test_normalize_unit_path(raw: str, expected: str) -> None:
    assert normalize_unit_path(raw) == expected


# --- Chunking --------------------------------------------------------------------


def test_short_article_is_one_chunk() -> None:
    art = Article("5", ("DZIAŁ I",), 1, [Unit("ust.", "1", [Block("text", None, "1. Krótki.")]), Unit("ust.", "2", [Block("text", None, "2. Też.")])])
    [chunk] = chunk_article(art)
    assert chunk.text == "Art. 5.\n1. Krótki.\n2. Też."
    assert chunk.paths == ["art. 5", "art. 5 ust. 1", "art. 5 ust. 2"]


def test_long_units_are_packed() -> None:
    units = [Unit("ust.", str(i), [Block("text", None, f"{i}. " + "x" * 1000)]) for i in range(1, 7)]
    chunks = chunk_article(Article("9", (), 1, units))
    assert [c.unit_path for c in chunks] == ["art. 9 ust. 1–3", "art. 9 ust. 4–6"]
    assert all(c.text.startswith("Art. 9.\n") and len(c.text) <= MAX_CHARS + 20 for c in chunks)
    assert chunks[0].paths[0] == "art. 9" and "art. 9 ust. 4" in chunks[1].paths


def test_long_list_keeps_lead_in_with_every_group() -> None:
    lead = Block("text", None, "Ilekroć w ustawie jest mowa o:")
    points = [Block("pkt", str(i), f"{i}) " + "y" * 400) for i in range(1, 21)]
    points.insert(3, Block("lit", "a", "a) podpunkt"))
    chunks = chunk_article(Article("2", (), 1, [Unit(None, None, [lead, *points])]))
    assert len(chunks) > 1
    assert all(c.text.startswith("Art. 2.\nIlekroć w ustawie jest mowa o:\n") for c in chunks)
    assert chunks[0].unit_path.startswith("art. 2 pkt 1–")
    assert "art. 2 pkt 3 lit. a" in chunks[0].paths  # lit stays with its point
    all_points = [p for c in chunks for p in c.paths if p.count(" ") == 3]
    assert all_points == [f"art. 2 pkt {i}" for i in range(1, 21)]
