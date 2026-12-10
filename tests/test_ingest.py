"""Tests for the ELI client (fake HTTP), corpus storage and lookups, and end-to-end ingest of a sample PDF.

No network: the ELI API is replaced by httpx.MockTransport.
"""

import json
import sqlite3
from datetime import date
from pathlib import Path

import httpx
import pytest

from navigator import corpus
from navigator.catalog import load_catalog
from navigator.ingest.build import ingest_source
from navigator.ingest.chunker import Chunk
from navigator.ingest.eli import EliClient, ResolvedText
from navigator.ingest.sources import SourceManifest, load_sources
from navigator.settings import get_settings

FIXTURES = Path(__file__).parent / "fixtures"
VAT = SourceManifest(id="vat", kind="statute", authority_rank=1, title="VAT act", eli="DU/2004/535")

ACTS = {
    "DU/2004/535": {
        "title": "Ustawa o VAT",
        "references": {"Inf. o tekście jednolitym": [{"id": "DU/2025/775"}, {"id": "DU/2026/1263"}, {"id": "DU/2024/361"}]},
    },
    "DU/2026/1263": {
        "title": "Obwieszczenie",
        "announcementDate": "2026-09-01",
        "references": {"Nowelizacje po tekście jednolitym": [{"id": "DU/2026/1556"}, {"id": "DU/2026/1446"}]},
    },
    "DU/2026/1446": {"title": "Ustawa o zmianie ustawy o VAT"},
    "DU/2026/1556": {"title": "Ustawa o asystencji"},
    "DU/2018/649": {"title": "Ustawa bez tekstu jednolitego", "announcementDate": "2018-03-30", "references": {}},
}


def fake_eli(pdf: bytes = b"%PDF-1.7 fake", calls: list[str] | None = None) -> EliClient:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/eli/acts/")
        if calls is not None:
            calls.append(path)
        if path.endswith("/text.pdf"):
            return httpx.Response(200, content=pdf)
        if path in ACTS:
            return httpx.Response(200, json=ACTS[path])
        return httpx.Response(404)

    return EliClient(httpx.Client(base_url="https://api.sejm.gov.pl/eli/acts/", transport=httpx.MockTransport(handler)))


# --- ELI client -------------------------------------------------------------------


def test_resolve_picks_newest_consolidated_text() -> None:
    resolved = fake_eli().resolve("DU/2004/535")
    assert resolved.text_eli == "DU/2026/1263" and resolved.consolidated
    assert resolved.announced_on == date(2026, 9, 1)
    assert [a.eli for a in resolved.amendments_after] == ["DU/2026/1446", "DU/2026/1556"]
    assert resolved.amendments_after[0].title == "Ustawa o zmianie ustawy o VAT"


def test_resolve_without_consolidated_text_uses_the_act() -> None:
    resolved = fake_eli().resolve("DU/2018/649")
    assert resolved.text_eli == "DU/2018/649" and not resolved.consolidated and resolved.amendments_after == []


def test_download_is_cached(tmp_path: Path) -> None:
    calls: list[str] = []
    client = fake_eli(calls=calls)
    first = client.download_pdf("DU/2026/1263", tmp_path)
    second = client.download_pdf("DU/2026/1263", tmp_path)
    assert first == second == tmp_path / "DU_2026_1263.pdf"
    assert calls == ["DU/2026/1263/text.pdf"]


def test_download_rejects_non_pdf(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="did not return a PDF"):
        fake_eli(pdf=b"<html>error</html>").download_pdf("DU/2026/1263", tmp_path)


# --- Corpus storage --------------------------------------------------------------


def chunk(path: str, text: str, paths: list[str] | None = None) -> Chunk:
    return Chunk(path, ("DZIAŁ I",), 1, text, paths or [path])


def store(conn: sqlite3.Connection, text_eli: str, chunks: list[Chunk], content_hash: str = "h1") -> int:
    resolved = ResolvedText("DU/2004/535", text_eli, True, date(2026, 9, 1))
    version_id, _ = corpus.store_version(
        conn, VAT, resolved, legal_state_date="2026-08-26", content_hash=content_hash, parser_version="1", chunks=chunks
    )
    return version_id


def test_store_and_lookup() -> None:
    conn = corpus.open_corpus_db(":memory:")
    store(conn, "DU/2026/1263", [chunk("art. 113 ust. 1–2", "Art. 113.\n1. Zwalnia się od podatku sprzedaż", ["art. 113", "art. 113 ust. 1"])])
    row = corpus.get_unit(conn, "vat", "Art. 113 ust 1")  # normalized before lookup
    assert row is not None and row["unit_path"] == "art. 113 ust. 1–2"
    assert row["id"] == "vat:DU-2026-1263:art-113-ust-1–2"
    assert corpus.get_unit(conn, "vat", "art. 999") is None
    assert corpus.is_current(conn, "vat", "DU/2026/1263", "h1", "1")
    assert not corpus.is_current(conn, "vat", "DU/2026/1263", "h2", "1")


def test_new_consolidated_text_supersedes_old() -> None:
    conn = corpus.open_corpus_db(":memory:")
    store(conn, "DU/2025/775", [chunk("art. 1", "Art. 1.\nstara treść")])
    store(conn, "DU/2026/1263", [chunk("art. 1", "Art. 1.\nnowa treść")])
    statuses = dict(conn.execute("SELECT text_eli, status FROM source_version").fetchall())
    assert statuses == {"DU/2025/775": "superseded", "DU/2026/1263": "active"}
    assert "nowa" in corpus.get_unit(conn, "vat", "art. 1")["text_pl"]


def test_reingesting_same_text_replaces_it() -> None:
    conn = corpus.open_corpus_db(":memory:")
    store(conn, "DU/2026/1263", [chunk("art. 1", "Art. 1.\npierwsza")])
    store(conn, "DU/2026/1263", [chunk("art. 1", "Art. 1.\ndruga")], content_hash="h2")
    assert conn.execute("SELECT COUNT(*) FROM source_version").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM chunk_fts").fetchone()[0] == 1


def test_duplicate_paths_warn_and_keep_first() -> None:
    conn = corpus.open_corpus_db(":memory:")
    resolved = ResolvedText("DU/2004/535", "DU/2026/1263", True)
    _, warnings = corpus.store_version(
        conn, VAT, resolved, legal_state_date=None, content_hash="h", parser_version="1",
        chunks=[chunk("art. 99 ust. 12", "Art. 99.\nwersja A"), chunk("art. 99 ust. 12", "Art. 99.\nwersja B")],
    )  # fmt: skip
    assert warnings == ["art. 99 ust. 12 appears more than once; the index keeps the first"]
    assert "wersja A" in corpus.get_unit(conn, "vat", "art. 99 ust. 12")["text_pl"]


def test_search_ignores_diacritics() -> None:
    conn = corpus.open_corpus_db(":memory:")
    store(conn, "DU/2026/1263", [chunk("art. 96", "Art. 96.\nzgłoszenie rejestracyjne"), chunk("art. 5", "Art. 5.\ninne")])
    [hit] = corpus.search(conn, "zgloszenie rejestracyjne")
    assert hit["unit_path"] == "art. 96"


# --- End to end -------------------------------------------------------------------


def test_ingest_sample_pdf(tmp_path: Path) -> None:
    conn = corpus.open_corpus_db(":memory:")
    eli = fake_eli(pdf=(FIXTURES / "vat_sample.pdf").read_bytes())
    result = ingest_source(VAT, conn, eli, tmp_path)
    assert result.status == "stored" and result.legal_state_date == "2026-08-26"
    assert result.articles == 7 and len(result.amendments_after) == 2
    row = corpus.get_unit(conn, "vat", "art. 113 ust. 1")
    assert row is not None and "240 000 zł" in row["text_pl"]
    amendments = json.loads(row["amendments_after_json"])
    assert [a["eli"] for a in amendments] == ["DU/2026/1446", "DU/2026/1556"]
    assert ingest_source(VAT, conn, eli, tmp_path).status == "unchanged"
    assert ingest_source(VAT, conn, eli, tmp_path, force=True).status == "stored"


def test_source_manifests_load() -> None:
    sources = load_sources()
    assert {"vat", "ksh", "sus", "cit", "pit", "prawo_przedsiebiorcow", "przedsiebiorcy_zagraniczni"} <= set(sources)


def test_manifest_id_must_match_file_name(tmp_path: Path) -> None:
    (tmp_path / "vat.yaml").write_text("id: cit\nkind: statute\nauthority_rank: 1\ntitle: x\neli: DU/2004/535\n")
    with pytest.raises(ValueError, match="must match the file name"):
        load_sources(tmp_path)


# --- Cards against the real corpus (needs `navigator ingest`) ---------------------


def test_every_card_legal_basis_exists_in_corpus() -> None:
    path = get_settings().corpus_db
    if not Path(path).exists():
        pytest.skip("corpus.sqlite not built; run `navigator ingest`")
    conn = corpus.open_corpus_db(path)
    ingested = {r[0] for r in conn.execute("SELECT source_id FROM source_version WHERE status = 'active'")}
    missing, skipped = [], set()
    for card in load_catalog():
        for basis in card.legal_basis:
            if basis.act not in ingested:
                skipped.add(basis.act)
            elif corpus.get_unit(conn, basis.act, basis.unit) is None:
                missing.append(f"{card.id}: {basis.act} {basis.unit}")
    assert not missing, f"legal basis not found in corpus: {missing}"
    if skipped:
        pytest.skip(f"acts not ingested: {sorted(skipped)}")
