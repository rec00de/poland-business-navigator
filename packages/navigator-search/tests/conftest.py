"""Shared fixtures: a tiny in-memory corpus and a fake embedder.

Skips this package's tests when it is not installed (plain `uv sync`).
"""

import importlib.util

if importlib.util.find_spec("navigator_search") is None:
    collect_ignore_glob = ["test_*.py"]
else:
    import hashlib
    import re
    import sqlite3
    from collections.abc import Iterator, Sequence
    from datetime import date

    import numpy as np
    import pytest

    from navigator import corpus
    from navigator.ingest.chunker import Chunk
    from navigator.ingest.eli import ResolvedText
    from navigator.ingest.sources import SourceManifest
    from navigator_search import methods

    ART_1 = "Art. 1. Ustawa określa zasady ubezpieczeń społecznych."
    ART_36 = "Art. 36. 2. Obowiązek zgłoszenia do ubezpieczeń społecznych należy do płatnika składek."
    ART_43 = "Art. 43. 1. Płatnicy składek są zobowiązani do złożenia druku – zgłoszenie płatnika składek w terminie 7 dni."

    def store(conn: sqlite3.Connection, chunks: list[Chunk], text_eli: str = "DU/2026/1") -> None:
        manifest = SourceManifest(id="sus", kind="statute", authority_rank=1, title="Social insurance act", eli="DU/1998/887")
        corpus.store_version(
            conn, manifest, ResolvedText("DU/1998/887", text_eli, True, date(2026, 1, 1)),
            legal_state_date=None, content_hash="h", parser_version="2", chunks=chunks,
        )  # fmt: skip

    def default_chunks() -> list[Chunk]:
        return [
            Chunk("art. 1", (), 1, ART_1, ["art. 1"]),
            Chunk("art. 36 ust. 2", (), 2, ART_36, ["art. 36", "art. 36 ust. 2"]),
            Chunk("art. 43 ust. 1", (), 3, ART_43, ["art. 43", "art. 43 ust. 1"]),
        ]

    @pytest.fixture
    def corpus_conn() -> sqlite3.Connection:
        conn = corpus.open_corpus_db(":memory:")
        store(conn, default_chunks())
        return conn

    class FakeEmbedder:
        """Bag of words hashed into 64 dimensions: texts sharing words get similar vectors."""

        name = "fake-embedder"

        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def encode(self, texts: Sequence[str]) -> np.ndarray:
            self.calls.append(list(texts))
            out = np.zeros((len(texts), 64), dtype=np.float32)
            for row, text in enumerate(texts):
                for word in re.findall(r"\w+", text.lower()):
                    out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
                norm = np.linalg.norm(out[row])
                if norm:
                    out[row] /= norm
            return out

    @pytest.fixture
    def fake_embedder() -> Iterator[FakeEmbedder]:
        embedder = FakeEmbedder()
        methods.set_embedder(embedder)
        yield embedder
        methods.set_embedder(None)
