"""Embeddings: one BGE-M3 vector per chunk, and one per query.

Chunks are embedded as "act title > heading path > unit path" plus their text,
so a vector also knows where the text sits in the act. Vectors are stored in
corpus.sqlite (table chunk_embedding) with a hash of that text: re-running
`navigator-search embed` only embeds chunks that are new or changed, and it
commits after every batch, so an interrupted run resumes where it stopped.

Search compares a query vector with all chunk vectors. Vectors are
normalised, so cosine similarity is a dot product: one matrix multiplication
in numpy, a few milliseconds for the whole corpus.

The model is loaded only when first needed (sentence-transformers, torch).
The only network access is the one-time download of the model weights from
the Hugging Face Hub; after that the model loads from the local cache
(~/.cache/huggingface) with no network call. Chunks and queries never leave
the machine. Tests use a fake embedder with the same interface.
"""

import hashlib
import os
import sqlite3
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

MODEL_NAME = "BAAI/bge-m3"
# Pinned model version: the same weights on every machine, and no "is there a newer
# version?" check on each load. Change it deliberately, then re-embed.
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
MAX_SEQ_LENGTH = 2048  # tokens; our longest chunks are ~3,200 characters

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunk_embedding (
    chunk_id  TEXT    NOT NULL,
    model     TEXT    NOT NULL,
    text_hash TEXT    NOT NULL,  -- sha256 of the embedded text: changes trigger re-embedding
    dim       INTEGER NOT NULL,
    vector    BLOB    NOT NULL,  -- float32, normalised to length 1
    PRIMARY KEY (chunk_id, model)
);
"""


class Embedder(Protocol):
    name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Normalised float32 vectors, one row per text."""
        ...


def pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def hub_cache_dir() -> Path:
    """Where huggingface_hub keeps downloaded models (it honours these variables too)."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def model_cached() -> bool:
    folder = "models--" + MODEL_NAME.replace("/", "--")
    return (hub_cache_dir() / folder / "snapshots" / MODEL_REVISION).is_dir()


def _set_hub_offline(offline: bool) -> None:
    """Hugging Face offline mode: no network call at all, not even a version check.

    huggingface_hub reads HF_HUB_OFFLINE when it is imported, so set the variable
    before that, and the module constant if it is already imported.
    """
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
    if "huggingface_hub" in sys.modules:
        import huggingface_hub.constants

        huggingface_hub.constants.HF_HUB_OFFLINE = offline


class BgeM3:
    """BGE-M3 through sentence-transformers, loaded on first use."""

    name = MODEL_NAME

    def __init__(self, device: str | None = None, batch_size: int = 8) -> None:
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def _load(self):  # type: ignore[no-untyped-def]
        if self._model is None:
            cached = model_cached()
            _set_hub_offline(cached)  # before sentence-transformers imports huggingface_hub
            from sentence_transformers import SentenceTransformer

            self.device = self.device or pick_device()
            try:
                self._model = SentenceTransformer(
                    MODEL_NAME, revision=MODEL_REVISION, device=self.device, local_files_only=cached
                )
            except (OSError, ValueError):
                if not cached:
                    raise
                _set_hub_offline(False)  # cache incomplete: download the missing files once
                self._model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, device=self.device)
            self._model.max_seq_length = MAX_SEQ_LENGTH
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._load().encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True
        )
        return np.asarray(vectors, dtype=np.float32)


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def embedding_text(act_title: str, heading_path: str, unit_path: str, text: str) -> str:
    where = " > ".join(part for part in (act_title, heading_path, unit_path) if part)
    return f"{where}\n{text}"


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class EmbedPlan:
    todo: list[tuple[str, str, str]]  # (chunk_id, text, hash), longest first
    up_to_date: int
    stale_removed: int


def plan_embedding(conn: sqlite3.Connection, model: str) -> EmbedPlan:
    """Which active chunks need a vector, and remove vectors of chunks that no longer exist."""
    ensure_schema(conn)
    with conn:
        stale = conn.execute(
            "DELETE FROM chunk_embedding WHERE model = ? AND chunk_id NOT IN (SELECT id FROM chunk)", (model,)
        ).rowcount
    existing = dict(conn.execute("SELECT chunk_id, text_hash FROM chunk_embedding WHERE model = ?", (model,)).fetchall())
    rows = conn.execute(
        "SELECT c.id, c.heading_path, c.unit_path, c.text_pl, s.title FROM chunk c "
        "JOIN source_version sv ON sv.id = c.version_id JOIN source s ON s.id = sv.source_id "
        "WHERE sv.status = 'active'"
    ).fetchall()
    todo, up_to_date = [], 0
    for chunk_id, heading, unit, text, title in rows:
        full = embedding_text(title, heading, unit, text)
        digest = _hash(full)
        if existing.get(chunk_id) == digest:
            up_to_date += 1
        else:
            todo.append((chunk_id, full, digest))
    # Longest first: similar lengths share a batch (less padding), and memory peaks show up early.
    todo.sort(key=lambda t: len(t[1]), reverse=True)
    return EmbedPlan(todo, up_to_date, stale)


def embed_chunks(
    conn: sqlite3.Connection,
    embedder: Embedder,
    todo: list[tuple[str, str, str]],
    *,
    batch_size: int = 8,
    progress: Callable[[int], None] = lambda _n: None,
) -> int:
    """Embed and store `todo` in batches, committing each batch. Returns how many were stored."""
    ensure_schema(conn)
    done = 0
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        vectors = embedder.encode([text for _, text, _ in batch])
        with conn:
            conn.executemany(
                "INSERT OR REPLACE INTO chunk_embedding (chunk_id, model, text_hash, dim, vector) VALUES (?, ?, ?, ?, ?)",
                [
                    (chunk_id, embedder.name, digest, int(vec.shape[0]), vec.astype(np.float32).tobytes())
                    for (chunk_id, _, digest), vec in zip(batch, vectors, strict=True)
                ],
            )
        done += len(batch)
        progress(len(batch))
    return done


class VectorIndex:
    """All active chunk vectors of one model in memory, for cosine search."""

    def __init__(self, conn: sqlite3.Connection, model: str) -> None:
        ensure_schema(conn)
        rows = conn.execute(
            "SELECT e.chunk_id, e.vector FROM chunk_embedding e JOIN chunk c ON c.id = e.chunk_id "
            "JOIN source_version sv ON sv.id = c.version_id WHERE e.model = ? AND sv.status = 'active'",
            (model,),
        ).fetchall()
        self.ids = [r[0] for r in rows]
        self.matrix = (
            np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 0), np.float32)
        )

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        scores = self.matrix @ query_vector.astype(np.float32)
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]


def coverage(conn: sqlite3.Connection, model: str) -> tuple[int, int]:
    """(active chunks with a vector, active chunks)."""
    ensure_schema(conn)
    total = conn.execute(
        "SELECT COUNT(*) FROM chunk c JOIN source_version sv ON sv.id = c.version_id WHERE sv.status = 'active'"
    ).fetchone()[0]
    embedded = conn.execute(
        "SELECT COUNT(*) FROM chunk_embedding e JOIN chunk c ON c.id = e.chunk_id "
        "JOIN source_version sv ON sv.id = c.version_id WHERE e.model = ? AND sv.status = 'active'",
        (model,),
    ).fetchone()[0]
    return embedded, total
