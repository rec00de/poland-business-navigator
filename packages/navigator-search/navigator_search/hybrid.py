"""Hybrid search: word search (BM25 over lemmas) and vector search, merged.

Each query version (the 2 Polish rewrites plus the English original) is
searched both ways (word search only for the Polish versions: the Polish
lemmatizer cannot read English). The ranked lists are merged with
reciprocal rank fusion: a chunk scores sum(1 / (60 + rank)) over the lists
it appears in, so a chunk ranked high in several lists comes first. RRF uses
ranks only, so BM25 scores and cosine similarities never need to be put on
one scale.
"""

from collections.abc import Sequence

RRF_K = 60  # the usual constant: damps the difference between rank 1 and rank 2
DEPTH = 20  # results taken from each list before merging


def rrf(lists: Sequence[Sequence[str]], k: int, *, rrf_k: int = RRF_K) -> list[str]:
    """Merge ranked lists of chunk ids; ties keep the order of first appearance."""
    scores: dict[str, float] = {}
    for ranked in lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores, key=lambda c: -scores[c])[:k]
