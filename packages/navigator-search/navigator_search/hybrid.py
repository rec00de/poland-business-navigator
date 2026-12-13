"""Hybrid search: word search (BM25 over lemmas) and vector search, merged.

Each query version (Polish rewrites plus the English original) is searched
both ways; the ranked lists are merged with reciprocal rank fusion, so a
chunk ranked high in several lists comes first.
"""
