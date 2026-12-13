"""Embeddings: one BGE-M3 vector per chunk, and one per query.

Chunks are embedded as "act title > heading path > unit path" plus their text,
stored in corpus.sqlite (table chunk_embedding) and refreshed only when a
chunk is new or changed. Search compares a query vector with all chunk
vectors by cosine similarity, in numpy.
"""
