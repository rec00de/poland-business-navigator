"""navigator-search: optional search over the navigator corpus.

Adds what pinned articles cannot: passages a card does not list (definitions,
exceptions, related provisions), found from an English or Polish question.

- embed.py:  BGE-M3 vectors for chunks and queries (local, no API)
- lemmas.py: Polish lemmas (spaCy) for word search that ignores inflection
- hybrid.py: word search + vector search, merged by reciprocal rank fusion
- cli.py:    `navigator-search info | embed | query`

It reads chunks through navigator.corpus and stores its own tables in the same
corpus.sqlite. The main tool works without this package.
"""
