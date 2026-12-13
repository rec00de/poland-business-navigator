# navigator-search

Optional search for Poland Business Navigator: Polish lemmas (spaCy) and
multilingual embeddings (BGE-M3, run locally), merged into hybrid search.

```bash
uv sync --all-packages        # from the repo root: installs navigator + navigator-search
uv run navigator-search info  # versions and the torch device (mps on Apple silicon)
```

Without this package, `navigator run` uses pinned articles only.
