"""Skip this package's tests when it is not installed (plain `uv sync`)."""

import importlib.util

if importlib.util.find_spec("navigator_search") is None:
    collect_ignore_glob = ["test_*.py"]
