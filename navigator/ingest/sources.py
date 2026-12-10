"""Source manifests: one YAML file per act in data/pl/sources/, loaded and validated here."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

SOURCES_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "pl" / "sources"


class SourceManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    kind: Literal["statute", "regulation", "guidance", "interpretation"]
    authority_rank: int = Field(ge=1, le=4)
    title: str
    eli: str = Field(pattern=r"^[A-Z]+/\d{4}/\d+$", description="ELI id of the original act, e.g. DU/2004/535")


def load_sources(directory: Path = SOURCES_DIR) -> dict[str, SourceManifest]:
    """All manifests, keyed by id. Raises ValueError naming the file at fault."""
    sources: dict[str, SourceManifest] = {}
    for path in sorted(directory.glob("*.yaml")):
        try:
            manifest = SourceManifest.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        if manifest.id != path.stem:
            raise ValueError(f"{path.name}: id {manifest.id!r} must match the file name")
        sources[manifest.id] = manifest
    return sources
