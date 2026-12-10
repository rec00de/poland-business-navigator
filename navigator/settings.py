"""Environment settings, loaded from the process environment and `.env`.

Secrets and machine-specific paths live here. Role -> model mapping and
provider routing stay in `config.py`, which is checked into the repo.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # OpenRouter
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_app_name: str = "poland-business-navigator"
    openrouter_app_url: str | None = None

    # Local storage
    corpus_db: Path = Field(default=Path("corpus.sqlite"), validation_alias="NAVIGATOR_CORPUS_DB")
    runs_db: Path = Field(default=Path("runs.sqlite"), validation_alias="NAVIGATOR_RUNS_DB")
    runs_dir: Path = Field(default=Path("runs"), validation_alias="NAVIGATOR_RUNS_DIR")
    raw_dir: Path = Field(default=Path("data/raw"), validation_alias="NAVIGATOR_RAW_DIR")  # downloaded PDFs

    def require_api_key(self) -> str:
        """Return the OpenRouter key or fail with a clear message."""
        if self.openrouter_api_key is None or not self.openrouter_api_key.get_secret_value():
            raise RuntimeError("OPENROUTER_API_KEY is not set. Copy .env.example to .env and fill it in.")
        return self.openrouter_api_key.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    return Settings()
