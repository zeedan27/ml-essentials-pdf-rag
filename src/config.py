"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for ingestion, retrieval, generation, and API."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    pdf_path: str = "data/raw/Machine_Learning_Essentials.pdf"
    figures_cache_path: str = "data/processed/figures.json"
    figures_image_dir: str = "data/processed/figures"
    tables_image_dir: str = "data/processed/tables"
    index_dir: str = "data/index"
    port: int = 8000
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator("gemini_model")
    @classmethod
    def normalize_gemini_model(cls, value: str) -> str:
        """Map retired gemini-2.5-flash to the active gemini-3.5-flash-lite default."""
        cleaned = value.strip()
        if not cleaned or cleaned == "gemini-2.5-flash":
            return "gemini-3.5-flash-lite"
        return cleaned

    def resolve_pdf_path(self) -> Path:
        """Return configured PDF path, falling back to repo root only for default setting."""
        configured = Path(self.pdf_path)
        if configured.exists():
            return configured
        if self.pdf_path == "data/raw/Machine_Learning_Essentials.pdf":
            fallback = Path("Machine_Learning_Essentials.pdf")
            if fallback.exists():
                return fallback
        return configured


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
