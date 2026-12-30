"""Runtime configuration. Everything comes from environment variables (or a git-ignored .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:  # optional: load a local .env during development
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass

DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-4o-mini",
    "hf": "meta-llama/Llama-3.1-8B-Instruct",
}


@dataclass(frozen=True)
class Settings:
    data_path: Path
    llm_provider: str          # anthropic | openai | hf | none
    llm_model: str | None
    llm_api_key: str | None
    hf_token: str | None
    llm_base_url: str | None   # optional override (any OpenAI-compatible endpoint)
    llm_timeout_s: float

    @property
    def llm_configured(self) -> bool:
        if self.llm_provider == "none":
            return False
        if self.llm_provider == "hf":
            return bool(self.hf_token or self.llm_api_key)
        return bool(self.llm_api_key)

    @property
    def model(self) -> str | None:
        return self.llm_model or DEFAULT_MODELS.get(self.llm_provider)


@lru_cache
def get_settings() -> Settings:
    data_path = Path(os.getenv("DATA_PATH", ROOT / "data" / "forecasting_ads.xlsx"))
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    provider = (os.getenv("LLM_PROVIDER") or "none").strip().lower()
    if provider not in {"anthropic", "openai", "hf", "none"}:
        raise ValueError(f"LLM_PROVIDER must be anthropic|openai|hf|none, got {provider!r}")
    return Settings(
        data_path=data_path,
        llm_provider=provider,
        llm_model=os.getenv("LLM_MODEL") or None,
        llm_api_key=os.getenv("LLM_API_KEY") or None,
        hf_token=os.getenv("HF_TOKEN") or None,
        llm_base_url=os.getenv("LLM_BASE_URL") or None,
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "60")),
    )
