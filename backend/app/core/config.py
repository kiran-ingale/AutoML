import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "AutoML API"
    app_env: str = "development"
    database_url: str | None = None
    storage_dir: Path = Path("storage")
    training_runner: Literal["local", "worker"] = "local"
    router_evidence_path: Path | None = None
    stage1_hybrid_path: Path | None = None
    tfm_evidence_path: Path | None = None
    tfm_selector_path: Path | None = None
    tfm_uncertainty_path: Path | None = None
    tfm_cost_path: Path | None = None
    portfolio_router_path: Path | None = None
    max_upload_bytes: int = Field(default=50 * 1024 * 1024, gt=0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


def load_tfm_environment(env_file: Path = Path(".env")) -> None:
    """Expose local settings to the router and model SDKs at backend startup."""
    values = dotenv_values(env_file, encoding="utf-8")
    for key in (
        "TABPFN_TOKEN",
        "TABPFN_LICENSE_ACCEPTED",
        "TABICL_READY",
        "TABPFN_MODEL_CACHE_DIR",
        "HF_HUB_CACHE",
    ):
        value = values.get(key)
        if value is not None:
            os.environ.setdefault(key, value)
