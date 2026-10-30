"""All settings in one place, read from environment variables (or a local .env file)."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="DOCX_", extra="ignore")

    data_dir: Path = ROOT / "data"
    reports_dir: Path = ROOT / "reports"

    # Extractor: a vision-language model served by vLLM (OpenAI-compatible API)
    vllm_url: str = "http://127.0.0.1:8000"
    model: str = "Qwen/Qwen3.5-4B"
    max_side: int = 1280  # longest image side sent to the model (chosen on dev)
    max_tokens: int = 4096

    # Routing: a document goes straight through only if every field's confidence is at least
    # this (chosen on dev for 98% field accuracy) and every rule passes.
    field_threshold: float = 0.9

    # Pipeline
    concurrency: int = 16
    checkpoint_db: Path = ROOT / "data" / "checkpoints.sqlite"
    review_db: Path = ROOT / "data" / "review.sqlite"
    export_dir: Path = ROOT / "outputs" / "exports"
    slack_webhook_url: str = ""
    api_key: str = "change-me"


settings = Settings()
