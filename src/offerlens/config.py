"""App settings, read from environment variables / .env file."""

from functools import lru_cache

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "ollama"
    llm_model: str = "qwen3:4b-instruct"  # non-thinking, fits a 4 GB GPU; qwen3:8b for 8 GB+
    llm_temperature: float = 0.0
    # Qwen3/DeepSeek-style "thinking" on Ollama: slower, more tokens. Off by default.
    llm_reasoning: bool = False

    # Free-tier protection (leave empty for no limit, e.g. with Ollama)
    llm_max_requests_per_minute: float | None = None
    llm_daily_request_limit: int | None = None
    llm_daily_token_limit: int | None = None
    usage_log_path: str = "data/usage.jsonl"


@lru_cache
def get_settings() -> Settings:
    # Also export .env into os.environ so provider packages find their API keys
    # (GROQ_API_KEY, GOOGLE_API_KEY, ...). Real environment variables win.
    load_dotenv(override=False)
    return Settings()
