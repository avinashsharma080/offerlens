"""App settings, read from environment variables / .env file."""

from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "ollama"
    llm_model: str = "qwen3:4b-instruct"  # non-thinking, fits a 4 GB GPU; qwen3:8b for 8 GB+
    llm_temperature: float = 0.0
    # How hard reasoning ("thinking") models think. Reasoning tokens are billed as output
    # tokens, so "low" saves a lot. Each provider's parameter is set in providers.py.
    # Empty = provider default.
    llm_reasoning_effort: Literal["none", "low", "medium", "high"] | None = None
    # Ollama context window. Ollama's default (4096) silently truncates a long offer letter.
    # Bigger = more VRAM; 8192 fits a 4B model on a 4 GB GPU (partly on CPU).
    llm_num_ctx: int = 8192
    # How often a cloud client retries after rate limits / temporary errors. Clients wait for
    # the provider's "retry after" time between attempts. Groq's default (2) gives up too soon
    # on the free tier's 8,000 tokens/minute when two agents run in parallel.
    llm_max_retries: int = 6

    # LLM-as-judge: a second AI call checks each clause finding against its quote (judge.py).
    # Costs one extra call per analysis. judge_model empty = same model as LLM_MODEL.
    llm_judge: bool = True
    judge_model: str | None = None

    # Tracing: "off" or "phoenix" (local UI at http://localhost:6006, data stays on this
    # machine). Needs: pip install -e ".[trace]" and `phoenix serve` running. See tracing.py.
    observability: Literal["off", "phoenix"] = "off"
    phoenix_endpoint: str = "http://localhost:6006/v1/traces"
    trace_project: str = "offerlens"

    # Free-tier protection (leave empty for no limit, e.g. with Ollama)
    llm_max_requests_per_minute: float | None = None
    llm_daily_request_limit: int | None = None
    llm_daily_token_limit: int | None = None
    usage_log_path: str = "data/usage.jsonl"
    # Saved offer analyses and payslip results (SQLite, git-ignored, stays on this machine)
    store_path: str = "data/offerlens.db"


@lru_cache
def get_settings() -> Settings:
    # Also export .env into os.environ so provider packages find their API keys
    # (GROQ_API_KEY, GOOGLE_API_KEY, ...). Real environment variables win.
    load_dotenv(override=False)
    return Settings()
