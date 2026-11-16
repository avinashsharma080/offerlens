"""Provider-agnostic chat model factory.

Agent code calls `get_llm()` and never imports a provider directly, so switching
between Ollama / Groq / Gemini / OpenAI / Claude is a one-line .env change.
API keys are read by each provider package from its standard env var
(GROQ_API_KEY, GOOGLE_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, ...).

Every model returned here is wrapped with:
- a client-side rate limiter (LLM_MAX_REQUESTS_PER_MINUTE) so you never trip per-minute limits
- a UsageTracker that logs tokens and enforces optional daily budgets
"""

from collections.abc import Callable
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from pydantic import BaseModel

from offerlens.config import get_settings
from offerlens.providers import provider_kwargs, salvage_structured_output
from offerlens.usage import UsageTracker

# provider name -> pip extra that installs its LangChain integration
PROVIDER_EXTRAS = {
    "ollama": "ollama",
    "groq": "groq",
    "google_genai": "gemini",
    "openai": "openai",
    "anthropic": "anthropic",
    "huggingface": "huggingface",
}


def get_llm(provider: str | None = None, model: str | None = None) -> BaseChatModel:
    s = get_settings()
    provider = provider or s.llm_provider
    model = model or s.llm_model
    if provider not in PROVIDER_EXTRAS:
        raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use one of: {list(PROVIDER_EXTRAS)}")

    # Generic settings first; provider-specific translations come from providers.py.
    kwargs: dict = {"temperature": s.llm_temperature, **provider_kwargs(provider, model, s)}
    if s.llm_max_requests_per_minute:
        kwargs["rate_limiter"] = InMemoryRateLimiter(
            requests_per_second=s.llm_max_requests_per_minute / 60,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        )
    kwargs["callbacks"] = [
        UsageTracker(
            provider,
            model,
            Path(s.usage_log_path),
            s.llm_daily_request_limit,
            s.llm_daily_token_limit,
        )
    ]
    try:
        return init_chat_model(model=model, model_provider=provider, **kwargs)
    except ImportError as e:
        extra = PROVIDER_EXTRAS[provider]
        raise ImportError(
            f"Provider '{provider}' is not installed. Run: pip install -e \".[{extra}]\""
        ) from e


def structured(
    schema: type[BaseModel], provider: str | None = None, model: str | None = None
) -> Callable[[list], BaseModel]:
    """A function that sends messages and returns `schema` filled in by the model.

    All agents use this instead of calling `with_structured_output` themselves, so one place
    handles provider quirks: if a provider rejects an answer that actually fits the schema
    (see providers.salvage_structured_output), the answer is rescued instead of retried.
    """
    runnable = get_llm(provider, model).with_structured_output(schema)

    def call(messages: list) -> BaseModel:
        try:
            return runnable.invoke(messages)
        except Exception as e:
            rescued = salvage_structured_output(e, schema)
            if rescued is None:
                raise
            return rescued

    return call
