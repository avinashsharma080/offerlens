"""Provider adapters: translate OUR generic settings into each provider's own parameters.

Everything else in OfferLens is provider-agnostic (rate limiting, usage budgets, structured
output, validation/critic loops, evals). Only a few knobs differ between providers, and they
all live here - so supporting a new provider means adding one entry below, nothing else.

Generic setting -> provider parameter
  LLM_REASONING_EFFORT (none|low|medium|high)
      groq / openai / anthropic / google_genai -> `reasoning_effort` (only on reasoning models)
      ollama                                   -> `reasoning` on/off
  LLM_NUM_CTX
      ollama -> `num_ctx` (cloud providers manage context size themselves)

Sending reasoning parameters to a NON-reasoning model makes some APIs reject the request, so
each provider lists which model names reason. If the setting can't be applied, we warn
instead of silently ignoring it.
"""

import logging
from collections.abc import Callable

from offerlens.config import Settings

log = logging.getLogger(__name__)

# Model-name fragments that identify reasoning models, per provider. Update as providers
# release models. Verified parameter names: langchain-groq/openai/anthropic/google-genai all
# expose `reasoning_effort`; langchain-ollama exposes `reasoning`.
REASONING_MODELS: dict[str, tuple[str, ...]] = {
    "groq": ("gpt-oss",),
    "openai": ("gpt-oss", "o1", "o3", "o4", "gpt-5"),
    "anthropic": ("claude-opus-4", "claude-sonnet-4", "claude-opus-5", "claude-sonnet-5",
                  "claude-fable"),
    "google_genai": ("gemini-2.5", "gemini-3"),
}

_warned: set[tuple[str, str]] = set()


def is_reasoning_model(provider: str, model: str) -> bool:
    return any(frag in model for frag in REASONING_MODELS.get(provider, ()))


def _warn_once(provider: str, model: str, msg: str) -> None:
    if (provider, model) not in _warned:
        _warned.add((provider, model))
        log.warning(msg)


def _reasoning_effort_param(provider: str, model: str, s: Settings) -> dict:
    """Cloud providers that take `reasoning_effort` on reasoning models."""
    effort = s.llm_reasoning_effort
    if not effort:
        return {}
    if not is_reasoning_model(provider, model):
        _warn_once(provider, model,
                   f"LLM_REASONING_EFFORT={effort} ignored: '{model}' on {provider} isn't a "
                   "known reasoning model (see REASONING_MODELS in providers.py).")
        return {}
    if effort == "none":
        return {}  # provider default for that model
    return {"reasoning_effort": effort}


def _ollama(provider: str, model: str, s: Settings) -> dict:
    # Ollama only has thinking on/off, so map the effort scale onto it.
    return {
        "reasoning": s.llm_reasoning_effort in ("medium", "high"),
        "num_ctx": s.llm_num_ctx,
    }


ADAPTERS: dict[str, Callable[[str, str, Settings], dict]] = {
    "ollama": _ollama,
    "groq": _reasoning_effort_param,
    "openai": _reasoning_effort_param,
    "anthropic": _reasoning_effort_param,
    "google_genai": _reasoning_effort_param,
    # "huggingface": no provider-specific knobs yet
}


def provider_kwargs(provider: str, model: str, s: Settings) -> dict:
    """Provider-specific keyword arguments for init_chat_model. Unknown provider -> {}."""
    adapter = ADAPTERS.get(provider)
    return adapter(provider, model, s) if adapter else {}
