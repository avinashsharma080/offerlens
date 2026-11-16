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

import json
import logging
import re
from collections.abc import Callable

from pydantic import BaseModel, ValidationError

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


def salvage_structured_output(error: Exception, schema: type[BaseModel]) -> BaseModel | None:
    """Rescue a good answer from a rejected request, instead of paying for a retry.

    Groq rejects a tool call with HTTP 400 `tool_use_failed` for small slips - e.g. the model
    naming the tool "ClausesReview" instead of "ClauseReview" - and puts the model's full
    answer in the error as `failed_generation`. If that answer fits our schema, use it.
    Returns None when there is nothing usable (other providers, or a truly malformed answer),
    in which case the caller's normal retry-with-feedback takes over.
    """
    body = getattr(error, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else None
    raw = err.get("failed_generation") if isinstance(err, dict) else None
    if not raw:
        return None
    for candidate in (raw, _repair_json(raw)):
        try:
            data = json.loads(candidate)
            if isinstance(data, dict) and isinstance(data.get("arguments"), dict):
                data = data["arguments"]  # {"name": ..., "arguments": {...}}
            return schema.model_validate(data)
        except (ValueError, ValidationError):
            continue
    return None


# A dangling empty string or a trailing comma right before a closing bracket: common slips of
# small models. Removing them can't change any real value, and the result must still pass the
# schema, so this is safe.
_DANGLING = re.compile(r',\s*(?:""\s*)?(?=[}\]])')


def _repair_json(raw: str) -> str:
    return _DANGLING.sub("", raw)
