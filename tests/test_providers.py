"""Generic settings are translated per provider (providers.py), never silently dropped."""

import logging

import pytest

from offerlens import providers
from offerlens.config import Settings
from offerlens.providers import provider_kwargs


def settings(**kw) -> Settings:
    # _env_file=None: don't let the developer's real .env leak into tests
    return Settings(_env_file=None, **kw)


@pytest.fixture(autouse=True)
def reset_warnings():
    providers._warned.clear()


@pytest.mark.parametrize(
    "provider, model",
    [
        ("groq", "openai/gpt-oss-120b"),
        ("openai", "gpt-5-mini"),
        ("anthropic", "claude-sonnet-5-5"),
        ("google_genai", "gemini-2.5-flash"),
    ],
)
def test_same_setting_reaches_every_cloud_provider(provider, model):
    s = settings(llm_reasoning_effort="low")
    assert provider_kwargs(provider, model, s) == {"reasoning_effort": "low"}


def test_non_reasoning_model_is_skipped_with_a_warning(caplog):
    s = settings(llm_reasoning_effort="low")
    with caplog.at_level(logging.WARNING):
        assert provider_kwargs("groq", "llama-3.1-8b-instant", s) == {}
        provider_kwargs("groq", "llama-3.1-8b-instant", s)  # second call: no repeat warning
    warnings = [r for r in caplog.records if "ignored" in r.message]
    assert len(warnings) == 1 and "REASONING_MODELS" in warnings[0].message


def test_ollama_maps_effort_to_on_off_and_sets_context():
    assert provider_kwargs("ollama", "qwen3:4b", settings(llm_reasoning_effort="low")) == {
        "reasoning": False, "num_ctx": 8192,
    }
    on = provider_kwargs("ollama", "qwen3:4b", settings(llm_reasoning_effort="high",
                                                        llm_num_ctx=16384))
    assert on == {"reasoning": True, "num_ctx": 16384}


def test_unset_or_none_effort_leaves_provider_default():
    assert provider_kwargs("groq", "openai/gpt-oss-120b", settings()) == {}
    assert provider_kwargs("groq", "openai/gpt-oss-120b",
                           settings(llm_reasoning_effort="none")) == {}


def test_unknown_provider_gets_no_special_kwargs():
    assert provider_kwargs("some_future_provider", "x", settings(llm_reasoning_effort="low")) == {}


def test_invalid_effort_value_is_rejected_early():
    with pytest.raises(ValueError):
        settings(llm_reasoning_effort="extreme")
