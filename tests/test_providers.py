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


# ---------- rescuing a valid answer from a rejected tool call ----------

class FakeGroq400(Exception):
    """Shape of groq.BadRequestError for code 'tool_use_failed'."""

    status_code = 400

    def __init__(self, failed_generation: str):
        super().__init__("tool call validation failed")
        self.body = {"error": {"code": "tool_use_failed", "failed_generation": failed_generation}}


GOOD_REVIEW = (
    '{"name": "ClausesReview", "arguments": {"summary": "ok", "findings": [{"kind": "red_flag", '
    '"topic": "working_hours", "title": "48h weeks", "explanation": "long", '
    '"quote": "minimum of 48 hours per week", "line": 29}]}}'
)


def test_valid_answer_with_misnamed_tool_is_rescued():
    from offerlens.providers import salvage_structured_output
    from offerlens.schemas import ClauseReview

    r = salvage_structured_output(FakeGroq400(GOOD_REVIEW), ClauseReview)
    assert isinstance(r, ClauseReview) and r.findings[0].topic == "working_hours"


@pytest.mark.parametrize("bad", [
    '{"name": "X", "arguments": {"findings": "not a list"}}',  # wrong shape
    '{"name": "X", "arguments": {"summary": "s", "findings": [{"kind": "terrible"}]}}',
    "<tool_call> not json at all",
])
def test_truly_malformed_answer_is_not_rescued(bad):
    from offerlens.providers import salvage_structured_output
    from offerlens.schemas import ClauseReview

    assert salvage_structured_output(FakeGroq400(bad), ClauseReview) is None


def test_other_errors_are_not_touched():
    from offerlens.providers import salvage_structured_output
    from offerlens.schemas import ClauseReview

    assert salvage_structured_output(PermissionError("invalid api key"), ClauseReview) is None


def test_dangling_empty_string_and_trailing_comma_are_repaired():
    from offerlens.providers import _repair_json, salvage_structured_output
    from offerlens.schemas import ClauseReview

    broken = (
        '{"name": "ClauseReview", "arguments": {"summary": "ok", "findings": [{"kind": "caution", '
        '"topic": "probation", "title": "t", "explanation": "e", "quote": "six months probation '
        'period applies", "ask_hr": "Can it be shorter?",""},]}}'
    )
    r = salvage_structured_output(FakeGroq400(broken), ClauseReview)
    assert r is not None and r.findings[0].ask_hr == "Can it be shorter?"
    # values that merely CONTAIN such characters are untouched
    assert _repair_json('{"a": "x,\\"\\"}", "b": ""}') == '{"a": "x,\\"\\"}", "b": ""}'
