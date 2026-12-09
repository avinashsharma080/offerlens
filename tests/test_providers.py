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
def reset_warnings(monkeypatch):
    providers._warned.clear()
    # Other tests may have loaded .env into os.environ (get_settings does): ignore it here
    import os
    for key in [k for k in os.environ if k.startswith(("LLM_", "JUDGE_"))]:
        monkeypatch.delenv(key)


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
    s = settings(llm_reasoning_effort="low", llm_max_retries=7)
    assert provider_kwargs(provider, model, s) == {"reasoning_effort": "low", "max_retries": 7}


def test_rate_limit_retries_default_beats_client_default():
    # Groq's client gives up after 2 retries; parallel agents on the free tier need more
    assert provider_kwargs("groq", "openai/gpt-oss-120b", settings())["max_retries"] == 6
    assert "max_retries" not in provider_kwargs("ollama", "qwen3:4b", settings())


def test_non_reasoning_model_is_skipped_with_a_warning(caplog):
    s = settings(llm_reasoning_effort="low")
    with caplog.at_level(logging.WARNING):
        assert "reasoning_effort" not in provider_kwargs("groq", "llama-3.1-8b-instant", s)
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
    assert "reasoning_effort" not in provider_kwargs("groq", "openai/gpt-oss-120b", settings())
    assert "reasoning_effort" not in provider_kwargs(
        "groq", "openai/gpt-oss-120b", settings(llm_reasoning_effort="none"))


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


def test_trailing_junk_after_a_complete_answer_is_ignored():
    from offerlens.providers import salvage_structured_output
    from offerlens.schemas import ClauseReview

    # what gpt-oss-20b produced for NimbusCloud on 2026-11-19: valid object + stray '"}'
    raw = '{"findings": [], "summary": "Key areas need clarification."}"}'
    r = salvage_structured_output(FakeGroq400(raw), ClauseReview)
    assert r is not None and r.summary == "Key areas need clarification."


def test_broken_wrapper_around_a_valid_answer_is_rescued():
    from offerlens.providers import salvage_structured_output
    from offerlens.schemas import ClauseReview

    # exact shape of gpt-oss-20b's NimbusCloud answer: dangling ,"" inside findings AND the
    # outer wrapper closed with '}"}' instead of '}}'
    raw = ('{"name": "ClauseReview", "arguments": {"findings":[{"title":"Clawback","kind":'
           '"red_flag","topic":"joining_bonus_clawback","line":32,"quote":"repay the full '
           'joining bonus","explanation":"x","ask_hr":"Pro-rata?",""}],"summary":"Some '
           'red flags."}"}')
    r = salvage_structured_output(FakeGroq400(raw), ClauseReview)
    assert r is not None and r.findings[0].ask_hr == "Pro-rata?" and r.summary == "Some red flags."
