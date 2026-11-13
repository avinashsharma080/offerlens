import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from offerlens.usage import BudgetExceeded, UsageTracker, summary, today_totals


def fake_llm(tracker: UsageTracker, n: int = 5) -> GenericFakeChatModel:
    replies = iter(
        AIMessage(
            content="ok",
            usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        )
        for _ in range(n)
    )
    return GenericFakeChatModel(messages=replies, callbacks=[tracker])


def test_usage_is_logged(tmp_path):
    log = tmp_path / "usage.jsonl"
    llm = fake_llm(UsageTracker("groq", "test-model", log))
    llm.invoke("hi")
    llm.invoke("hi again")
    assert today_totals(log, "groq") == {"requests": 2, "tokens": 240}
    assert "test-model" in summary(log)


def test_daily_request_budget_blocks_next_call(tmp_path):
    log = tmp_path / "usage.jsonl"
    llm = fake_llm(UsageTracker("groq", "m", log, daily_request_limit=2))
    llm.invoke("1")
    llm.invoke("2")
    with pytest.raises(BudgetExceeded):
        llm.invoke("3")


def test_budget_is_per_provider(tmp_path):
    log = tmp_path / "usage.jsonl"
    fake_llm(UsageTracker("groq", "m", log)).invoke("x")
    assert today_totals(log, "ollama")["requests"] == 0
