"""Track LLM token usage locally and stop before you blow through a free tier.

Every LLM call made via `get_llm()` is logged to data/usage.jsonl.
Optional daily budgets (LLM_DAILY_REQUEST_LIMIT / LLM_DAILY_TOKEN_LIMIT in .env)
make the next call fail fast with BudgetExceeded instead of hitting the provider.

See today's usage:   python -m offerlens.usage
"""

import json
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


class BudgetExceeded(RuntimeError):
    pass


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def today_totals(path: Path, provider: str) -> dict[str, int]:
    today = date.today().isoformat()
    rows = [r for r in _read(path) if r["ts"].startswith(today) and r["provider"] == provider]
    return {
        "requests": len(rows),
        "tokens": sum(r["input_tokens"] + r["output_tokens"] for r in rows),
    }


class UsageTracker(BaseCallbackHandler):
    raise_error = True  # let BudgetExceeded propagate instead of being swallowed

    def __init__(
        self,
        provider: str,
        model: str,
        log_path: Path,
        daily_request_limit: int | None = None,
        daily_token_limit: int | None = None,
    ):
        self.provider = provider
        self.model = model
        self.log_path = log_path
        self.daily_request_limit = daily_request_limit
        self.daily_token_limit = daily_token_limit

    def _check_budget(self) -> None:
        if not (self.daily_request_limit or self.daily_token_limit):
            return
        t = today_totals(self.log_path, self.provider)
        if self.daily_request_limit and t["requests"] >= self.daily_request_limit:
            raise BudgetExceeded(
                f"{self.provider}: {t['requests']} requests today, "
                f"limit {self.daily_request_limit}. Switch provider or wait until tomorrow."
            )
        if self.daily_token_limit and t["tokens"] >= self.daily_token_limit:
            raise BudgetExceeded(
                f"{self.provider}: {t['tokens']} tokens today, limit {self.daily_token_limit}."
            )

    def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
        self._check_budget()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        inp = out = reasoning = 0
        for gens in response.generations:
            for g in gens:
                usage = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                inp += usage.get("input_tokens", 0)
                out += usage.get("output_tokens", 0)
                reasoning += (usage.get("output_token_details") or {}).get("reasoning", 0)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "provider": self.provider,
            "model": self.model,
            "input_tokens": inp,
            "output_tokens": out,  # includes reasoning tokens
            "reasoning_tokens": reasoning,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def summary(path: Path) -> str:
    agg: dict[tuple, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for r in _read(path):
        a = agg[(r["ts"][:10], r["provider"], r["model"])]
        a[0] += 1
        a[1] += r["input_tokens"]
        a[2] += r["output_tokens"]
        a[3] += r.get("reasoning_tokens", 0)  # older rows didn't record it
    if not agg:
        return f"No LLM calls logged yet ({path})."
    header = (
        f"{'date':<11} {'provider':<9} {'model':<22} {'calls':>6} {'in_tok':>8} "
        f"{'out_tok':>8} {'of which reasoning':>19}"
    )
    lines = [header]
    for (d, p, m), (c, i, o, rs) in sorted(agg.items()):
        lines.append(f"{d:<11} {p:<9} {m[-22:]:<22} {c:>6} {i:>8} {o:>8} {rs:>19}")
    return "\n".join(lines)


if __name__ == "__main__":
    from offerlens.config import get_settings

    print(summary(Path(get_settings().usage_log_path)))
