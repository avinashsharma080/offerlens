"""Phase 3 agent: compare offers by the user's priorities (human-in-the-loop).

    START -> interview ⏸ -> score -> narrate -> check --numbers ok--> END
              (pause)      (code)    (LLM)      |  ^
                                                +--+ retry with feedback (max 2)

- `interview` calls `interrupt(...)`: the graph STOPS, its state is saved by the checkpointer,
  and the caller gets the question. Calling again with `Command(resume=answers)` continues
  from that exact point - even in a later request, as long as the thread_id is the same.
- `score` is pure code (compare.py). The LLM only explains the result.
- `check` is pure code: every rupee figure in the explanation must exist in the facts.
"""

import operator
import re
from collections.abc import Callable
from itertools import combinations
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from offerlens.agents.extraction import is_format_error
from offerlens.compare import (
    DEFAULT_WEIGHT,
    DIMENSIONS,
    ComparisonScores,
    OfferFacts,
    clean_weights,
    score_offers,
)
from offerlens.schemas import ComparisonNarrative

NarrateFn = Callable[[list[BaseMessage]], ComparisonNarrative]
MONEY_FIELDS = ["stated_ctc", "guaranteed_ctc", "monthly_in_hand_no_bonus",
                "monthly_in_hand_year1", "first_year_take_home"]

SYSTEM_PROMPT = """You explain a comparison of job offers to the candidate.

You are given FACTS (verified numbers and terms per offer), DIFFERENCES (pre-computed gaps
between offers), the candidate's PRIORITIES (0-5 per dimension) and SCORES computed from them.

Rules:
- Use ONLY the facts given. Never invent a term, benefit or number.
- Every rupee amount you write must be copied from FACTS or DIFFERENCES. Do not add,
  subtract, round into new figures or estimate. If you need a gap, use DIFFERENCES.
- headline: which offer fits their stated priorities best (per SCORES) and the main
  trade-off. Explain the trade-off; the decision is theirs.
- For each offer: up to 4 pros, up to 4 cons, up to 3 concrete negotiation asks. Tie them to
  the candidate's high-priority dimensions first. Use the offer names exactly as given.
- If salary_verified is false for an offer, or SCORES lists unknowns, say so in caveats.
- Plain language, short points."""


class ComparisonState(TypedDict, total=False):
    facts: list[OfferFacts]
    weights: dict[str, int]
    scores: ComparisonScores
    narrative: ComparisonNarrative | None
    issues: list[str]
    attempts: int
    log: Annotated[list[str], operator.add]


class ComparisonResult(BaseModel):
    facts: list[OfferFacts]
    scores: ComparisonScores
    narrative: ComparisonNarrative | None
    number_issues: list[str]  # non-empty = explanation shown with a warning
    log: list[str]


def differences(facts: list[OfferFacts]) -> dict[str, float]:
    """Gaps the LLM may quote, so it never has to subtract."""
    out = {}
    for a, b in combinations(facts, 2):
        for field in MONEY_FIELDS:
            x, y = getattr(a, field), getattr(b, field)
            if x is not None and y is not None and x != y:
                hi, lo = (a, b) if x > y else (b, a)
                out[f"{field}: {hi.name} minus {lo.name}"] = round(abs(x - y))
    return out


def allowed_numbers(facts: list[OfferFacts]) -> set[int]:
    nums = set(differences(facts).values())
    for f in facts:
        for v in f.model_dump().values():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 1000:
                nums.add(round(v))
    return nums


LAKH = re.compile(r"(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|LPA|L\b)", re.IGNORECASE)
# A number that looks like money: currency marker, comma grouping, or 5+ digits. Bare 4-digit
# numbers ("2000 ESOPs", "2026") are counts or years, not rupee figures.
PLAIN = re.compile(
    r"(?:₹|Rs\.?|INR)\s*(\d[\d,]*)|(\d{1,3}(?:,\d{2,3})+)|(\d{5,})", re.IGNORECASE
)


def check_numbers(text: str, allowed: set[int]) -> list[str]:
    """Rupee figures in `text` that aren't in the facts. Full figures must match exactly
    (within Re 1); lakh shorthand ("1.17L") may be rounded by up to 1%."""
    bad = []
    for m in LAKH.finditer(text):
        value = float(m.group(1)) * 100_000
        if not any(abs(value - a) <= 0.01 * a for a in allowed):
            bad.append(m.group(0))
    for m in PLAIN.finditer(LAKH.sub(" ", text)):
        digits = next(g for g in m.groups() if g)
        value = int(digits.replace(",", "") or 0)
        if value >= 1000 and not any(abs(value - a) <= 1 for a in allowed):
            bad.append(digits)
    return bad


def narrative_text(n: ComparisonNarrative) -> str:
    parts = [n.headline, *n.caveats]
    for o in n.offers:
        parts += [*o.pros, *o.cons, *o.negotiate]
    return "\n".join(parts)


def build_messages(state: ComparisonState) -> list[BaseMessage]:
    facts, scores = state["facts"], state["scores"]
    priorities = {DIMENSIONS[d][0]: w for d, w in scores.weights.items()}
    payload = (
        f"PRIORITIES (0 = don't care, 5 = most important):\n{priorities}\n\n"
        "FACTS:\n" + "\n".join(f.model_dump_json(exclude_none=True) for f in facts) + "\n\n"
        f"DIFFERENCES:\n{differences(facts)}\n\n"
        "SCORES (0-100, relative to the other offers):\n" + scores.model_dump_json()
    )
    msgs: list[BaseMessage] = [SystemMessage(SYSTEM_PROMPT), HumanMessage(payload)]
    if state.get("issues"):
        prev = state.get("narrative")
        msgs.append(HumanMessage(
            "An automatic check found problems with your previous answer:\n- "
            + "\n- ".join(state["issues"])
            + ("\n\nYour previous answer was:\n" + prev.model_dump_json() if prev else "")
            + "\n\nReturn the complete answer again, using only figures from FACTS or DIFFERENCES."
        ))
    return msgs


def default_narrate_fn() -> NarrateFn:
    from offerlens.llm import structured

    return structured(ComparisonNarrative)


def build_comparison_graph(narrate_fn: NarrateFn | None = None, checkpointer=None,
                           max_attempts: int = 2):
    fn = narrate_fn

    def interview(state: ComparisonState) -> ComparisonState:
        # Execution stops here until the caller resumes with the user's answers.
        answers = interrupt({
            "question": "How much does each of these matter to you? (0 = not at all, 5 = most)",
            "dimensions": {key: {"label": label, "help": help_} for key, (label, help_)
                           in DIMENSIONS.items()},
            "default": DEFAULT_WEIGHT,
            "offers": [f.name for f in state["facts"]],
        })
        return {"weights": clean_weights((answers or {}).get("weights")),
                "log": ["Priorities received"]}

    def score(state: ComparisonState) -> ComparisonState:
        scores = score_offers(state["facts"], state["weights"])
        top = scores.ranking[0]
        return {"scores": scores, "log": [f"Scored: {top.name} leads with {top.total}"]}

    def narrate(state: ComparisonState) -> ComparisonState:
        nonlocal fn
        if fn is None:
            fn = default_narrate_fn()
        attempt = state.get("attempts", 0) + 1
        try:
            narrative = fn(build_messages(state))
        except Exception as e:
            if not is_format_error(e):
                raise
            return {"attempts": attempt, "narrative": state.get("narrative"),
                    "issues": [f"Your answer did not match the required structure ({str(e)[:200]})"],
                    "log": [f"Explanation attempt {attempt}: wrong format"]}
        return {"attempts": attempt, "narrative": narrative, "issues": [],
                "log": [f"Explanation attempt {attempt}: written"]}

    def check(state: ComparisonState) -> ComparisonState:
        narrative = state.get("narrative")
        if narrative is None or state.get("issues"):
            return {"log": ["Number check skipped: no valid explanation yet"]}
        issues = []
        names = {f.name for f in state["facts"]}
        unknown = [o.name for o in narrative.offers if o.name not in names]
        if unknown:
            issues.append(f"Unknown offer name(s) {unknown}; use exactly: {sorted(names)}")
        bad = check_numbers(narrative_text(narrative), allowed_numbers(state["facts"]))
        if bad:
            issues.append(f"These figures are not in FACTS or DIFFERENCES: {sorted(set(bad))}")
        return {"issues": issues,
                "log": ["Number check passed" if not issues else "Number check failed: "
                        + "; ".join(issues)]}

    def route(state: ComparisonState) -> str:
        if not state.get("issues") or state["attempts"] >= max_attempts:
            return "done"
        return "retry"

    g = StateGraph(ComparisonState)
    g.add_node("interview", interview)
    g.add_node("score", score)
    g.add_node("narrate", narrate)
    g.add_node("check", check)
    g.add_edge(START, "interview")
    g.add_edge("interview", "score")
    g.add_edge("score", "narrate")
    g.add_edge("narrate", "check")
    g.add_conditional_edges("check", route, {"retry": "narrate", "done": END})
    # interrupt() needs a checkpointer: that's where the paused state lives
    return g.compile(checkpointer=checkpointer or new_checkpointer())


# Our own classes that get saved in a checkpoint. LangGraph only restores registered types.
CHECKPOINT_TYPES = [
    ("offerlens.compare", "OfferFacts"),
    ("offerlens.compare", "ComparisonScores"),
    ("offerlens.compare", "OfferScore"),
    ("offerlens.schemas", "ComparisonNarrative"),
    ("offerlens.schemas", "OfferVerdict"),
]


def new_checkpointer() -> InMemorySaver:
    """In-memory store for paused runs (lost on restart). For a real deployment swap in a
    database-backed saver (SqliteSaver / PostgresSaver) with the same serializer."""
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES))


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def start_comparison(graph, facts: list[OfferFacts], thread_id: str) -> dict:
    """Run until the interview pauses. Returns the questions to show the user."""
    if len(facts) < 2:
        raise ValueError("Need at least two offers to compare.")
    out = graph.invoke({"facts": facts, "attempts": 0, "log": []}, _config(thread_id))
    return out["__interrupt__"][0].value


def finish_comparison(graph, thread_id: str, answers: dict) -> ComparisonResult:
    """Resume the paused graph with the user's priorities and run to the end."""
    # Wrapped so the resume value is never empty: LangGraph treats a falsy value as "no
    # answer" and would pause again, but {} (= all defaults) is a valid answer for us.
    out = graph.invoke(Command(resume={"weights": answers or {}}), _config(thread_id))
    return ComparisonResult(
        facts=out["facts"], scores=out["scores"], narrative=out.get("narrative"),
        number_issues=out.get("issues", []), log=out.get("log", []),
    )
