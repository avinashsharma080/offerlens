"""Phase 3 agent: compare offers by the user's priorities (human-in-the-loop).

    START -> interview ⏸ -> score -> narrate -> check --numbers ok--> judge --> END
              (pause)      (code)    (LLM)      |  ^                  (LLM)
                                                +--+ retry with feedback (max 2)

- `interview` calls `interrupt(...)`: the graph STOPS, its state is saved by the checkpointer,
  and the caller gets the question. Calling again with `Command(resume=answers)` continues
  from that exact point - even in a later request, as long as the thread_id is the same.
- `score` is pure code (compare.py). The LLM only explains the result.
- `check` is pure code: every rupee figure in the explanation must exist in the facts.
- `judge` reads each pro / con / negotiation point next to the facts (judge.py): a point that
  isn't supported is removed and listed for the user to check; an overstated one gets a note.
"""

import operator
import re
from collections.abc import Callable
from itertools import combinations
from typing import Annotated, Literal, TypedDict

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
from offerlens.judge import JudgeFn, judge_statements, resolve_judge
from offerlens.schemas import ComparisonNarrative
from offerlens.validate import _inr

NarrateFn = Callable[[list[BaseMessage]], ComparisonNarrative]
# Money facts the explanation may compare, with the meaning the LLM must not mix up
MONEY_LABELS = {
    "stated_ctc": "CTC stated in the letter",
    "guaranteed_ctc": "guaranteed CTC (CTC minus variable pay; includes non-cash items)",
    "monthly_in_hand_no_bonus": "guaranteed monthly in-hand pay (if no bonus is paid)",
    "monthly_in_hand_year1": "monthly in-hand in year 1 (tax on expected bonuses deducted)",
    "first_year_take_home": "total take-home in year 1 (incl. expected bonuses)",
}
MONEY_FIELDS = list(MONEY_LABELS)

SYSTEM_PROMPT = """You explain a comparison of job offers to the candidate.

You are given FACTS (verified numbers and terms per offer), DIFFERENCES (pre-written
comparisons between offers), the candidate's PRIORITIES (0-5 per dimension) and SCORES.

Rules:
- Use ONLY the facts given. Never invent a term, benefit or number.
- Every rupee amount you write must be copied from FACTS or DIFFERENCES. Do not add,
  subtract, round into new figures or estimate.
- NEVER work out yourself which offer has more or less money. To compare money, copy the
  relevant DIFFERENCES sentence. Different money fields mean different things (see
  MEANINGS) - e.g. guaranteed CTC and guaranteed monthly in-hand pay can favour different
  offers. Name the field you mean.
- LEADERS says, per dimension, which offer is better according to the scoring. Never
  contradict it: e.g. if LEADERS says an offer is better on "Freedom to leave", don't call the
  other offer freer. Restrictions (longer notice, bonds, clawbacks, non-competes) are always
  cons for freedom to leave, never pros.
- The overall verdict is shown separately; you write the details. The decision is theirs.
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
    judged_out: list[str]  # points the judge removed, with its reason
    log: Annotated[list[str], operator.add]


class ComparisonResult(BaseModel):
    facts: list[OfferFacts]
    scores: ComparisonScores
    narrative: ComparisonNarrative | None
    number_issues: list[str]  # non-empty = explanation shown with a warning
    judged_out: list[str] = []  # points set aside by the judge ("check these yourself")
    log: list[str]


def comparisons(facts: list[OfferFacts]) -> list[tuple[str, OfferFacts, OfferFacts, int]]:
    """(field, higher offer, lower offer, gap) for every money field where two offers differ."""
    out = []
    for a, b in combinations(facts, 2):
        for field in MONEY_FIELDS:
            x, y = getattr(a, field), getattr(b, field)
            if x is not None and y is not None and round(x) != round(y):
                hi, lo = (a, b) if x > y else (b, a)
                out.append((field, hi, lo, round(abs(x - y))))
    return out


def differences(facts: list[OfferFacts]) -> dict[str, int]:
    """Gaps the LLM may quote, so it never has to subtract."""
    return {f"{field}: {hi.name} minus {lo.name}": gap
            for field, hi, lo, gap in comparisons(facts)}


def difference_sentences(facts: list[OfferFacts]) -> list[str]:
    """The same gaps, written out so the direction can't be misread."""
    return [
        f"{hi.name} has {_inr(gap)} MORE {MONEY_LABELS[field]} than {lo.name} "
        f"({_inr(getattr(hi, field))} vs {_inr(getattr(lo, field))})."
        for field, hi, lo, gap in comparisons(facts)
    ]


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


def leader_sentences(scores: ComparisonScores) -> list[str]:
    """Per dimension, who the scoring code says is better - so the LLM doesn't re-judge it."""
    out = []
    for dim, (label, meaning) in DIMENSIONS.items():
        leaders = scores.best_per_dimension.get(dim, [])
        unknown = scores.unknowns.get(dim, [])
        if leaders:
            out.append(f"{label} ({meaning}): {' and '.join(leaders)} is better.")
        elif unknown:
            out.append(f"{label}: can't compare, the letter doesn't say for {', '.join(unknown)}.")
        else:
            out.append(f"{label}: no difference between the offers.")
    return out


def money_values(text: str) -> list[tuple[str, float, float]]:
    """Every rupee figure in `text` as (as written, value, allowed error). Full figures must
    match within Re 1; lakh shorthand ("1.17L") may be rounded by up to 1%."""
    found = []
    for m in LAKH.finditer(text):
        value = float(m.group(1)) * 100_000
        found.append((m.group(0), value, 0.01 * value))
    for m in PLAIN.finditer(LAKH.sub(" ", text)):
        digits = next(g for g in m.groups() if g)
        value = int(digits.replace(",", "") or 0)
        if value >= 1000:
            found.append((digits, value, 1))
    return found


def check_numbers(text: str, allowed: set[int]) -> list[str]:
    """Rupee figures in `text` that aren't in the facts."""
    return [raw for raw, v, tol in money_values(text)
            if not any(abs(v - a) <= max(tol, 1) for a in allowed)]


UP = re.compile(r"\b(higher|more|greater|larger|bigger|above|exceeds?)\b", re.IGNORECASE)
DOWN = re.compile(r"\b(lower|less|smaller|below|fewer)\b", re.IGNORECASE)


def check_directions(narrative: ComparisonNarrative, facts: list[OfferFacts]) -> list[str]:
    """Catch real numbers compared the wrong way round, e.g. QuillPay's card saying its
    guaranteed CTC is 'higher' when NimbusCloud's is higher. Looks at each offer's own
    pros/cons: if a point quotes one of that offer's money figures (or a gap to another offer)
    together with exactly one direction word, the facts must agree with that direction."""
    by_name = {f.name: f for f in facts}
    issues = []
    for verdict in narrative.offers:
        me = by_name.get(verdict.name)
        if me is None:
            continue
        for point in [*verdict.pros, *verdict.cons]:
            up, down = bool(UP.search(point)), bool(DOWN.search(point))
            if up == down:  # no direction, or ambiguous ("more leave, lower pay")
                continue
            values = money_values(point)
            for field in MONEY_FIELDS:
                mine = getattr(me, field)
                if mine is None:
                    continue
                for other in facts:
                    theirs = getattr(other, field)
                    if other is me or theirs is None or round(mine) == round(theirs):
                        continue
                    gap = abs(mine - theirs)
                    quoted = any(abs(v - mine) <= max(t, 1) or abs(v - gap) <= max(t, 1)
                                 for _, v, t in values)
                    if quoted and up != (mine > theirs):
                        issues.append(
                            f'"{point}" (for {me.name}) says {"higher" if up else "lower"}, but '
                            f"its {MONEY_LABELS[field]} is {_inr(mine)} vs {_inr(theirs)} for "
                            f"{other.name}. Copy the matching DIFFERENCES sentence instead."
                        )
    return issues


def narrative_text(n: ComparisonNarrative) -> str:
    parts = list(n.caveats)
    for o in n.offers:
        parts += [*o.pros, *o.cons, *o.negotiate]
    return "\n".join(parts)


def evidence_text(state: ComparisonState) -> str:
    """Everything the writer was given: also what the judge checks the points against."""
    facts, scores = state["facts"], state["scores"]
    priorities = {DIMENSIONS[d][0]: w for d, w in scores.weights.items()}
    return (
        f"PRIORITIES (0 = don't care, 5 = most important):\n{priorities}\n\n"
        "FACTS:\n" + "\n".join(f.model_dump_json(exclude_none=True) for f in facts) + "\n\n"
        "MEANINGS:\n" + "\n".join(f"- {k}: {v}" for k, v in MONEY_LABELS.items()) + "\n\n"
        "DIFFERENCES:\n" + "\n".join(f"- {s}" for s in difference_sentences(facts)) + "\n\n"
        "LEADERS:\n" + "\n".join(f"- {s}" for s in leader_sentences(scores)) + "\n\n"
        "SCORES (0-100, relative to the other offers):\n" + scores.model_dump_json()
    )


def build_messages(state: ComparisonState) -> list[BaseMessage]:
    msgs: list[BaseMessage] = [SystemMessage(SYSTEM_PROMPT), HumanMessage(evidence_text(state))]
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


def judge_narrative(narrative: ComparisonNarrative, evidence: str, judge_fn: JudgeFn
                    ) -> tuple[ComparisonNarrative, list[str], str]:
    """Each pro / con / negotiation point is checked against the evidence. no -> removed
    (listed for the user to check), partly -> kept with the checker's note. Fails open."""
    points = [(i, kind, point) for i, o in enumerate(narrative.offers)
              for kind in ("pros", "cons", "negotiate") for point in getattr(o, kind)]
    labels = {"pros": "pro", "cons": "con", "negotiate": "negotiation ask"}
    statements = [f"{narrative.offers[i].name} {labels[k]}: {pt}" for i, k, pt in points]
    checks = judge_statements(statements, evidence, judge_fn)
    if checks is None:
        return narrative, [], "Judge unavailable; points kept as is"
    verdict = {c.text: c for c in checks}
    offers = [o.model_copy(update={"pros": [], "cons": [], "negotiate": []})
              for o in narrative.offers]
    removed, counts = [], {"yes": 0, "partly": 0, "no": 0}
    for (i, kind, point), stmt in zip(points, statements):
        c = verdict.get(stmt)
        if c is not None and c.verdict == "no":
            counts["no"] += 1
            removed.append(f"{stmt} ({c.reason})")
            continue
        if c is not None and c.verdict == "partly":
            counts["partly"] += 1
            point = f"{point} (Checker: {c.reason})"
        else:
            counts["yes"] += 1
        getattr(offers[i], kind).append(point)
    summary = ", ".join(f"{n} {k}" for k, n in counts.items() if n)
    return narrative.model_copy(update={"offers": offers}), removed, f"Judge: {summary}"


def build_comparison_graph(narrate_fn: NarrateFn | None = None, checkpointer=None,
                           max_attempts: int = 2,
                           judge_fn: JudgeFn | None | Literal["auto"] = "auto"):
    """judge_fn="auto": the judge runs only with the real writer model (tests pass fakes)."""
    fn = narrate_fn
    judge = resolve_judge(judge_fn, real_model=narrate_fn is None)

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
        issues += check_directions(narrative, state["facts"])
        return {"issues": issues,
                "log": ["Number check passed" if not issues else "Number check failed: "
                        + "; ".join(issues)]}

    def route(state: ComparisonState) -> str:
        if not state.get("issues") or state["attempts"] >= max_attempts:
            return "judge"
        return "retry"

    def judge_step(state: ComparisonState) -> ComparisonState:
        narrative = state.get("narrative")
        if judge is None or narrative is None:
            return {"judged_out": []}
        narrative, removed, log = judge_narrative(narrative, evidence_text(state), judge)
        return {"narrative": narrative, "judged_out": removed, "log": [log]}

    g = StateGraph(ComparisonState)
    g.add_node("interview", interview)
    g.add_node("score", score)
    g.add_node("narrate", narrate)
    g.add_node("check", check)
    g.add_node("judge", judge_step)
    g.add_edge(START, "interview")
    g.add_edge("interview", "score")
    g.add_edge("score", "narrate")
    g.add_edge("narrate", "check")
    g.add_conditional_edges("check", route, {"retry": "narrate", "judge": "judge"})
    g.add_edge("judge", END)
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
        number_issues=out.get("issues", []), judged_out=out.get("judged_out", []),
        log=out.get("log", []),
    )
