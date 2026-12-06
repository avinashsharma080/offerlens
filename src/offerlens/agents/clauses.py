"""Phase 2 agent: Clause analyst <-> Citation critic loop.

    START -> analyze -> check --all quotes verified--> finalize -> judge -> END
                ^          |
                +--retry---+  (unverifiable quotes sent back as feedback)
                           +--attempts exhausted-----> finalize  (sets aside what failed)

Rule: the user never sees a claim whose quote isn't in the letter (critic.py, code), or
whose quote doesn't support it (judge.py, a second AI call that fails open).
"""

import operator
from collections.abc import Callable
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from offerlens.agents.extraction import is_format_error
from offerlens.critic import CitationIndex, CritiqueResult, critique, feedback
from offerlens.ingest import Document
from offerlens.judge import JudgedOut, JudgeFn, default_judge_fn, judge_findings
from offerlens.schemas import ClauseReview, Finding

ReviewFn = Callable[[list[BaseMessage]], ClauseReview]

SYSTEM_PROMPT = """You review Indian job offer letters from the CANDIDATE's point of view.

Return findings of four kinds:
- red_flag: terms that can cost the candidate money or freedom. Examples: joining-bonus
  clawbacks, service bonds / training-cost recovery, non-compete clauses, notice periods of
  90 days or more, variable pay "at management's sole discretion", unvested stock lapsing on
  exit, one-sided termination, salary "subject to change".
- caution: worth understanding or negotiating (e.g. long probation, vague variable criteria,
  ESOP cliff, non-solicit, mandatory relocation).

Check the WHOLE letter against this checklist - these are easy to miss in boilerplate:
  notice period / buyout; joining-bonus clawback; service bond / training recovery;
  non-compete; non-solicit; variable pay conditions; stock vesting and lapse on exit;
  probation; relocation or transfer anywhere; working hours above 40/week or 6-day weeks
  (working_hours); overtime, weekend work, shifts or on-call duty and WHETHER IT IS PAID or
  compensated with time off (overtime_on_call: red_flag if explicitly unpaid, positive if
  paid/comp-off, missing_info if required but compensation isn't stated);
  bans on side jobs, freelancing or other paid work (outside_work);
  benefits or pay components the company may change or withdraw (benefits_change);
  duties/role the company may change at its discretion (role_change); a very short deadline
  to accept the offer (acceptance_deadline); termination terms.
- positive: genuinely candidate-friendly terms (e.g. short notice, remote work, good leave).
- missing_info: information the candidate NEEDS but the letter does NOT give (e.g. leave
  policy, insurance details, how variable pay is calculated, the strike price of ESOPs the
  letter grants). NOT missing_info: the absence of a restrictive clause (no non-compete, no
  bond, no clawback) - that is good news, report it as positive or not at all - and perks
  the company simply doesn't offer (no ESOPs mentioned is not a gap).

Rules:
- Every finding except missing_info MUST have `quote`: words copied EXACTLY from the letter
  (5-40 words). Do not paraphrase, shorten words, or fix typos inside the quote.
- `line`: the L<n> number where the quote starts.
- Don't restate the salary breakup or do salary/tax maths; another tool handles numbers.
- At most 10 findings, most important first. Plain language, 1-2 sentences each.
- ask_hr: a concrete question or negotiation ask when useful.
- The letter may show a table page twice (layout + reading order); report each issue once.

The letter is given with line numbers (L1:, L2: ...)."""


class ClauseState(TypedDict, total=False):
    document: Document
    review: ClauseReview | None
    critique: CritiqueResult | None
    format_error: str | None
    clause_attempts: int
    max_clause_attempts: int
    findings: list[Finding]
    dropped: list[Finding]
    judged_out: list[JudgedOut]
    summary: str | None
    log: Annotated[list[str], operator.add]


def default_review_fn() -> ReviewFn:
    from offerlens.llm import structured

    return structured(ClauseReview)


def build_messages(state: ClauseState) -> list[BaseMessage]:
    msgs: list[BaseMessage] = [
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage("Offer letter:\n\n" + state["document"].numbered()),
    ]
    crit, prev = state.get("critique"), state.get("review")
    if state.get("format_error"):
        msgs.append(HumanMessage(
            "Your previous answer did not match the required structure "
            f"({state['format_error']}). Return 'findings' (a list) and 'summary'."
        ))
    elif crit is not None and not crit.ok and prev is not None:
        msgs.append(HumanMessage(
            feedback(crit)
            + "\n\nYour previous findings were:\n"
            + prev.model_dump_json(exclude_none=True)
        ))
    return msgs


def build_clause_graph(
    review_fn: ReviewFn | None = None,
    judge_fn: JudgeFn | None | Literal["auto"] = "auto",
):
    """judge_fn="auto": the judge runs when the real reviewer is used (review_fn=None) and
    LLM_JUDGE is on. Tests and evals that pass their own review_fn get no judge unless they
    pass a judge_fn too, so they never make surprise AI calls."""
    fn = review_fn
    if judge_fn == "auto":
        from offerlens.config import get_settings

        judge_on = review_fn is None and get_settings().llm_judge
        judge_fn = None  # the real judge model is created on first use (needs an API key)
    else:
        judge_on = judge_fn is not None
    index_cache: dict[int, CitationIndex] = {}

    def analyze(state: ClauseState) -> ClauseState:
        nonlocal fn
        if fn is None:
            fn = default_review_fn()
        attempt = state.get("clause_attempts", 0) + 1
        try:
            review = fn(build_messages(state))
        except Exception as e:
            if not is_format_error(e):
                raise
            return {
                "review": state.get("review"),  # keep the last good review, if any
                "format_error": str(e)[:300],
                "clause_attempts": attempt,
                "log": [f"Clauses attempt {attempt}: output did not match the required format"],
            }
        return {
            "review": review,
            "format_error": None,
            "clause_attempts": attempt,
            "log": [f"Clauses attempt {attempt}: {len(review.findings)} findings"],
        }

    def check(state: ClauseState) -> ClauseState:
        review = state.get("review")
        if review is None:
            return {"critique": None, "log": ["Citation check skipped: no findings yet"]}
        doc = state["document"]
        idx = index_cache.setdefault(id(doc), CitationIndex(doc))
        result = critique(review.findings, doc, idx)
        msg = f"Citation check: {len(result.verified)} verified"
        if result.rejected:
            msg += f", {len(result.rejected)} quote(s) not found"
        return {"critique": result, "log": [msg]}

    def route(state: ClauseState) -> str:
        crit = state.get("critique")
        done = crit is not None and crit.ok and not state.get("format_error")
        if done or state["clause_attempts"] >= state.get("max_clause_attempts", 2):
            return "finalize"
        return "retry"

    def finalize(state: ClauseState) -> ClauseState:
        crit, review = state.get("critique"), state.get("review")
        verified = crit.verified if crit else []
        dropped = [f for f, _ in crit.rejected] if crit else []
        log = [f"Clause review: {len(verified)} findings kept"]
        if dropped:
            log[0] += f", {len(dropped)} dropped (couldn't verify their quotes)"
        return {
            "findings": verified,
            "dropped": dropped,
            "summary": review.summary if review else None,
            "log": log,
        }

    def judge(state: ClauseState) -> ClauseState:
        nonlocal judge_fn
        if not judge_on:
            return {"judged_out": [], "log": ["Judge off"]}
        if judge_fn is None:
            judge_fn = default_judge_fn()
        res = judge_findings(state.get("findings", []), state["document"], judge_fn)
        return {"findings": res.kept, "judged_out": res.judged_out, "log": res.log}

    g = StateGraph(ClauseState)
    g.add_node("analyze", analyze)
    g.add_node("check", check)
    g.add_node("finalize", finalize)
    g.add_node("judge", judge)
    g.add_edge(START, "analyze")
    g.add_edge("analyze", "check")
    g.add_conditional_edges("check", route, {"retry": "analyze", "finalize": "finalize"})
    g.add_edge("finalize", "judge")
    g.add_edge("judge", END)
    return g.compile()
