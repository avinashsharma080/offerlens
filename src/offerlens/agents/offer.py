"""Full offer analysis: two sub-agents run IN PARALLEL, then their results are merged.

              +--> extract_ctc     (Phase 1 graph: extract <-> validate) --+
    START ----+                                                          +--> merge --> END
              +--> review_clauses  (Phase 2 graph: analyze <-> cite-check) +

Each branch is its own compiled LangGraph, wrapped in a node (a "subgraph").
`merge` waits for BOTH branches, then adds deterministic missing-info checks.
"""

import operator
import re
from collections.abc import Callable
from typing import Annotated, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from offerlens.agents.clauses import ReviewFn, build_clause_graph
from offerlens.agents.extraction import ExtractFn, ExtractionResult, build_extraction_graph
from offerlens.ingest import Document
from offerlens.judge import JudgedOut, JudgeFn
from offerlens.schemas import Finding, OfferTerms

KIND_ORDER = {"red_flag": 0, "caution": 1, "missing_info": 2, "positive": 3}


class OfferState(TypedDict, total=False):
    document: Document
    ctc: ExtractionResult | None
    ctc_error: str | None
    findings: list[Finding]
    dropped: list[Finding]
    judged_out: list[JudgedOut]
    summary: str | None
    hr_questions: list[str]
    log: Annotated[list[str], operator.add]


class OfferAnalysis(BaseModel):
    ctc: ExtractionResult | None
    ctc_error: str | None = None
    findings: list[Finding]
    dropped: list[Finding]
    judged_out: list[JudgedOut] = []
    summary: str | None
    hr_questions: list[str] = []
    log: list[str]


def collect_hr_questions(ctc: ExtractionResult | None, findings: list[Finding]) -> list[str]:
    """One list to take to HR: problems in the letter's numbers first, then each finding's
    'ask HR' suggestion, most serious first. Positives need no question. Duplicates removed."""
    questions = list(ctc.report.hr_questions) if ctc else []
    for f in sorted(findings, key=lambda f: KIND_ORDER[f.kind]):
        if f.kind != "positive" and f.ask_hr:
            questions.append(f.ask_hr.strip())
    seen: set[str] = set()
    unique = []
    for q in questions:
        key = re.sub(r"\W+", " ", q.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(q)
    return unique


EQUITY_WORDS = re.compile(r"\b(esops?|rsus?|stock options?|equity|shares?)\b", re.IGNORECASE)
# Absence of a restriction is good news, never "missing information".
RESTRICTION_TOPICS = {"non_compete", "non_solicit", "service_bond", "joining_bonus_clawback"}


def reconcile_missing_info(
    findings: list[Finding], terms: OfferTerms | None, salary_verified: bool, doc: Document
) -> tuple[list[Finding], list[tuple[Finding, str]]]:
    """'Not stated' claims have no quote, so the citation critic can't check them. Check them
    against what the salary agent actually found in the letter instead. Plain code."""
    kept: list[Finding] = []
    removed: list[tuple[Finding, str]] = []
    for f in findings:
        reason = None
        if f.kind == "missing_info":
            if f.topic in RESTRICTION_TOPICS:
                reason = "no restriction is good news, not missing information"
            elif f.topic == "esop" and not EQUITY_WORDS.search(doc.text):
                reason = "the letter offers no stock, so there are no stock details to miss"
            elif f.topic == "salary_structure" and salary_verified:
                reason = "the salary breakup was found and verified"
            elif f.topic in ("working_hours", "overtime_on_call") and not EXTRA_HOURS.search(
                doc.text
            ):
                reason = "the letter asks for no extra hours, so there is no overtime gap"
            elif terms is not None:
                found = {
                    "leave": terms.annual_leave_days,
                    "notice_period": terms.notice_period_days,
                    "probation": terms.probation_months,
                }.get(f.topic)
                if found is not None:
                    reason = f"the letter does state it ({found})"
        if reason:
            removed.append((f, reason))
        else:
            kept.append(f)
    return kept, removed


EXTRA_HOURS = re.compile(
    r"on[- ]?call|over ?time|weekends?|saturdays?|sundays?|\bshifts?\b|24\s*[x×]\s*7|"
    r"\brot(a|ation)\b|extended hours|\b(4[1-9]|[5-9]\d)\s*(working\s*)?hours",
    re.IGNORECASE,
)
EXTRA_PAY = re.compile(
    r"compensat|\bpaid\b|\bpay\b|allowance|comp[- ]?off|time off in lieu|remunerat|"
    r"additional (salary|payment)",
    re.IGNORECASE,
)


def extra_hours_check(doc: Document, findings: list[Finding]) -> Finding | None:
    """If the letter asks for extra hours / weekends / on-call but nothing nearby says how
    that's compensated, flag it - unless the clause agent already covered overtime pay."""
    if any(f.topic == "overtime_on_call" for f in findings):
        return None
    lines = doc.lines
    for i, line in enumerate(lines):
        m = EXTRA_HOURS.search(line)
        if not m:
            continue
        nearby = " ".join(lines[max(0, i - 1): i + 2])
        if EXTRA_PAY.search(nearby):
            continue  # the letter says something about compensation here
        return Finding(
            kind="missing_info", topic="overtime_on_call",
            title="Pay for extra hours / on-call not stated",
            explanation=f'Line {i + 1} mentions "{line.strip()[:90]}", but the letter doesn\'t '
            "say whether extra hours, weekend or on-call work is paid or given time off.",
            ask_hr="Is overtime, weekend or on-call work compensated (extra pay, an allowance or "
            "comp-off)? How often is it expected?",
        )
    return None


def _missing_info_checks(ctc: ExtractionResult | None, findings: list[Finding]) -> list[Finding]:
    """Cheap, deterministic 'not stated' findings, unless the LLM already covered the topic."""
    if ctc is None:
        return []
    covered = {f.topic for f in findings}
    t = ctc.extraction.terms
    extra: list[Finding] = []
    if t.notice_period_days is None and "notice_period" not in covered:
        extra.append(Finding(
            kind="missing_info", topic="notice_period", title="Notice period not stated",
            explanation="You can't plan your next switch without knowing how long you must "
            "serve after resigning.",
            ask_hr="What is the notice period after confirmation, and can it be bought out?",
        ))
    if t.annual_leave_days is None and "leave" not in covered:
        extra.append(Finding(
            kind="missing_info", topic="leave", title="Leave entitlement not stated",
            explanation="The letter doesn't say how many paid leave days you get.",
            ask_hr="How many earned, casual and sick leave days per year? Do they carry over?",
        ))
    return extra


def build_offer_graph(extract_fn: ExtractFn | None = None, review_fn: ReviewFn | None = None,
                      judge_fn: JudgeFn | None | Literal["auto"] = "auto"):
    ctc_graph = build_extraction_graph(extract_fn)
    clause_graph = build_clause_graph(review_fn, judge_fn)

    def extract_ctc(state: OfferState, config: RunnableConfig) -> OfferState:
        out = ctc_graph.invoke(
            {"document": state["document"], "attempts": 0, "max_attempts": 3, "log": []}, config
        )
        log = ["[Salary] " + line for line in out.get("log", [])]
        ex = out.get("extraction")
        if ex is None:
            return {"ctc": None, "ctc_error": "The model never returned valid output.", "log": log}
        result = ExtractionResult(
            extraction=ex, ctc=ex.ctc.to_breakdown(), report=out["report"],
            attempts=out["attempts"], needs_review=not out["report"].ok, log=out["log"],
        )
        return {"ctc": result, "ctc_error": None, "log": log}

    def review_clauses(state: OfferState, config: RunnableConfig) -> OfferState:
        out = clause_graph.invoke(
            {"document": state["document"], "clause_attempts": 0, "max_clause_attempts": 2,
             "log": []},
            config,
        )
        return {
            "findings": out.get("findings", []),
            "dropped": out.get("dropped", []),
            "judged_out": out.get("judged_out", []),
            "summary": out.get("summary"),
            "log": ["[Clauses] " + line for line in out.get("log", [])],
        }

    def merge(state: OfferState) -> OfferState:
        ctc = state.get("ctc")
        findings, removed = reconcile_missing_info(
            list(state.get("findings", [])),
            ctc.extraction.terms if ctc else None,
            salary_verified=bool(ctc and ctc.report.ok),
            doc=state["document"],
        )
        findings += _missing_info_checks(ctc, findings)
        if extra := extra_hours_check(state["document"], findings):
            findings.append(extra)
        findings.sort(key=lambda f: KIND_ORDER[f.kind])
        log = ["Merged salary and clause results"]
        if removed:
            log.append(f"Removed {len(removed)} 'not stated' claim(s) the salary agent "
                       "contradicted: " + "; ".join(f"{f.title} ({why})" for f, why in removed))
        return {"findings": findings, "hr_questions": collect_hr_questions(ctc, findings),
                "log": log}

    g = StateGraph(OfferState)
    g.add_node("extract_ctc", extract_ctc)
    g.add_node("review_clauses", review_clauses)
    g.add_node("merge", merge)
    g.add_edge(START, "extract_ctc")  # two edges from START = parallel branches
    g.add_edge(START, "review_clauses")
    g.add_edge(["extract_ctc", "review_clauses"], "merge")  # waits for both
    g.add_edge("merge", END)
    return g.compile()


def analyze_offer(
    doc: Document,
    extract_fn: ExtractFn | None = None,
    review_fn: ReviewFn | None = None,
    on_step: Callable[[str], object] | None = None,
    judge_fn: JudgeFn | None | Literal["auto"] = "auto",
) -> OfferAnalysis:
    """Run the full graph. `on_step` gets live progress lines from inside both branches."""
    graph = build_offer_graph(extract_fn, review_fn, judge_fn)
    final: OfferState = {"log": []}
    prefixes = {"extract_ctc": "[Salary] ", "review_clauses": "[Clauses] "}
    for namespace, update in graph.stream(
        {"document": doc, "log": []}, stream_mode="updates", subgraphs=True
    ):
        for node, upd in update.items():
            if upd is None:
                continue
            if namespace:  # event from inside a branch: live progress only
                branch = namespace[0].split(":")[0]
                if on_step:
                    for line in upd.get("log", []):
                        on_step(prefixes.get(branch, "") + line)
                continue
            final["log"] = final["log"] + upd.get("log", [])
            final.update({k: v for k, v in upd.items() if k != "log"})
            if on_step and node == "merge":
                for line in upd.get("log", []):
                    on_step(line)
    return OfferAnalysis(
        ctc=final.get("ctc"),
        ctc_error=final.get("ctc_error"),
        findings=final.get("findings", []),
        dropped=final.get("dropped", []),
        judged_out=final.get("judged_out", []),
        summary=final.get("summary"),
        hr_questions=final.get("hr_questions", []),
        log=final["log"],
    )
