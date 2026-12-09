"""Phase 4: Q&A agent - the first TRUE agent in OfferLens.

In Phases 1-3 our code decided every step. Here the LLM decides: it reads the question,
picks which tools to call (and with which arguments), reads the results, and repeats until
it can answer. Our code only provides the tools, a step limit and a final check.

    START -> agent --wants tools--> tools --> agent --> ... --answer--> check --ok--> END
               |                                                         |
               +--too many steps--> stop --> END       figures not from a tool:
                                                       feedback --> agent (once)
                                                                 |
                                                 judge: does each sentence say what the
                                                 tools said? no/partly -> agent (once),
                                                 still wrong -> shown as checker notes

The tools are plain, tested Python (calculator, scoring), so every number the user sees
comes from code. The check enforces that: every rupee figure in the answer must appear in a
tool result or in the user's own words. Code can't check meaning ("better on every
dimension"), so an LLM judge (judge.py) then reads each sentence next to the tool results.

Memory: a checkpointer stores the conversation per thread_id, so follow-up questions
("and what about the other one?") work without resending the history.
"""

import json
import operator
import re
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from offerlens.agents.comparison import difference_sentences, money_values
from offerlens.agents.offer import OfferAnalysis
from offerlens.agents.payslip import PayslipResult
from offerlens.compare import DIMENSIONS, build_facts, score_offers, summarize
from offerlens.judge import JudgeFn, judge_statements, resolve_judge, split_statements
from offerlens.payslip import check_against_offer, estimate_from_payslip
from offerlens.tools.salary import PersonalInputs, compute_in_hand
from offerlens.tools.tax import compute_tax

ModelFn = Callable[[list[BaseMessage]], AIMessage]
MAX_TOOL_ROUNDS = 6
CHECKER = "grounding_check"  # name on our feedback messages, so the UI can hide them

SYSTEM_PROMPT = """You answer the user's questions about their job offers, using tools.

Tools give you everything about the offers that were analysed: salary, in-hand pay, tax,
terms, clauses (with quotes from the letter) and priority-based comparison, including
"what if" versions with changes.

Rules:
- Any number about pay, tax, CTC or scores must come from a tool. Never calculate,
  estimate or round into new figures yourself. For "what if" questions, call a what_if tool.
- Every rupee figure in your answer must appear in a tool result (or the user's message).
- To compare money between offers, quote the comparison sentences the tools return.
- Priorities for what_if_compare: set ONLY the ones the user expressed (e.g. "mostly care
  about leaving easily" -> exit_freedom 5). Leave all others out so they stay at the neutral
  default (3); never invent strong or weak weights. In your answer, say which priorities
  you used.
- When saying which offer is better on what, repeat the tool's "summary" text. Don't
  generalise beyond it (e.g. never say "better on every dimension" unless the summary does).
- If the user names an offer loosely ("the Quill one"), call list_offers to get exact names.
- Questions about their payslip, salary slip, tax deducted (TDS) or "is my tax on track":
  call payslip_check. After appraisals, or if no offer matches the employer, use
  compare_with="current salary" (and their current CTC if they gave it). Otherwise leave
  compare_with at its default. Only report checks the tool actually returned.
- If no offers are loaded, or a tool can't answer, say so plainly. Don't guess.
- General questions (what is gratuity, old vs new regime...) can be answered without tools,
  but keep figures out unless a tool gave them.
- Tax and pay figures are estimates; say so when it matters. You don't make the decision
  for the user - explain the trade-offs.
- Be concise: a few sentences or a short list."""


class QAState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    rounds: int          # tool rounds in the current turn
    retried: bool        # grounding feedback already given this turn
    unverified: list[str]  # figures still not traceable to a tool after the retry
    judge_retried: bool  # judge feedback already given this turn
    checker_notes: list[str]  # statements the judge still disputes after the retry
    log: Annotated[list[str], operator.add]


# ---------------------------------------------------------------- tools (pure code)

TERM_FIELDS = {
    "notice_period_days", "probation_months", "joining_bonus_clawback_months",
    "service_bond_months", "service_bond_amount", "non_compete_months",
    "annual_leave_days", "work_mode",
}


def _r(x: float | None) -> int | None:
    return None if x is None else round(x)


def make_tools(offers: dict[str, OfferAnalysis], personal: PersonalInputs,
               payslips: dict[str, PayslipResult] | None = None) -> list[BaseTool]:
    """Tools over the user's analysed offers and read payslips. Closures, so each session
    gets its own data."""
    payslips = {n: p for n, p in (payslips or {}).items() if p.payslip is not None}

    def find(name: str) -> tuple[str, OfferAnalysis]:
        if name in offers:
            return name, offers[name]
        low = name.lower().strip()
        hits = [n for n in offers if low and (low in n.lower() or n.lower().split()[0] in low)]
        if len(hits) == 1:
            return hits[0], offers[hits[0]]
        raise ValueError(
            f"No single offer matches '{name}'. Loaded offers: {list(offers) or 'none'}."
        )

    def with_salary() -> dict[str, OfferAnalysis]:
        return {n: a for n, a in offers.items() if a.ctc is not None}

    @tool
    def list_offers() -> str:
        """List the analysed offers with their key numbers, red-flag counts, and ready-made
        money comparison sentences between them."""
        if not offers:
            return ("No offers have been analysed yet. Ask the user to analyse letters first."
                    + (f" Saved payslips: {list(payslips)}." if payslips else ""))
        rows, facts = [], []
        for name, a in offers.items():
            if a.ctc is None:
                rows.append({"name": name, "salary": "extraction failed"})
                continue
            f = build_facts(name, a, personal)
            facts.append(f)
            rows.append({
                "name": name,
                "stated_ctc": _r(f.stated_ctc),
                "guaranteed_monthly_in_hand_if_no_bonus": _r(f.monthly_in_hand_no_bonus),
                "monthly_in_hand_year1": _r(f.monthly_in_hand_year1),
                "first_year_take_home": _r(f.first_year_take_home),
                "red_flags": len(f.red_flags), "cautions": len(f.cautions),
            })
        out: dict[str, Any] = {"offers": rows}
        if payslips:
            out["saved_payslips"] = list(payslips)
        if len(facts) > 1:
            out["money_comparisons"] = difference_sentences(facts)
        return json.dumps(out, ensure_ascii=False)

    @tool
    def offer_details(offer: str) -> str:
        """Everything about one offer: salary breakdown (annual), in-hand pay, terms (notice,
        bond, clawback, non-compete, leave, work mode...), clause findings with quotes from
        the letter, and questions to ask HR."""
        name, a = find(offer)
        out: dict[str, Any] = {"name": name}
        if a.ctc is not None:
            ctc = a.ctc.ctc
            pay = compute_in_hand(ctc, personal)
            out["salary_annual"] = {k: _r(v) for k, v in ctc.model_dump().items()
                                    if isinstance(v, (int, float)) and v}
            out["in_hand"] = {
                "monthly_year1": pay.monthly_in_hand, "monthly_from_year2": pay.monthly_in_hand_year2,
                "monthly_if_no_bonus": pay.monthly_in_hand_no_bonus,
                "tax_year1": pay.annual_tax_total, "regime": pay.regime,
                "bonus_tax_note": pay.bonus_tax_note,
            }
            out["terms"] = a.ctc.extraction.terms.model_dump(exclude_none=True)
        out["clauses"] = [
            {"kind": f.kind, "title": f.title, "explanation": f.explanation,
             "quote": f.quote, "line": f.line}
            for f in a.findings
        ]
        out["questions_for_hr"] = a.hr_questions
        return json.dumps(out, ensure_ascii=False)

    @tool
    def what_if_pay(
        offer: str,
        extra_fixed_pay_per_year: float = 0,
        variable_payout_percent: float | None = None,
        joining_bonus: float | None = None,
        monthly_rent: float | None = None,
        regime: Literal["auto", "old", "new"] = "auto",
    ) -> str:
        """Recalculate in-hand pay and income tax for one offer, before and after changes.
        extra_fixed_pay_per_year: e.g. a negotiated raise of 100000 added to fixed pay.
        variable_payout_percent: expected bonus payout as % of target, 0-150 (above 100
        with a strong rating). joining_bonus: a different
        joining bonus amount. monthly_rent: rent paid (affects HRA in the old regime).
        regime: force old/new tax regime or pick the cheaper one (auto)."""
        name, a = find(offer)
        if a.ctc is None:
            return f"'{name}' has no verified salary data."
        base_ctc = a.ctc.ctc
        changed_ctc = base_ctc.model_copy(update={
            "special_allowance": base_ctc.special_allowance + extra_fixed_pay_per_year,
            **({"joining_bonus": joining_bonus} if joining_bonus is not None else {}),
        })
        changed_personal = personal.model_copy(update={
            **({"variable_payout_pct": variable_payout_percent / 100}
               if variable_payout_percent is not None else {}),
            **({"monthly_rent": monthly_rent} if monthly_rent is not None else {}),
        })
        chosen = None if regime == "auto" else regime

        def summary(ctc, p):
            r = compute_in_hand(ctc, p, regime=chosen)
            return {"regime": r.regime, "monthly_in_hand_year1": r.monthly_in_hand,
                    "monthly_in_hand_from_year2": r.monthly_in_hand_year2,
                    "monthly_in_hand_if_no_bonus": r.monthly_in_hand_no_bonus,
                    "tax_year1": r.annual_tax_total,
                    "first_year_take_home": r.first_year_take_home}

        before, after = summary(base_ctc, personal), summary(changed_ctc, changed_personal)
        change = {k: round(after[k] - before[k]) for k in before if k != "regime"}
        return json.dumps({"offer": name, "before": before, "after": after,
                           "change": change}, ensure_ascii=False)

    @tool
    def what_if_compare(
        priorities: dict[str, int] | None = None,
        term_changes: dict[str, dict[str, Any]] | None = None,
    ) -> str:
        """Score the offers against the user's priorities, optionally after changing terms
        of an offer (e.g. a negotiated shorter notice period). priorities: 0-5 per dimension,
        dimensions = guaranteed_pay, total_first_year, upside, flexibility, exit_freedom,
        low_risk, leave (missing ones default to 3). term_changes: offer name ->
        {term: new value}, terms = notice_period_days, probation_months,
        joining_bonus_clawback_months, service_bond_months, service_bond_amount,
        non_compete_months, annual_leave_days, work_mode (office/hybrid/remote).
        Returns the ranking and a summary before and after the changes."""
        usable = with_salary()
        if len(usable) < 2:
            return "Need at least two analysed offers with salary data to compare."
        facts = [build_facts(n, a, personal) for n, a in usable.items()]
        changed = list(facts)
        for offer_name, changes in (term_changes or {}).items():
            name, _ = find(offer_name)
            bad = set(changes) - TERM_FIELDS
            if bad:
                raise ValueError(f"Unknown terms {sorted(bad)}. Allowed: {sorted(TERM_FIELDS)}")
            if changes.get("service_bond_months") in (0, None) and "service_bond_months" in changes:
                changes = {**changes, "service_bond_amount": None}  # no bond -> no recovery
            if changes.get("joining_bonus_clawback_months") == 0:
                changes = {**changes, "joining_bonus_clawback_months": None}
            changed = [f.model_copy(update=changes) if f.name == name else f for f in changed]

        def ranking(fs):
            s = score_offers(fs, priorities)
            return {"ranking": [{"offer": x.name, "score": x.total} for x in s.ranking],
                    "summary": summarize(s)}

        out = {"priorities_used": score_offers(facts, priorities).weights,
               "dimensions": {k: v[0] for k, v in DIMENSIONS.items()},
               "current": ranking(facts)}
        if term_changes:
            out["after_changes"] = ranking(changed)
            out["changes_applied"] = term_changes
        return json.dumps(out, ensure_ascii=False)

    @tool
    def income_tax(annual_income: float) -> str:
        """Income tax on a salary income under the old and new regime (standard deduction
        only, no other deductions)."""
        out = {}
        for regime in ("new", "old"):
            t = compute_tax(annual_income, regime)
            out[regime] = {"taxable_income": t.taxable_income, "total_tax": t.total_tax,
                           "effective_rate_percent": round(100 * t.effective_rate, 1)}
        return json.dumps(out)

    @tool
    def payslip_check(payslip: str = "", compare_with: str = "auto",
                      current_ctc: float | None = None) -> str:
        """Check one of the user's saved payslips: its figures, whether each line matches the
        expected salary, whether income tax (TDS) is on track for the whole year, and
        questions for HR / payroll.
        payslip: name of a saved payslip (empty = the most recent one).
        compare_with: "auto" (default: the analysed offer from the payslip's employer if there
        is one, otherwise the current salary), an offer name, or "current salary" to rebuild
        today's salary from the payslip itself (use after appraisals: the offer is outdated).
        current_ctc: the user's current annual CTC, if they said it (lets the bonus target
        count towards the year's tax)."""
        if not payslips:
            return "No payslips have been read yet. Ask the user to use the Check payslip tab."
        if payslip:
            low = payslip.lower().strip()
            hits = [n for n in payslips if low in n.lower()] or (
                [payslip] if payslip in payslips else [])
            if len(hits) != 1:
                raise ValueError(f"No single payslip matches '{payslip}'. Saved: {list(payslips)}")
            name = hits[0]
        else:
            name = list(payslips)[-1]
        res = payslips[name]
        p = res.payslip
        out: dict[str, Any] = {
            "payslip": name,
            "verified": res.report.ok,  # the slip's own numbers add up
            "figures": {k: _r(v) if isinstance(v, float) else v
                        for k, v in p.model_dump(exclude_none=True).items()},
        }
        mode = compare_with.strip().lower()
        if mode in ("", "auto"):
            company = (p.company_name or "").lower()
            same = [n for n, a in with_salary().items()
                    if company and n.split()[0].lower() in company]
            compare_with = same[0] if len(same) == 1 else "current salary"
            mode = compare_with.lower()
        if mode in ("current salary", "current", "me"):
            out["compared_with"] = "current salary (rebuilt from this payslip)"
            est = estimate_from_payslip(p, current_ctc)
            out["rebuilt_salary_per_year"] = {
                "fixed_pay": _r(est.fixed_annual), "employer_pf": _r(est.employer_pf),
                "gratuity": _r(est.gratuity),
                "estimated_ctc_without_bonus": _r(est.estimated_without_bonus),
                "stated_ctc": _r(est.stated_ctc), "likely_bonus_target": _r(est.remainder),
            }
            out["assumptions"] = est.assumptions
            check = check_against_offer(p, est.ctc, personal)
            skip = {"Basic", "HRA", "Special allowance"}  # rebuilt from this slip: always equal
            out["not_checked"] = (
                "Basic, HRA and special allowance can't be checked in this mode: the expected "
                "salary is rebuilt from this payslip. Compare with the offer to check them.")
        else:
            offer_name, a = find(compare_with)
            if a.ctc is None:
                return f"'{offer_name}' has no verified salary data to compare with."
            out["compared_with"] = f"offer: {offer_name}"
            check = check_against_offer(p, a.ctc.ctc, personal)
            skip = set()
        out["lines"] = [
            {"item": ln.item, "expected": _r(ln.expected), "on_payslip": _r(ln.actual),
             "status": ln.status, "note": ln.note}
            for ln in check.lines if ln.item not in skip
        ]
        out["problems"] = len([ln for ln in check.problems if ln.item not in skip])
        out["questions_for_hr"] = check.hr_questions
        return json.dumps(out, ensure_ascii=False)

    return [list_offers, offer_details, what_if_pay, what_if_compare, income_tax, payslip_check]


# ---------------------------------------------------------------- grounding check

ANY_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[int]:
    """Every number in a tool result or user message (any format), as whole rupees.
    Lakh shorthand in the USER's words ("2 lakh", "1.5L") is converted too."""
    nums = set()
    for raw in ANY_NUMBER.findall(text):
        try:
            nums.add(round(float(raw.replace(",", ""))))
        except ValueError:
            continue
    nums |= {round(v) for _raw, v, _tol in money_values(text)}
    return nums


def ungrounded_figures(answer: str, sources: list[str]) -> list[str]:
    allowed: set[int] = set()
    for s in sources:
        allowed |= numbers_in(s)
    return [raw for raw, v, tol in money_values(answer)
            if not any(abs(v - a) <= max(tol, 1) for a in allowed)]


def turn_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Messages since the user's latest (non-checker) question."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, HumanMessage) and m.name != CHECKER:
            return messages[i:]
    return messages


# ---------------------------------------------------------------- graph

def build_qa_graph(tools: list[BaseTool], model_fn: ModelFn | None = None, checkpointer=None,
                   judge_fn: JudgeFn | None | Literal["auto"] = "auto"):
    """judge_fn="auto": the answer judge runs only with the real model (tests pass a fake
    model and either no judge or a fake one)."""
    fn = model_fn
    judge = resolve_judge(judge_fn, real_model=model_fn is None)

    def agent(state: QAState) -> QAState:
        nonlocal fn
        if fn is None:
            from offerlens.llm import get_llm
            fn = get_llm().bind_tools(tools).invoke
        reply = fn([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        calls = [c["name"] for c in getattr(reply, "tool_calls", []) or []]
        return {"messages": [reply],
                "log": [f"Agent: calls {calls}" if calls else "Agent: answered"]}

    def route_agent(state: QAState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools" if state.get("rounds", 0) < MAX_TOOL_ROUNDS else "stop"
        return "check"

    tool_node = ToolNode(tools, handle_tool_errors=True)  # errors go back to the agent

    def tools_step(state: QAState, config) -> QAState:
        out = tool_node.invoke(state, config)
        return {**out, "rounds": state.get("rounds", 0) + 1,
                "log": [f"Tools: {m.name} -> {'error' if m.status == 'error' else 'ok'}"
                        for m in out["messages"] if isinstance(m, ToolMessage)]}

    def stop(state: QAState) -> QAState:
        return {"messages": [AIMessage(
            "Sorry, I needed too many steps to answer that. Try asking one thing at a time.")],
            "log": [f"Stopped after {MAX_TOOL_ROUNDS} tool rounds"]}

    def check(state: QAState) -> QAState:
        turn = turn_messages(state["messages"])
        answer = turn[-1].content if isinstance(turn[-1].content, str) else str(turn[-1].content)
        # Tool results and the user's words count as sources - NOT our own feedback messages,
        # which quote the bad figures and would otherwise make them look legitimate.
        sources = [m.content for m in turn
                   if isinstance(m, (ToolMessage, HumanMessage)) and isinstance(m.content, str)
                   and m.name != CHECKER]
        bad = ungrounded_figures(answer, sources)
        if not bad:
            return {"unverified": [], "log": ["Grounding check passed"]}
        if state.get("retried"):
            return {"unverified": bad, "log": [f"Grounding check failed again: {bad}"]}
        return {
            "retried": True,
            "messages": [HumanMessage(
                f"Automatic check: these figures in your answer don't appear in any tool "
                f"result: {bad}. Call the right tool to get them, or remove them. Then answer "
                "again.", name=CHECKER)],
            "log": [f"Grounding check failed: {bad} - asking the agent to fix it"],
        }

    def route_check(state: QAState) -> str:
        last = state["messages"][-1]
        return "agent" if isinstance(last, HumanMessage) and last.name == CHECKER else "judge"

    def judge_step(state: QAState) -> QAState:
        turn = turn_messages(state["messages"])
        tool_results = [m.content for m in turn
                        if isinstance(m, ToolMessage) and isinstance(m.content, str)]
        if judge is None or not tool_results:  # off, or a general answer with no tool facts
            return {"checker_notes": []}
        answer = turn[-1].content if isinstance(turn[-1].content, str) else str(turn[-1].content)
        evidence = f"USER ASKED: {turn[0].content}\n\nTOOL RESULTS:\n" + "\n".join(tool_results)
        checks = judge_statements(split_statements(answer), evidence, judge)
        if checks is None:
            return {"checker_notes": [], "log": ["Judge unavailable; answer kept as is"]}
        bad = [c for c in checks if c.verdict in ("no", "partly")]
        if not bad:
            return {"checker_notes": [], "log": [f"Judge: {len(checks)} statement(s) supported"]}
        notes = [f'"{c.text}" - {c.reason}' for c in bad]
        if state.get("judge_retried"):
            return {"checker_notes": notes, "log": [f"Judge still disputes {len(bad)} statement(s)"]}
        return {
            "judge_retried": True,
            "messages": [HumanMessage(
                "Automatic check: a reviewer compared your answer with the tool results and "
                "found statements that aren't supported or go too far:\n- " + "\n- ".join(notes)
                + "\nRewrite the answer so every statement matches the tool results exactly. "
                "Don't generalise.", name=CHECKER)],
            "log": [f"Judge disputes {len(bad)} statement(s) - asking the agent to fix them"],
        }

    def route_judge(state: QAState) -> str:
        last = state["messages"][-1]
        return "agent" if isinstance(last, HumanMessage) and last.name == CHECKER else "done"

    g = StateGraph(QAState)
    g.add_node("agent", agent)
    g.add_node("tools", tools_step)
    g.add_node("stop", stop)
    g.add_node("check", check)
    g.add_node("judge", judge_step)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_agent, {"tools": "tools", "stop": "stop",
                                                   "check": "check"})
    g.add_edge("tools", "agent")
    g.add_edge("stop", END)
    g.add_conditional_edges("check", route_check, {"agent": "agent", "judge": "judge"})
    g.add_conditional_edges("judge", route_judge, {"agent": "agent", "done": END})
    return g.compile(checkpointer=checkpointer or InMemorySaver())


class QAAnswer(TypedDict):
    answer: str
    tools_used: list[str]   # e.g. ["what_if_pay(offer='QuillPay', ...)"]
    unverified: list[str]   # figures the check couldn't trace to a tool
    checker_notes: list[str]  # statements the judge still disputes
    log: list[str]


def ask(graph, question: str, thread_id: str) -> QAAnswer:
    """One user turn. The checkpointer remembers earlier turns of this thread."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}
    earlier = len(graph.get_state(config).values.get("log", []))  # log is kept across turns
    out = graph.invoke(
        {"messages": [HumanMessage(question)], "rounds": 0, "retried": False,
         "unverified": [], "judge_retried": False, "checker_notes": [], "log": []},
        config,
    )
    turn = turn_messages(out["messages"])
    tools_used = []
    for m in turn:
        for c in getattr(m, "tool_calls", None) or []:
            args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
            tools_used.append(f"{c['name']}({args})")
    final = turn[-1].content
    return {"answer": final if isinstance(final, str) else str(final),
            "tools_used": tools_used, "unverified": out.get("unverified", []),
            "checker_notes": out.get("checker_notes", []),
            "log": out.get("log", [])[earlier:]}
