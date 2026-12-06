"""Payslip agent: extract <-> validate, the same pattern as Phase 1.

    START -> extract -> validate --adds up------------> END
                ^          |
                +--retry---+  (arithmetic errors fed back, max 3 attempts)
                           +--still wrong-------------> END  (needs_review)

The AI only reads and copies the slip. Whether the slip's numbers add up (payslip.validate_payslip)
and whether they match the offer (payslip.check_against_offer) is checked by code.
"""

import operator
from collections.abc import Callable
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from offerlens.agents.extraction import is_format_error
from offerlens.ingest import Document
from offerlens.payslip import validate_payslip
from offerlens.schemas import PayslipExtraction
from offerlens.validate import ValidationReport

PayslipFn = Callable[[list[BaseMessage]], PayslipExtraction]

SYSTEM_PROMPT = """You read Indian salary payslips and copy their figures into a form.

Rules:
- Copy every amount EXACTLY as written for THIS month. Never calculate anything.
- If the slip has month and year-to-date (YTD) columns, copy the MONTH column into the
  normal fields. From the YTD column copy only two things: income tax deducted so far ->
  income_tax_ytd, and the YTD of any bonus / arrears / one-time line -> one_time_earnings_ytd
  (even when that line shows "-" for this month).
- Map lines to fields: Basic -> basic; House Rent Allowance -> hra; Special / Flexi allowance ->
  special_allowance. Any other regular allowance (conveyance, LTA, medical...) goes in
  other_earnings (add them up only if there are several). Bonus, arrears, joining bonus or
  reimbursements paid this month go in one_time_earnings.
- Deductions: employee's own PF -> employee_pf; professional tax -> professional_tax;
  income tax / TDS -> income_tax. Anything else (canteen, insurance, loan, LWF, VPF...) goes
  in other_deductions, with each name in other_deduction_labels.
- Copy the slip's own totals: gross earnings, total deductions, net pay.
- Not shown on the slip -> null. Don't use 0 for "not shown".
- Don't copy personal details (name, PAN, bank account): they aren't needed."""


class PayslipState(TypedDict, total=False):
    document: Document
    payslip: PayslipExtraction | None
    report: ValidationReport | None
    format_error: str | None
    attempts: int
    max_attempts: int
    log: Annotated[list[str], operator.add]


class PayslipResult(BaseModel):
    payslip: PayslipExtraction | None
    report: ValidationReport
    attempts: int
    log: list[str]

    @property
    def needs_review(self) -> bool:
        return self.payslip is None or not self.report.ok


def default_payslip_fn() -> PayslipFn:
    from offerlens.llm import structured

    return structured(PayslipExtraction)


def build_messages(state: PayslipState) -> list[BaseMessage]:
    msgs: list[BaseMessage] = [SystemMessage(SYSTEM_PROMPT),
                               HumanMessage("Payslip:\n\n" + state["document"].numbered())]
    report, prev = state.get("report"), state.get("payslip")
    if report is not None and report.errors:
        previous = ("\n\nYour previous reading was:\n" + prev.model_dump_json(exclude_none=True)
                    if prev is not None else "")
        msgs.append(HumanMessage(
            "An automatic check found problems:\n- " + "\n- ".join(report.errors) + previous
            + "\n\nRe-read the payslip and return a corrected, complete form."))
    return msgs


def build_payslip_graph(payslip_fn: PayslipFn | None = None):
    fn = payslip_fn

    def extract(state: PayslipState) -> PayslipState:
        nonlocal fn
        if fn is None:
            fn = default_payslip_fn()
        attempt = state.get("attempts", 0) + 1
        try:
            slip = fn(build_messages(state))
        except Exception as e:
            if not is_format_error(e):
                raise
            return {"payslip": None, "format_error": str(e)[:300], "attempts": attempt,
                    "log": [f"Attempt {attempt}: output did not match the required format"]}
        return {"payslip": slip, "format_error": None, "attempts": attempt,
                "log": [f"Attempt {attempt}: read the payslip"]}

    def validate(state: PayslipState) -> PayslipState:
        if state.get("payslip") is None:
            report = ValidationReport(ok=False, errors=[
                f"Your answer didn't match the required form ({state.get('format_error')})."])
            return {"report": report, "log": ["Check failed: malformed output"]}
        report = validate_payslip(state["payslip"])
        msg = "Payslip adds up" if report.ok else "Check failed: " + " | ".join(report.errors)
        return {"report": report, "log": [msg]}

    def route(state: PayslipState) -> str:
        if state["report"].ok or state["attempts"] >= state.get("max_attempts", 3):
            return "done"
        return "retry"

    g = StateGraph(PayslipState)
    g.add_node("extract", extract)
    g.add_node("validate", validate)
    g.add_edge(START, "extract")
    g.add_edge("extract", "validate")
    g.add_conditional_edges("validate", route, {"retry": "extract", "done": END})
    return g.compile()


def read_payslip(doc: Document, payslip_fn: PayslipFn | None = None,
                 max_attempts: int = 3) -> PayslipResult:
    out = build_payslip_graph(payslip_fn).invoke(
        {"document": doc, "attempts": 0, "max_attempts": max_attempts, "log": []})
    return PayslipResult(payslip=out.get("payslip"), report=out["report"],
                         attempts=out["attempts"], log=out["log"])
