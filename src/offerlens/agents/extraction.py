"""Phase 1 agent: Extractor <-> Validator loop.

    START -> extract -> validate --ok--------------------> END
                ^           |
                +--retry----+   (validator errors fed back as feedback)
                            +--attempts exhausted--------> END  (needs_review=True)

The LLM only reads and copies. All checking and math is code (validate.py, schemas.py).
"""

import operator
from collections.abc import Callable, Iterator
from typing import Annotated, TypedDict

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from offerlens.ingest import Document
from offerlens.schemas import OfferExtraction
from offerlens.tools.salary import CTCBreakdown
from offerlens.validate import ValidationReport, validate_extraction

ExtractFn = Callable[[list[BaseMessage]], OfferExtraction]

SYSTEM_PROMPT = """You extract structured data from Indian job offer letters.

Rules:
- Copy every amount EXACTLY as written in the letter. Do not add, multiply, divide,
  annualise or otherwise compute anything. Set ctc.amounts_period to say whether the
  salary-breakup table is monthly or annual.
- Convert only units: "18 LPA" / "18 lakh" = 1800000, "1.5L" = 150000. Rupees, plain numbers.
- If something is not mentioned, use null. Never guess and never use 0 for "not mentioned".
- Put each component in the matching field. Allowances that are not HRA or special/flexi
  allowance go in other_allowances (sum them only if the letter lists several).
- Non-compete (can't join competitors) and non-solicit (can't poach staff/clients) are different.
- CTC tables often have subtotals (e.g. "Total Cash (A)", "Other Benefits (B)", "Gross")
  and a grand total "CTC" (e.g. A + B). stated_ctc_annual is the grand total.
- If the table has both monthly and annual columns, copy the annual column into the main
  fields AND the monthly column into ctc.monthly_column (used to cross-check the letter).
- Some companies list the EMPLOYEE's own PF as a CTC line (besides employer PF). Put it in
  ctc.employee_pf_in_ctc only if it is one of the lines that make up the CTC total.
- PDF pages with a table appear twice: first laid out by position (table columns separated
  by " | ": use this for table numbers), then in reading order (use this for paragraphs).
  Don't count anything twice because of this.
- Scanned letters: the text came from OCR, so a digit may be misread or a table may still be
  jumbled. Match labels to numbers using rules stated in the letter (e.g. "HRA 40% of basic").
- Read the WHOLE letter, not just the salary table. Terms are often in later sections:
  stock options / ESOPs / RSUs (number of units, vesting years, cliff), bonds or training
  agreements, notice, probation, leave, clawbacks.
- work_mode: if it changes over time (e.g. "office for 3 months, then remote"), use the
  long-term arrangement and mention the initial period in notes.
- notes: at most 3 short notes about anything ambiguous or unusual.

The letter is given with line numbers (L1:, L2: ...) for reference."""


class ExtractionState(TypedDict, total=False):
    document: Document
    extraction: OfferExtraction | None
    format_error: str | None
    report: ValidationReport | None
    attempts: int
    max_attempts: int
    log: Annotated[list[str], operator.add]  # appended to by each node


class ExtractionResult(BaseModel):
    extraction: OfferExtraction
    ctc: CTCBreakdown
    report: ValidationReport
    attempts: int
    needs_review: bool
    log: list[str]


def default_extract_fn() -> ExtractFn:
    from offerlens.llm import structured  # imported lazily so tests never need an LLM

    return structured(OfferExtraction)


class ExtractionFailed(RuntimeError):
    """The model never produced output in the required format."""


def is_format_error(e: Exception) -> bool:
    """Malformed model output (retryable) vs. real failures like auth/network (not retryable)."""
    if isinstance(e, (ValidationError, OutputParserException)):
        return True
    # Provider rejected malformed output: Groq 400 "tool_use_failed" (bad tool call) or
    # "output_parse_failed" (the model wrote its reasoning instead of the JSON answer)
    msg = str(e).lower()
    return getattr(e, "status_code", None) == 400 and (
        "tool" in msg or "output_parse_failed" in msg or "parsing failed" in msg)


def build_messages(state: ExtractionState) -> list[BaseMessage]:
    msgs: list[BaseMessage] = [
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage("Offer letter:\n\n" + state["document"].numbered()),
    ]
    prev, report = state.get("extraction"), state.get("report")
    if report is not None and report.errors:
        # Feedback goes in ONE user message. (Replaying the previous answer as an assistant
        # text message made the model answer in plain text instead of the structured format.)
        previous = (
            "\n\nYour previous extraction was:\n" + prev.model_dump_json(exclude_none=True)
            if prev is not None
            else ""
        )
        msgs.append(
            HumanMessage(
                "An automatic check found problems with your previous extraction:\n- "
                + "\n- ".join(report.errors)
                + previous
                + "\n\nRe-read the letter and return a corrected, complete extraction in the "
                "required structured format."
            )
        )
    return msgs


def build_extraction_graph(extract_fn: ExtractFn | None = None):
    fn = extract_fn  # resolved on first use, so building the graph needs no API key

    def extract(state: ExtractionState) -> ExtractionState:
        nonlocal fn
        if fn is None:
            fn = default_extract_fn()
        attempt = state.get("attempts", 0) + 1
        try:
            result = fn(build_messages(state))
        except Exception as e:
            if not is_format_error(e):
                raise
            return {
                "extraction": None,
                "format_error": str(e)[:300],
                "attempts": attempt,
                "log": [f"Attempt {attempt}: output did not match the required format"],
            }
        return {
            "extraction": result,
            "format_error": None,
            "attempts": attempt,
            "log": [f"Attempt {attempt}: extracted"],
        }

    def validate(state: ExtractionState) -> ExtractionState:
        if state.get("extraction") is None:
            msg = (
                "Your previous answer did not match the required JSON structure "
                f"({state.get('format_error')}). Return exactly two top-level objects, "
                "'ctc' (salary amounts) and 'terms' (all other offer terms), plus 'notes'."
            )
            report = ValidationReport(ok=False, errors=[msg])
            return {"report": report, "log": ["Validation failed: malformed output"]}
        report = validate_extraction(state["extraction"])
        if report.ok:
            msg = "Validation passed"
        else:
            msg = "Validation failed: " + " | ".join(report.errors)
        return {"report": report, "log": [msg]}

    def route(state: ExtractionState) -> str:
        if state["report"].ok:
            return "done"
        if state["attempts"] >= state.get("max_attempts", 3):
            return "give_up"
        return "retry"

    g = StateGraph(ExtractionState)
    g.add_node("extract", extract)
    g.add_node("validate", validate)
    g.add_edge(START, "extract")
    g.add_edge("extract", "validate")
    g.add_conditional_edges("validate", route, {"retry": "extract", "done": END, "give_up": END})
    return g.compile()


def stream_extraction(
    doc: Document, max_attempts: int = 3, extract_fn: ExtractFn | None = None
) -> Iterator[tuple[str, ExtractionState]]:
    """Yield (node_name, state_update) as the graph runs - handy for live UI progress."""
    graph = build_extraction_graph(extract_fn)
    init: ExtractionState = {"document": doc, "attempts": 0, "max_attempts": max_attempts, "log": []}
    for update in graph.stream(init, stream_mode="updates"):
        yield from update.items()


def run_extraction(
    doc: Document,
    max_attempts: int = 3,
    extract_fn: ExtractFn | None = None,
    on_step: Callable[[str], object] | None = None,
) -> ExtractionResult:
    """Run the graph to completion. `on_step` receives each log line live (e.g. for a UI)."""
    final: ExtractionState = {"log": []}
    for _node, update in stream_extraction(doc, max_attempts, extract_fn):
        log = update.get("log", [])
        if on_step:
            for line in log:
                on_step(line)
        final.update({k: v for k, v in update.items() if k != "log"})
        final["log"] = final["log"] + log
    ex, report = final.get("extraction"), final["report"]
    if ex is None:
        raise ExtractionFailed(
            f"The model returned malformed output on all {final['attempts']} attempts. "
            "Try again, or switch to a different model."
        )
    return ExtractionResult(
        extraction=ex,
        ctc=ex.ctc.to_breakdown(),
        report=report,
        attempts=final["attempts"],
        needs_review=not report.ok,
        log=final["log"],
    )
