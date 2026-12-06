"""LLM-as-judge: does the letter text actually SUPPORT each claim?

The citation critic (critic.py, plain code) proves a quote EXISTS. It can't tell whether the
quote says what the claim says. Real example: the claim "Positive: remote work option" quoted
"This role is based in the office" - the quote exists, the claim is the opposite.

So a second, narrow AI call reads each claim next to its quote (plus a little surrounding
text) and answers yes / partly / no. It never writes findings of its own.

    yes     -> kept as is
    partly  -> kept, with the judge's note added to the explanation
    no      -> set aside in "check these yourself" with the judge's reason (never deleted)

The judge fails OPEN: if its call errors or skips a claim, the findings are kept unchanged
and the log says so. A broken judge must never hide a real red flag.
"""

from collections.abc import Callable

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from offerlens.ingest import Document
from offerlens.schemas import Finding, JudgeReport

JudgeFn = Callable[[list[BaseMessage]], JudgeReport]

SYSTEM_PROMPT = """You check claims that an assistant made about a job offer letter.

For each claim you get: its kind (red_flag, caution, positive), title, explanation, and the
letter TEXT it relies on (the exact quote plus the lines around it).

Judge ONLY from the given TEXT - not from what offers usually say. For each claim answer:
- yes: the TEXT fully supports the claim, including its kind.
- partly: the gist is supported but a detail is wrong or overstated (a number, duration,
  amount, condition, or "always/every/never" when the text is narrower).
- no: the TEXT says something different or the opposite, or doesn't say it at all. Also "no"
  if the kind is wrong: a "positive" must really favour the candidate; a "red_flag" must
  really be a risk to the candidate.

Be strict but fair: plain-language paraphrase is fine if the meaning matches.
Return one verdict per claim id, each with a one-sentence reason quoting what the TEXT says."""


class JudgedOut(BaseModel):
    finding: Finding
    reason: str


class JudgeResult(BaseModel):
    kept: list[Finding]
    judged_out: list[JudgedOut]
    log: list[str]


def default_judge_fn() -> JudgeFn:
    from offerlens.config import get_settings
    from offerlens.llm import structured

    s = get_settings()
    return structured(JudgeReport, model=s.judge_model or s.llm_model)


def context(doc: Document, f: Finding, before: int = 1, after: int = 2) -> str:
    """The quote's lines plus a little around them, so the judge sees conditions like
    'only after confirmation' that a short quote can cut off."""
    if not f.line:
        return f.quote or ""
    lo, hi = max(0, f.line - 1 - before), min(len(doc.lines), f.line + after)
    return "\n".join(doc.lines[lo:hi])


def build_messages(findings: list[Finding], doc: Document) -> list[BaseMessage]:
    claims = "\n\n".join(
        f"[id {i}] kind: {f.kind}\nclaim: {f.title} - {f.explanation}\n"
        f"quote: \"{f.quote}\"\nTEXT:\n{context(doc, f)}"
        for i, f in enumerate(findings)
    )
    return [SystemMessage(SYSTEM_PROMPT), HumanMessage(f"Claims to check:\n\n{claims}")]


def judge_findings(findings: list[Finding], doc: Document, judge_fn: JudgeFn) -> JudgeResult:
    # Only claims with a verified quote can be judged; "not stated" claims have none.
    to_judge = [f for f in findings if f.kind != "missing_info" and f.quote]
    others = [f for f in findings if f not in to_judge]
    if not to_judge:
        return JudgeResult(kept=findings, judged_out=[], log=["Judge: nothing to check"])
    try:
        report = judge_fn(build_messages(to_judge, doc))
    except Exception as e:  # noqa: BLE001 - fail open: never lose findings because of the judge
        return JudgeResult(kept=findings, judged_out=[],
                           log=[f"Judge unavailable ({type(e).__name__}); findings kept as is"])

    verdicts = {v.id: v for v in report.verdicts}
    kept, out, counts = [], [], {"yes": 0, "partly": 0, "no": 0, "skipped": 0}
    for i, f in enumerate(to_judge):
        v = verdicts.get(i)
        if v is None:
            counts["skipped"] += 1
            kept.append(f)  # fail open
        elif v.verdict == "no":
            counts["no"] += 1
            out.append(JudgedOut(finding=f, reason=v.reason))
        elif v.verdict == "partly":
            counts["partly"] += 1
            kept.append(f.model_copy(update={
                "explanation": f"{f.explanation} (Checker: {v.reason})"}))
        else:
            counts["yes"] += 1
            kept.append(f)
    summary = ", ".join(f"{n} {k}" for k, n in counts.items() if n)
    return JudgeResult(kept=kept + others, judged_out=out, log=[f"Judge: {summary}"])
