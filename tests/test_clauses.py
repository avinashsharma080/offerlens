"""Citation critic, clause loop and the parallel offer graph - all with fake LLMs."""

from langchain_core.messages import HumanMessage

from offerlens.agents.clauses import build_clause_graph
from offerlens.agents.offer import analyze_offer
from offerlens.critic import CitationIndex, critique
from offerlens.ingest import from_text
from offerlens.schemas import ClauseReview, ExtractedCTC, Finding, OfferExtraction, OfferTerms

LETTER = from_text(
    "Offer of employment - Fictional Corp\n"
    "Annual CTC: INR 12,00,000\n"
    "If you resign within 12 months of joining, you agree to repay the\n"
    "full joining bonus to the Company.\n"
    "The notice period after confirmation is 90 days.\n"
    "Employee PF contributton shall be deductible from salary.\n"
)


def finding(quote: str | None, kind: str = "red_flag", topic: str = "joining_bonus_clawback",
            title: str = "Bonus clawback", line: int | None = 99) -> Finding:
    return Finding(kind=kind, topic=topic, title=title, explanation="x", quote=quote, line=line)


# ---------- critic ----------

def test_exact_quote_spanning_two_lines_is_found_and_line_corrected():
    f = finding("you agree to repay the full joining bonus to the Company")
    res = critique([f], LETTER)
    assert res.ok
    assert res.verified[0].line == 3  # model said 99; critic recomputes


def test_ocr_typo_silently_fixed_by_model_still_matches():
    # letter says 'contributton'; models usually 'fix' it in the quote
    f = finding("Employee PF contribution shall be deductible from salary", kind="caution",
                topic="salary_structure")
    assert critique([f], LETTER).ok


def test_invented_quote_is_rejected():
    f = finding("you must stay with the company for three years or pay a penalty")
    res = critique([f], LETTER)
    assert not res.ok and res.rejected[0][1] == "quote not found in the letter"


def test_missing_quote_rejected_but_missing_info_needs_none():
    res = critique(
        [finding(None), finding(None, kind="missing_info", topic="leave", title="No leave")],
        LETTER,
    )
    assert [f.kind for f in res.verified] == ["missing_info"]
    assert res.rejected[0][1] == "no quote given"


def test_too_short_quote_rejected():
    assert not CitationIndex(LETTER).find("90 days").found


# ---------- clause loop ----------

class Scripted:
    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), []

    def __call__(self, messages):
        self.calls.append(messages)
        return self.outputs[min(len(self.calls), len(self.outputs)) - 1]


GOOD = ClauseReview(
    findings=[
        finding("you agree to repay the full joining bonus to the Company"),
        finding("The notice period after confirmation is 90 days", topic="notice_period",
                title="90-day notice"),
    ],
    summary="Two restrictive terms.",
)
INVENTED = ClauseReview(
    findings=[
        finding("you agree to repay the full joining bonus to the Company"),
        finding("a non-compete applies for 24 months after leaving", topic="non_compete",
                title="Non-compete"),
    ],
    summary="Restrictive.",
)


def run_clauses(fake, max_attempts=2):
    g = build_clause_graph(fake)
    return g.invoke({"document": LETTER, "clause_attempts": 0,
                     "max_clause_attempts": max_attempts, "log": []})


def test_all_verified_first_try():
    out = run_clauses(Scripted(GOOD))
    assert out["clause_attempts"] == 1 and len(out["findings"]) == 2 and not out["dropped"]


def test_invented_quote_triggers_retry_with_feedback_then_passes():
    fake = Scripted(INVENTED, GOOD)
    out = run_clauses(fake)
    assert out["clause_attempts"] == 2
    fb = [m for m in fake.calls[1] if isinstance(m, HumanMessage)][-1].content
    assert "could not find these quotes" in fb and "Non-compete" in fb
    assert {f.title for f in out["findings"]} == {"Bonus clawback", "90-day notice"}


def test_persistent_invention_is_dropped_never_shown():
    out = run_clauses(Scripted(INVENTED))
    assert out["clause_attempts"] == 2
    assert [f.title for f in out["findings"]] == ["Bonus clawback"]
    assert [f.title for f in out["dropped"]] == ["Non-compete"]


# ---------- 'missing info' claims checked against the salary agent ----------

def missing(topic: str, title: str = "not stated") -> Finding:
    return Finding(kind="missing_info", topic=topic, title=title, explanation="x")


def test_missing_claims_contradicted_by_extraction_are_removed():
    from offerlens.agents.offer import reconcile_missing_info

    terms = OfferTerms(annual_leave_days=24, notice_period_days=90)
    fs = [
        missing("leave"),               # letter says 24 days -> false
        missing("notice_period"),       # letter says 90 days -> false
        missing("salary_structure"),    # breakup verified -> false
        missing("non_compete"),         # absence of a restriction -> not 'missing'
        missing("esop"),                # LETTER mentions no stock at all -> nothing to miss
        missing("insurance_benefits"),  # can't be checked by code -> kept
    ]
    kept, removed = reconcile_missing_info(fs, terms, salary_verified=True, doc=LETTER)
    assert [f.topic for f in kept] == ["insurance_benefits"]
    assert len(removed) == 5


def test_genuine_gaps_survive():
    from offerlens.agents.offer import reconcile_missing_info

    esop_letter = from_text("You will be granted 2,000 ESOPs vesting over four years. " * 3)
    kept, _ = reconcile_missing_info(
        [missing("leave"), missing("esop", "strike price not stated")],
        OfferTerms(), salary_verified=False, doc=esop_letter,
    )
    assert {f.topic for f in kept} == {"leave", "esop"}  # nothing contradicts them


# ---------- full parallel graph ----------

def fake_extraction(_messages):
    return OfferExtraction(
        ctc=ExtractedCTC(amounts_period="annual", basic=600_000, special_allowance=600_000,
                         stated_ctc_annual=1_200_000),
        terms=OfferTerms(notice_period_days=90),  # leave not stated
    )


def test_offer_graph_runs_both_branches_and_merges():
    steps: list[str] = []
    res = analyze_offer(LETTER, extract_fn=fake_extraction, review_fn=Scripted(GOOD),
                        on_step=steps.append)
    assert res.ctc is not None and res.ctc.report.ok
    titles = [f.title for f in res.findings]
    # LLM findings + deterministic missing-info check for leave (notice is known: no extra)
    assert "Leave entitlement not stated" in titles
    assert "Notice period not stated" not in titles
    # red flags sorted before missing info
    kinds = [f.kind for f in res.findings]
    assert kinds.index("red_flag") < kinds.index("missing_info")
    # live progress came from inside both branches
    assert any(s.startswith("[Salary] ") for s in steps)
    assert any(s.startswith("[Clauses] ") for s in steps)


def test_clause_review_survives_salary_extraction_failure():
    class Bad(Exception):
        status_code = 400

        def __str__(self):
            return "tool call validation failed"

    def always_malformed(_m):
        raise Bad()

    res = analyze_offer(LETTER, extract_fn=always_malformed, review_fn=Scripted(GOOD))
    assert res.ctc is None and res.ctc_error
    assert len(res.findings) == 2  # clause review still delivered
