"""LLM-as-judge: verdict handling, failing open, and its place in the clause graph."""

from test_clauses import GOOD, LETTER, Scripted, fake_extraction, finding

from offerlens.agents.clauses import build_clause_graph
from offerlens.agents.offer import analyze_offer
from offerlens.judge import build_messages, context, judge_findings
from offerlens.schemas import Finding, JudgeReport, JudgeVerdict

CLAWBACK = finding("you agree to repay the full joining bonus to the Company", line=3)
NOTICE = finding("The notice period after confirmation is 90 days", topic="notice_period",
                 title="90-day notice", line=5)
MISSING = Finding(kind="missing_info", topic="leave", title="Leave not stated", explanation="x")


def verdicts(*vs) -> JudgeReport:
    return JudgeReport(verdicts=[JudgeVerdict(id=i, verdict=v, reason=r) for i, v, r in vs])


class FakeJudge:
    def __init__(self, report):
        self.report, self.calls = report, []

    def __call__(self, messages):
        self.calls.append(messages)
        if isinstance(self.report, Exception):
            raise self.report
        return self.report


def test_yes_partly_no_are_handled_differently():
    judge = FakeJudge(verdicts((0, "no", "The text says 12 months."),
                               (1, "partly", "Only after confirmation.")))
    res = judge_findings([CLAWBACK, NOTICE, MISSING], LETTER, judge)
    assert [j.finding.title for j in res.judged_out] == ["Bonus clawback"]
    assert res.judged_out[0].reason == "The text says 12 months."
    notice = next(f for f in res.kept if f.title == "90-day notice")
    assert notice.explanation.endswith("(Checker: Only after confirmation.)")
    assert MISSING in res.kept  # 'not stated' claims have no quote: not judged, kept
    assert res.log == ["Judge: 1 partly, 1 no"]


def test_judge_only_sees_quoted_claims_with_surrounding_text():
    judge = FakeJudge(verdicts((0, "yes", ""), (1, "yes", "")))
    judge_findings([CLAWBACK, NOTICE, MISSING], LETTER, judge)
    prompt = judge.calls[0][-1].content
    assert "[id 0]" in prompt and "[id 1]" in prompt and "[id 2]" not in prompt
    assert "Leave not stated" not in prompt
    # the clawback quote starts on line 3 but continues on line 4: the judge sees both
    assert "full joining bonus to the Company." in context(LETTER, CLAWBACK)


def test_judge_fails_open_on_errors_and_skipped_claims():
    broken = judge_findings([CLAWBACK, NOTICE], LETTER, FakeJudge(RuntimeError("API down")))
    assert broken.kept == [CLAWBACK, NOTICE] and broken.judged_out == []
    assert "Judge unavailable" in broken.log[0]

    partial = judge_findings([CLAWBACK, NOTICE], LETTER,
                             FakeJudge(verdicts((1, "yes", ""))))  # skipped id 0
    assert CLAWBACK in partial.kept and "1 skipped" in partial.log[0]


def test_nothing_to_judge_makes_no_call():
    judge = FakeJudge(verdicts())
    res = judge_findings([MISSING], LETTER, judge)
    assert judge.calls == [] and res.kept == [MISSING]


def test_build_messages_is_one_call_for_all_claims():
    msgs = build_messages([CLAWBACK, NOTICE], LETTER)
    assert len(msgs) == 2  # instructions + every claim in ONE message = one AI call
    assert "Judge ONLY from the given TEXT" in msgs[0].content


# ---------- in the graphs ----------

def test_clause_graph_runs_the_judge_after_the_citation_check():
    judge = FakeJudge(verdicts((0, "yes", ""), (1, "no", "The text says 90 days, fine.")))
    out = build_clause_graph(Scripted(GOOD), judge).invoke(
        {"document": LETTER, "clause_attempts": 0, "max_clause_attempts": 2, "log": []})
    assert [f.title for f in out["findings"]] == ["Bonus clawback"]
    assert [j.finding.title for j in out["judged_out"]] == ["90-day notice"]
    assert out["log"][-1] == "Judge: 1 yes, 1 no"


def test_injected_reviewer_without_judge_makes_no_judge_call():
    out = build_clause_graph(Scripted(GOOD)).invoke(
        {"document": LETTER, "clause_attempts": 0, "max_clause_attempts": 2, "log": []})
    assert out["log"][-1] == "Judge off" and out["judged_out"] == []


def test_full_analysis_reports_judged_out_findings():
    judge = FakeJudge(verdicts((0, "no", "Doesn't say that."), (1, "yes", "")))
    a = analyze_offer(LETTER, extract_fn=fake_extraction, review_fn=Scripted(GOOD),
                      judge_fn=judge)
    assert [j.finding.title for j in a.judged_out] == ["Bonus clawback"]
    assert "Bonus clawback" not in [f.title for f in a.findings]
