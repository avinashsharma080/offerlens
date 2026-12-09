"""Payslip tool for the Q&A agent, and the LLM judge for chat / comparison answers (fakes only)."""

import json

from langchain_core.messages import AIMessage
from test_compare import NIMBUS, QUILL, Scripted, analysis, facts_pair, narrative
from test_qa import Script, call

from offerlens.agents.comparison import (
    build_comparison_graph,
    finish_comparison,
    start_comparison,
)
from offerlens.agents.payslip import PayslipResult
from offerlens.agents.qa import CHECKER, ask, build_qa_graph, make_tools
from offerlens.judge import judge_statements, split_statements
from offerlens.samples import SAMPLE_PAYSLIPS
from offerlens.schemas import JudgeReport, JudgeVerdict
from offerlens.tools.salary import PersonalInputs
from offerlens.validate import ValidationReport

GOOD = SAMPLE_PAYSLIPS["QuillPay Dec 2026 (sample, correct)"]
BAD = SAMPLE_PAYSLIPS["NimbusCloud Nov 2026 (sample, has problems)"]
OFFERS = {NIMBUS: analysis(NIMBUS, red=3, caution=2), QUILL: analysis(QUILL, red=2, caution=3)}


def saved(sample) -> PayslipResult:
    return PayslipResult(payslip=sample["expected"], report=ValidationReport(ok=True),
                         attempts=1, log=[])


SLIPS = {"QuillPay 12/2026": saved(GOOD), "NimbusCloud 11/2026": saved(BAD)}


def tools(payslips=SLIPS):
    return {t.name: t for t in make_tools(OFFERS, PersonalInputs(), payslips)}


def verdicts(*vs: str) -> JudgeReport:
    return JudgeReport(verdicts=[JudgeVerdict(id=i, verdict=v, reason=f"reason {i}")
                                 for i, v in enumerate(vs)])


class Judge:
    """Fake judge: returns the scripted reports in order, records what it was shown."""

    def __init__(self, *reports):
        self.reports, self.seen = list(reports), []

    def __call__(self, messages):
        self.seen.append(messages)
        r = self.reports[min(len(self.seen), len(self.reports)) - 1]
        if isinstance(r, Exception):
            raise r
        return r


# ---------- payslip tool ----------

def test_payslip_tool_checks_against_an_offer_and_finds_planted_problems():
    out = json.loads(tools()["payslip_check"].invoke(
        {"payslip": "nimbus", "compare_with": "NimbusCloud"}))
    assert out["payslip"] == "NimbusCloud 11/2026" and out["compared_with"] == f"offer: {NIMBUS}"
    assert out["problems"] == 3 and len(out["questions_for_hr"]) == 3
    assert any("Canteen Recovery" in q for q in out["questions_for_hr"])


def test_payslip_tool_current_salary_mode_rebuilds_salary_and_skips_components():
    out = json.loads(tools()["payslip_check"].invoke(
        {"payslip": "quill", "compare_with": "current salary"}))
    assert out["rebuilt_salary_per_year"]["fixed_pay"] == 126_974 * 12
    assert not {"Basic", "HRA", "Special allowance"} & {ln["item"] for ln in out["lines"]}
    assert "can't be checked" in out["not_checked"]  # so the agent can't claim HRA matched


def test_payslip_tool_auto_picks_the_employers_offer():
    # Live bug: "my NimbusCloud payslip" was checked in current-salary mode, which can't see
    # the planted HRA problem. Default now = the analysed offer from the same employer.
    out = json.loads(tools()["payslip_check"].invoke({"payslip": "nimbus"}))
    assert out["compared_with"] == f"offer: {NIMBUS}"
    assert "HRA" in {ln["item"] for ln in out["lines"] if ln["status"] == "differs"}
    other = json.loads(make_tools({}, PersonalInputs(), SLIPS)[-1].invoke({"payslip": "nimbus"}))
    assert other["compared_with"].startswith("current salary")  # no offer from that employer


def test_payslip_tool_defaults_to_latest_and_explains_when_none():
    assert json.loads(tools()["payslip_check"].invoke({}))["payslip"] == "NimbusCloud 11/2026"
    assert "No payslips" in tools({})["payslip_check"].invoke({})


def test_list_offers_mentions_saved_payslips():
    assert json.loads(tools()["list_offers"].invoke({}))["saved_payslips"] == list(SLIPS)


def test_agent_answers_payslip_question_with_grounded_figures():
    tool_out = json.loads(tools()["payslip_check"].invoke({"payslip": "nimbus",
                                                           "compare_with": NIMBUS}))
    canteen = next(ln for ln in tool_out["lines"] if "Canteen" in ln["item"])
    script = Script(call("payslip_check", payslip="nimbus", compare_with=NIMBUS),
                    AIMessage(f"A canteen deduction of ₹{canteen['on_payslip']:,} isn't in "
                                     "your offer; ask HR what it's for."))
    graph = build_qa_graph(list(tools().values()), script, judge_fn=None)
    res = ask(graph, "Is anything wrong with my November payslip?", "p1")
    assert res["unverified"] == [] and res["tools_used"][0].startswith("payslip_check")



# ---------- judge helpers ----------

def test_split_statements_skips_headings_and_short_bits():
    text = ("**Summary**\n- QuillPay pays more each month in guaranteed pay.\n"
            "Sure! NimbusCloud has a longer notice period than QuillPay. Ok.")
    assert split_statements(text) == [
        "QuillPay pays more each month in guaranteed pay.",
        "NimbusCloud has a longer notice period than QuillPay."]


def test_judge_statements_fails_open():
    assert judge_statements(["A long enough statement here."], "ev", Judge(RuntimeError())) is None


# ---------- judge in the Q&A agent ----------

OVERSTATED = "QuillPay is better than NimbusCloud on every single dimension you care about."
FIXED = "QuillPay is better on guaranteed pay; NimbusCloud is better on the joining bonus."


def qa_run(judge, *replies):
    script = Script(call("list_offers"), *[AIMessage(r) for r in replies])
    graph = build_qa_graph(list(tools().values()), script, judge_fn=judge)
    return script, ask(graph, "Which offer is better?", "j1")


def test_overstated_answer_is_sent_back_once_then_fixed():
    judge = Judge(verdicts("partly"), verdicts("yes"))
    script, res = qa_run(judge, OVERSTATED, FIXED)
    assert res["answer"] == FIXED and res["checker_notes"] == []
    feedback = script.seen[2][-1]
    assert feedback.name == CHECKER and "every single dimension" in feedback.content
    assert "TOOL RESULTS" in judge.seen[0][-1].content  # judged against the tool output


def test_still_disputed_statement_is_shown_as_a_note_not_hidden():
    judge = Judge(verdicts("no"), verdicts("no"))
    _, res = qa_run(judge, OVERSTATED, OVERSTATED)
    assert res["answer"] == OVERSTATED
    assert len(res["checker_notes"]) == 1 and "reason 0" in res["checker_notes"][0]


def test_broken_judge_keeps_the_answer():
    _, res = qa_run(Judge(RuntimeError("down")), OVERSTATED)
    assert res["answer"] == OVERSTATED and res["checker_notes"] == []


def test_general_answer_without_tools_is_not_judged():
    judge = Judge(verdicts("no"))
    graph = build_qa_graph(list(tools().values()),
                           Script(AIMessage("Gratuity is a lump sum paid after 5 years.")),
                           judge_fn=judge)
    ask(graph, "What is gratuity?", "g1")
    assert judge.seen == []


# ---------- judge in the comparison ----------

def test_comparison_judge_removes_unsupported_points_and_notes_overstated_ones():
    # narrative(): Nimbus pros ["Joining bonus"], cons ["90 days notice"];
    #              Quill pros ["Remote"], cons ["Bond"], negotiate ["Drop bond"]
    judge = Judge(verdicts("yes", "partly", "no", "yes", "yes"))
    graph = build_comparison_graph(Scripted(narrative()), judge_fn=judge)
    start_comparison(graph, facts_pair(), "c1")
    res = finish_comparison(graph, "c1", {})
    nimbus, quill = res.narrative.offers
    assert nimbus.pros == ["Joining bonus"]
    assert nimbus.cons == ["90 days notice (Checker: reason 1)"]
    assert quill.pros == [] and quill.cons == ["Bond"]
    assert len(res.judged_out) == 1 and "Remote" in res.judged_out[0]
    assert "FACTS" in judge.seen[0][-1].content


def test_comparison_judge_fails_open():
    graph = build_comparison_graph(Scripted(narrative()), judge_fn=Judge(RuntimeError()))
    start_comparison(graph, facts_pair(), "c2")
    res = finish_comparison(graph, "c2", {})
    assert res.narrative == narrative() and res.judged_out == []
