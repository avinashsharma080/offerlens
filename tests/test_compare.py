"""Phase 3: facts, weighted scoring, number check and the pause/resume graph (fake LLM)."""

import pytest
from langchain_core.messages import HumanMessage

from offerlens.agents.comparison import (
    allowed_numbers,
    build_comparison_graph,
    check_numbers,
    differences,
    finish_comparison,
    new_checkpointer,
    start_comparison,
)
from offerlens.agents.extraction import ExtractionResult
from offerlens.agents.offer import OfferAnalysis
from offerlens.compare import DIMENSIONS, build_facts, clean_weights, score_offers
from offerlens.samples import SAMPLE_OFFERS, SAMPLE_TERMS
from offerlens.schemas import (
    ComparisonNarrative,
    ExtractedCTC,
    Finding,
    OfferExtraction,
    OfferVerdict,
)
from offerlens.tools.salary import PersonalInputs
from offerlens.validate import ValidationReport

NIMBUS, QUILL = "NimbusCloud (sample)", "QuillPay (sample)"


def analysis(name: str, red: int = 0, caution: int = 0, **term_overrides) -> OfferAnalysis:
    terms = SAMPLE_TERMS[name].model_copy(update=term_overrides)
    ex = OfferExtraction(ctc=ExtractedCTC(amounts_period="annual", basic=1), terms=terms)
    res = ExtractionResult(extraction=ex, ctc=SAMPLE_OFFERS[name],
                           report=ValidationReport(ok=True), attempts=1, needs_review=False, log=[])
    findings = [Finding(kind="red_flag", topic="other", title=f"red {i}", explanation="x")
                for i in range(red)]
    findings += [Finding(kind="caution", topic="other", title=f"caution {i}", explanation="x")
                 for i in range(caution)]
    return OfferAnalysis(ctc=res, findings=findings, dropped=[], summary=None, log=[])


def facts_pair(**nimbus_terms):
    p = PersonalInputs()
    return [build_facts(NIMBUS, analysis(NIMBUS, red=3, caution=2, **nimbus_terms), p),
            build_facts(QUILL, analysis(QUILL, red=2, caution=3), p)]


def only(dim: str) -> dict:
    return {d: (5 if d == dim else 0) for d in DIMENSIONS}


# ---------- facts and scoring ----------

def test_facts_use_the_tested_calculator():
    nimbus, quill = facts_pair()
    assert nimbus.stated_ctc == 1_800_000 and quill.stated_ctc == 1_650_000
    # lower CTC, higher guaranteed monthly pay (PF capped): the project's favourite example
    assert quill.monthly_in_hand_no_bonus > nimbus.monthly_in_hand_no_bonus
    assert nimbus.red_flags == ["red 0", "red 1", "red 2"]


@pytest.mark.parametrize("dimension, winner", [
    ("guaranteed_pay", QUILL),     # more in hand every month
    ("total_first_year", NIMBUS),  # joining bonus + bigger variable
    ("flexibility", QUILL),        # remote vs hybrid
    ("exit_freedom", NIMBUS),      # 90d notice + clawback beats 60d + bond + non-compete
    ("leave", NIMBUS),             # 24 days vs not stated... see unknowns test
])
def test_priorities_decide_the_winner(dimension, winner):
    scores = score_offers(facts_pair(), only(dimension))
    if dimension == "leave":  # QuillPay's leave isn't stated -> neutral, no winner declared
        assert scores.unknowns["leave"] == [QUILL]
        return
    assert scores.ranking[0].name == winner
    assert scores.best_per_dimension[dimension] == [winner]
    assert scores.ranking[0].total == 100 and scores.ranking[1].total == 0


def test_unknowns_are_neutral_not_penalised():
    scores = score_offers(facts_pair(notice_period_days=None), only("exit_freedom"))
    assert scores.unknowns["exit_freedom"] == [NIMBUS]
    assert {s.total for s in scores.ranking} == {50.0}  # can't rank on what isn't stated


def test_weights_are_cleaned():
    w = clean_weights({"guaranteed_pay": 99, "leave": -3, "upside": "abc", "bogus": 5})
    assert w["guaranteed_pay"] == 5 and w["leave"] == 0 and w["upside"] == 3
    assert set(w) == set(DIMENSIONS)
    assert clean_weights(None)["flexibility"] == 3


def test_need_two_offers():
    with pytest.raises(ValueError):
        score_offers(facts_pair()[:1])


# ---------- the LLM may only quote numbers that exist ----------

def test_number_check():
    facts = facts_pair()
    allowed = allowed_numbers(facts)
    gap = differences(facts)[f"monthly_in_hand_no_bonus: {QUILL} minus {NIMBUS}"]
    ok = (f"QuillPay pays ₹1,16,541 a month, ₹{gap:,} more than NimbusCloud's ₹1,09,009. "
          "Its CTC is 16.5 LPA with a 60 days notice and 2000 ESOPs.")
    assert check_numbers(ok, allowed) == []
    assert check_numbers("about ₹1.17L a month", allowed) == []      # rounded lakh shorthand
    assert check_numbers("you'd get ₹1,20,000 a month", allowed) == ["1,20,000"]
    assert check_numbers("roughly 2.5 lakh more per year", allowed) == ["2.5 lakh"]


# ---------- graph: pause for the interview, resume, verify ----------

def narrative(amount: str = "₹1,16,541") -> ComparisonNarrative:
    return ComparisonNarrative(
        caveats=[f"QuillPay pays {amount} a month guaranteed."],
        offers=[OfferVerdict(name=NIMBUS, pros=["Joining bonus"], cons=["90 days notice"]),
                OfferVerdict(name=QUILL, pros=["Remote"], cons=["Bond"], negotiate=["Drop bond"])],
    )


class Scripted:
    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), []

    def __call__(self, messages):
        self.calls.append(messages)
        return self.outputs[min(len(self.calls), len(self.outputs)) - 1]


def test_graph_pauses_for_priorities_then_finishes():
    fake = Scripted(narrative())
    graph = build_comparison_graph(fake)
    question = start_comparison(graph, facts_pair(), "t1")
    assert set(question["dimensions"]) == set(DIMENSIONS)
    assert question["offers"] == [NIMBUS, QUILL]
    assert fake.calls == []  # nothing ran past the interview: no LLM call yet

    res = finish_comparison(graph, "t1", only("guaranteed_pay"))
    assert res.scores.ranking[0].name == QUILL
    assert res.narrative is not None and res.number_issues == []
    assert res.log[0] == "Priorities received" and res.log[-1] == "Number check passed"
    # the LLM was told the user's priorities and given the pre-computed differences
    prompt = fake.calls[0][-1].content
    assert "'Guaranteed monthly pay': 5" in prompt and "DIFFERENCES" in prompt


def test_paused_run_can_be_resumed_by_another_graph_object():
    saver = new_checkpointer()  # in production: a database-backed checkpointer
    start_comparison(build_comparison_graph(Scripted(narrative()), saver), facts_pair(), "abc")
    later = build_comparison_graph(Scripted(narrative()), saver)  # e.g. a new web request
    res = finish_comparison(later, "abc", only("flexibility"))
    assert res.scores.ranking[0].name == QUILL


def test_invented_number_is_sent_back_then_fixed():
    fake = Scripted(narrative("₹1,25,000"), narrative())
    graph = build_comparison_graph(fake)
    start_comparison(graph, facts_pair(), "t2")
    res = finish_comparison(graph, "t2", {})
    assert len(fake.calls) == 2 and res.number_issues == []
    feedback = [m for m in fake.calls[1] if isinstance(m, HumanMessage)][-1].content
    assert "1,25,000" in feedback and "not in FACTS" in feedback


def test_persistent_invented_number_is_reported_not_hidden():
    graph = build_comparison_graph(Scripted(narrative("₹1,25,000")))
    start_comparison(graph, facts_pair(), "t3")
    res = finish_comparison(graph, "t3", {})
    assert res.narrative is not None
    assert res.number_issues and "1,25,000" in res.number_issues[0]


# ---------- right numbers, wrong direction (caught live on 2026-11-19) ----------

def test_wrong_direction_from_live_run_is_caught():
    from offerlens.agents.comparison import check_directions, difference_sentences

    facts = facts_pair()  # NimbusCloud guaranteed CTC 16,29,400 > QuillPay 15,77,034
    live = ComparisonNarrative(offers=[
        OfferVerdict(name=QUILL, cons=[], pros=[
            "Guaranteed CTC 1,577,034 ₹ (higher than NimbusCloud by 52,366 ₹)"]),
        OfferVerdict(name=NIMBUS, pros=[], cons=[
            "Guaranteed CTC 1,629,400 ₹ (lower than QuillPay)"]),
    ])
    issues = check_directions(live, facts)
    assert len(issues) == 2 and all("guaranteed CTC" in i for i in issues)
    # the pre-written sentence the model should have copied states the true direction
    assert any(s.startswith(f"{NIMBUS} has ₹52,366 MORE guaranteed CTC")
               for s in difference_sentences(facts))


def test_correct_or_directionless_points_pass():
    from offerlens.agents.comparison import check_directions

    ok = ComparisonNarrative(offers=[
        OfferVerdict(name=NIMBUS, cons=["24 days leave is more than most"], pros=[
            "₹52,366 more guaranteed CTC than QuillPay",
            "Guaranteed CTC ₹16,29,400",                       # no direction word
        ]),
        OfferVerdict(name=QUILL, cons=["Bond: ₹2,00,000 recovery if you leave early"], pros=[
            "Higher guaranteed monthly pay: ₹1,16,541 vs ₹1,09,009",
            "Remote work means fewer commutes",                 # no money figure
        ]),
    ])
    assert check_directions(ok, facts_pair()) == []


def test_leader_sentences_state_who_is_better_per_dimension():
    from offerlens.agents.comparison import leader_sentences

    s = leader_sentences(score_offers(facts_pair(), {}))
    assert any(x.startswith("Freedom to leave") and f"{NIMBUS} is better" in x for x in s)
    assert any(x.startswith("Guaranteed monthly pay") and f"{QUILL} is better" in x for x in s)
    assert any(x.startswith("Paid leave: can't compare") for x in s)


def test_summary_is_written_by_code_and_follows_priorities():
    from offerlens.compare import summarize

    s = summarize(score_offers(facts_pair(), {**only("exit_freedom"), "guaranteed_pay": 1}))
    assert s.startswith(f"{NIMBUS} fits your priorities best")
    assert f"{NIMBUS} is better on: Freedom to leave." in s
    assert f"{QUILL} is better on: Guaranteed monthly pay." in s
    assert "Remote" not in s  # weight 0 -> not mentioned


class FakeParseFailed(Exception):
    """Groq 400 seen live: the model wrote its plan as text instead of the JSON answer."""

    status_code = 400

    def __init__(self):
        super().__init__("Error code: 400 - {'error': {'message': \"Parsing failed. The model "
                         "generated output that could not be parsed.\", 'code': "
                         "'output_parse_failed'}}")


def test_output_parse_failed_on_retry_keeps_the_first_answer_with_a_warning():
    # Live bug: a retry that hit output_parse_failed crashed the whole comparison
    class Flaky(Scripted):
        def __call__(self, messages):
            self.calls.append(messages)
            if len(self.calls) == 2:
                raise FakeParseFailed()
            return narrative("₹9,99,999")  # invented figure -> retry

    graph = build_comparison_graph(Flaky(), judge_fn=None)
    start_comparison(graph, facts_pair(), "pf")
    res = finish_comparison(graph, "pf", {})
    assert res.narrative is not None and res.number_issues  # shown, with a warning
