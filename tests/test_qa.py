"""Phase 4 Q&A agent: real tools + real graph loop, driven by a scripted fake model."""

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from test_compare import NIMBUS, QUILL, analysis

from offerlens.agents.qa import (
    CHECKER,
    MAX_TOOL_ROUNDS,
    ask,
    build_qa_graph,
    make_tools,
    ungrounded_figures,
)
from offerlens.tools.salary import PersonalInputs

OFFERS = {NIMBUS: analysis(NIMBUS, red=3, caution=2), QUILL: analysis(QUILL, red=2, caution=3)}


def tools():
    return {t.name: t for t in make_tools(OFFERS, PersonalInputs())}


def call(name: str, **args) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c_{name}"}])


class Script:
    """Plays back AIMessages in order and records what the agent was shown each time."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages):
        self.seen.append(messages)
        return self.replies[len(self.seen) - 1]


def run(script: Script, question: str, thread: str = "t"):
    graph = build_qa_graph(list(tools().values()), script)
    return graph, ask(graph, question, thread)


# ---------- tools are plain code ----------

def test_list_offers_includes_ready_made_comparisons():
    out = json.loads(tools()["list_offers"].invoke({}))
    assert [o["name"] for o in out["offers"]] == [NIMBUS, QUILL]
    assert any("MORE guaranteed monthly in-hand pay" in s for s in out["money_comparisons"])


def test_what_if_pay_reports_before_after_and_change():
    out = json.loads(tools()["what_if_pay"].invoke(
        {"offer": "quillpay", "extra_fixed_pay_per_year": 100_000}))  # loose name works
    assert out["offer"] == QUILL
    assert out["after"]["first_year_take_home"] > out["before"]["first_year_take_home"]
    assert out["change"]["monthly_in_hand_if_no_bonus"] > 0


def test_what_if_compare_applies_negotiated_terms():
    out = json.loads(tools()["what_if_compare"].invoke({
        "priorities": {"exit_freedom": 5, "guaranteed_pay": 0, "total_first_year": 0,
                       "upside": 0, "flexibility": 0, "low_risk": 0, "leave": 0},
        "term_changes": {"QuillPay": {"service_bond_months": 0, "service_bond_amount": 0,
                                      "non_compete_months": 0, "notice_period_days": 30}},
    }))
    assert out["current"]["ranking"][0]["offer"] == NIMBUS
    assert out["after_changes"]["ranking"][0]["offer"] == QUILL  # negotiation flips it


def test_bad_tool_input_raises_clear_error():
    import pytest
    with pytest.raises(ValueError, match="Unknown terms"):
        tools()["what_if_compare"].invoke({"term_changes": {QUILL: {"salary": 1}}})


# ---------- the agent loop ----------

def test_agent_calls_a_tool_then_answers_from_its_result():
    script = Script(
        call("what_if_pay", offer=QUILL, extra_fixed_pay_per_year=100_000),
        AIMessage("PLACEHOLDER"),  # replaced below once we know the tool's figure
    )
    expected = json.loads(tools()["what_if_pay"].invoke(
        {"offer": QUILL, "extra_fixed_pay_per_year": 100_000}))
    gain = expected["change"]["monthly_in_hand_if_no_bonus"]
    script.replies[1] = AIMessage(f"With ₹1,00,000 more fixed pay you'd get ₹{gain:,} more a month.")
    _, res = run(script, "What if QuillPay adds 1 lakh to my fixed pay?")
    assert res["tools_used"][0].startswith("what_if_pay(offer='QuillPay (sample)'")
    assert res["unverified"] == [] and "Grounding check passed" in res["log"]
    # the second model call saw the tool's result
    assert any(isinstance(m, ToolMessage) and m.name == "what_if_pay" for m in script.seen[1])


def test_tool_error_goes_back_to_the_agent_which_recovers():
    script = Script(
        call("offer_details", offer="Infosys"),  # not loaded -> error message, not a crash
        call("list_offers"),
        AIMessage("You have two offers loaded: NimbusCloud and QuillPay."),
    )
    _, res = run(script, "Tell me about my Infosys offer")
    errors = [m for m in script.seen[1] if isinstance(m, ToolMessage) and m.status == "error"]
    assert errors and "No single offer matches 'Infosys'" in errors[0].content
    assert res["answer"].startswith("You have two offers")


def test_invented_figure_is_sent_back_once_then_fixed():
    script = Script(
        AIMessage("QuillPay pays about ₹1,30,000 a month."),  # made up
        call("list_offers"),
        AIMessage("See the in-hand figures from your offers above."),
    )
    _, res = run(script, "How much does QuillPay pay monthly?")
    feedback = [m for m in script.seen[1] if isinstance(m, HumanMessage) and m.name == CHECKER]
    assert feedback and "1,30,000" in feedback[0].content
    assert res["unverified"] == [] and res["answer"].startswith("See the in-hand")


def test_persistent_invented_figure_is_reported():
    script = Script(AIMessage("About ₹1,30,000."), AIMessage("Still ₹1,30,000."))
    _, res = run(script, "How much does QuillPay pay?")
    assert res["unverified"] == ["1,30,000"]


def test_users_own_numbers_are_allowed():
    assert ungrounded_figures("With ₹2,00,000 more you'd be fine.",
                              ["What if they add 2 lakh?"]) == []


def test_step_limit_stops_a_looping_agent():
    # fresh objects: LangGraph merges messages that share an id instead of appending them
    script = Script(*[call("list_offers") for _ in range(MAX_TOOL_ROUNDS + 1)])
    _, res = run(script, "loop forever")
    assert res["answer"].startswith("Sorry, I needed too many steps")
    assert len(script.seen) == MAX_TOOL_ROUNDS + 1


def test_follow_up_question_sees_earlier_turns():
    script = Script(AIMessage("NimbusCloud has a 90 day notice period."),
                    AIMessage("QuillPay's is 60 days."))
    graph = build_qa_graph(list(tools().values()), script)
    ask(graph, "What's NimbusCloud's notice period?", "chat1")
    res = ask(graph, "And the other one?", "chat1")
    texts = [m.content for m in script.seen[1] if isinstance(m, (HumanMessage, AIMessage))]
    assert "What's NimbusCloud's notice period?" in texts  # memory from the checkpointer
    assert res["answer"] == "QuillPay's is 60 days."


def test_removing_a_bond_removes_its_recovery_amount_too():
    only_exit = {d: 0 for d in ("guaranteed_pay", "total_first_year", "upside", "flexibility",
                                "low_risk", "leave")} | {"exit_freedom": 5}
    t = tools()["what_if_compare"]
    months_only = json.loads(t.invoke({"priorities": only_exit, "term_changes": {
        QUILL: {"service_bond_months": 0, "non_compete_months": 0, "notice_period_days": 90}}}))
    both = json.loads(t.invoke({"priorities": only_exit, "term_changes": {
        QUILL: {"service_bond_months": 0, "service_bond_amount": 0, "non_compete_months": 0,
                "notice_period_days": 90}}}))
    # same terms otherwise as NimbusCloud's 90 days -> identical result either way
    assert months_only["after_changes"] == both["after_changes"]
