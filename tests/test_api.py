"""Web API: every endpoint, driven by fake agents (no API key, no network)."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from test_answer_checks import saved
from test_compare import NIMBUS, QUILL, Scripted, analysis, narrative
from test_qa import Script, call

from offerlens.agents.comparison import build_comparison_graph
from offerlens.agents.qa import build_qa_graph
from offerlens.api.app import Services, create_app
from offerlens.samples import SAMPLE_PAYSLIPS
from offerlens.store import Store

GOOD = SAMPLE_PAYSLIPS["QuillPay Dec 2026 (sample, correct)"]
BAD_NAME = "NimbusCloud Nov 2026 (sample, has problems)"


class Fakes(Services):
    def __init__(self):
        self.analysed: list[str] = []

    def analyze(self, doc, on_step=None):
        on_step and on_step("[Salary] fake extraction")
        name = QUILL if "quill" in doc.source.lower() or "Quill" in doc.text else NIMBUS
        self.analysed.append(name)
        return analysis(name, red=2, caution=1)

    def read_payslip(self, doc):
        return saved(GOOD)

    def comparison_graph(self):
        return build_comparison_graph(Scripted(narrative()), judge_fn=None)

    def qa_graph(self, tools, checkpointer=None):
        script = Script(call("list_offers"), AIMessage("QuillPay pays more each month."))
        return build_qa_graph(tools, script, checkpointer=checkpointer, judge_fn=None)


@pytest.fixture
def api(tmp_path):
    fakes = Fakes()
    app = create_app(store=Store(tmp_path / "t.db"), services=fakes)
    client = TestClient(app)
    client.fakes = fakes

    def finish(resp):
        assert resp.status_code == 200, resp.text
        job = app.state.jobs.wait(resp.json()["job_id"])
        polled = client.get(f"/api/jobs/{job.id}").json()
        assert polled["status"] == "done", polled
        return polled

    client.finish = finish
    return client


def test_meta_lists_samples_and_priority_dimensions(api):
    m = api.get("/api/meta").json()
    assert QUILL in m["sample_offers"] and BAD_NAME in m["sample_payslips"]
    assert "exit_freedom" in m["dimensions"]


def test_analyse_sample_saves_it_and_lists_it(api):
    job = api.finish(api.post("/api/offers/analyze", data={"sample": QUILL}))
    assert job["result"]["name"] == QUILL and job["steps"][-1] == "[Salary] fake extraction"
    [row] = api.get("/api/offers").json()
    assert row["name"] == QUILL and row["red_flags"] == 2 and row["sample"] and row["salary_ok"]
    assert api.get(f"/api/offers/{QUILL}").json()["ctc"]["ctc"]["basic"] > 0
    api.delete(f"/api/offers/{QUILL}")
    assert api.get("/api/offers").json() == []


def test_pasted_text_and_bad_input_fail_fast(api):
    api.finish(api.post("/api/offers/analyze", data={"text": "Offer from QuillPay " * 20}))
    assert api.post("/api/offers/analyze", data={}).status_code == 422
    assert api.post("/api/offers/analyze", data={"sample": "Nope"}).status_code == 404


def test_uploaded_file(api):
    files = {"file": ("quill_offer.txt", b"Offer letter text " * 20, "text/plain")}
    job = api.finish(api.post("/api/offers/analyze", files=files))
    assert job["result"]["name"] == "QuillPay Fintech Pvt. Ltd."  # the extracted company


def test_in_hand_calculator(api):
    ctc = api.get("/api/salaries").json()[QUILL]
    r = api.post("/api/in-hand", json={"ctc": ctc, "personal": {"monthly_rent": 20000}}).json()
    assert r["monthly_in_hand"] > 0 and r["regime"] in ("new", "old")


def test_compare_analyses_missing_samples_pauses_then_finishes(api):
    job = api.finish(api.post("/api/compare/start", json={"offers": [NIMBUS, QUILL]}))
    assert sorted(api.fakes.analysed) == sorted([NIMBUS, QUILL])  # samples analysed first
    q = job["result"]["question"]
    assert "exit_freedom" in q["dimensions"]
    done = api.finish(api.post("/api/compare/finish",
                               json={"thread": job["result"]["thread"],
                                     "weights": {"exit_freedom": 5}}))
    res = done["result"]
    assert res["scores"]["weights"]["exit_freedom"] == 5 and res["verdict"]
    assert res["narrative"]["offers"][0]["name"] == NIMBUS


def test_compare_needs_two_known_offers(api):
    assert api.post("/api/compare/start", json={"offers": [QUILL]}).status_code == 422
    assert api.post("/api/compare/start", json={"offers": [QUILL, "Mine"]}).status_code == 404


def test_payslip_read_then_check_both_ways(api):
    job = api.finish(api.post("/api/payslips/read", data={"sample": BAD_NAME}))
    name = job["result"]["name"]
    assert name == "QuillPay Fintech Pvt. Ltd. Dec 2026"  # fake reader returns the good slip
    assert [p["name"] for p in api.get("/api/payslips").json()] == [name]

    vs_offer = api.post(f"/api/payslips/{name}/check", json={"compare_with": QUILL}).json()
    assert vs_offer["check"]["hr_questions"] == []  # the correct sample matches its offer
    current = api.post(f"/api/payslips/{name}/check",
                       json={"compare_with": "current", "current_ctc": 1_650_000}).json()
    assert current["estimate"]["stated_ctc"] == 1_650_000
    assert api.post(f"/api/payslips/{name}/check",
                    json={"compare_with": "Nope"}).status_code == 404


def test_chat_keeps_the_thread(api):
    api.finish(api.post("/api/offers/analyze", data={"sample": QUILL}))
    job = api.finish(api.post("/api/chat", json={"question": "Which pays more?"}))
    r = job["result"]
    assert r["answer"] == "QuillPay pays more each month." and r["thread"]
    assert r["tools_used"] == ["list_offers()"]


def test_unknown_job_is_404(api):
    assert api.get("/api/jobs/nope").status_code == 404


def test_failed_job_reports_the_error(api):
    def boom(doc, on_step=None):
        raise RuntimeError("rate limited")

    api.fakes.analyze = boom
    resp = api.post("/api/offers/analyze", data={"sample": QUILL})
    job = api.app.state.jobs.wait(resp.json()["job_id"])
    assert job.status == "error" and "rate limited" in job.error
