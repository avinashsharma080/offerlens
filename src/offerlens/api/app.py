"""OfferLens web API (FastAPI). Run:  offerlens-web
(or: uvicorn offerlens.api.app:create_app --factory --reload   while developing)

A thin layer over the agents: every endpoint calls the same functions the tests cover
(analyze_offer, read_payslip, start/finish_comparison, ask, compute_in_hand...). Pydantic
models are the request/response schemas, so the interactive docs at /docs are generated
from the code.

Slow AI work (analysis, payslip reading, comparison, chat) runs as a background job:
the endpoint returns {"job_id"} at once and the browser polls GET /api/jobs/{id}.
Fast, pure-code work (in-hand calculator, payslip checks) answers directly.

The built React app (web/dist) is served at / when it exists, so one command runs it all.
"""

import calendar
import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from offerlens.agents.comparison import build_comparison_graph, finish_comparison, start_comparison
from offerlens.agents.offer import OfferAnalysis, analyze_offer
from offerlens.agents.payslip import PayslipResult, read_payslip
from offerlens.agents.qa import ask, build_qa_graph, make_tools
from offerlens.api.jobs import Job, JobRunner
from offerlens.compare import DIMENSIONS, build_facts, summarize
from offerlens.config import get_settings
from offerlens.ingest import Document, IngestError, from_text, load_document, load_path
from offerlens.payslip import (
    PayslipCheck,
    SalaryEstimate,
    check_against_offer,
    estimate_from_payslip,
)
from offerlens.samples import SAMPLE_FILES, SAMPLE_OFFERS, SAMPLE_PAYSLIPS
from offerlens.store import Store
from offerlens.tools import CTCBreakdown, InHandResult, PersonalInputs, compute_in_hand
from offerlens.usage import summary as usage_summary

FormStr = Annotated[str | None, Form()]
WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"


def safe_name(name: str) -> str:
    """Names become URL parts (/api/offers/{name}): no slashes."""
    return " ".join(name.replace("/", "-").replace("\\", "-").split()) or "Untitled"


class Services:
    """The agent functions the API calls. Tests swap these for fakes (no API key needed)."""

    analyze: Callable[..., OfferAnalysis] = staticmethod(analyze_offer)
    read_payslip: Callable[..., PayslipResult] = staticmethod(read_payslip)
    comparison_graph: Callable[[], Any] = staticmethod(build_comparison_graph)
    qa_graph: Callable[..., Any] = staticmethod(build_qa_graph)


# ---------------------------------------------------------------- request / response models

class OfferSummary(BaseModel):
    name: str
    saved_at: str | None
    salary_ok: bool          # salary extracted and verified
    stated_ctc: float | None
    red_flags: int
    cautions: int
    positives: int
    sample: bool             # one of the built-in fictional letters


class InHandRequest(BaseModel):
    ctc: CTCBreakdown
    personal: PersonalInputs = Field(default_factory=PersonalInputs)


class CompareStart(BaseModel):
    offers: list[str] = Field(min_length=2)
    personal: PersonalInputs = Field(default_factory=PersonalInputs)


class CompareFinish(BaseModel):
    thread: str
    weights: dict[str, int] = Field(default_factory=dict)


class PayslipCheckRequest(BaseModel):
    compare_with: str = "current"  # "current" = rebuild today's salary, or an offer name
    current_ctc: float | None = None
    personal: PersonalInputs = Field(default_factory=PersonalInputs)


class PayslipCheckResponse(BaseModel):
    compared_with: str
    check: PayslipCheck
    estimate: SalaryEstimate | None = None  # only for "current"


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    thread: str | None = None  # None = start a new conversation
    personal: PersonalInputs = Field(default_factory=PersonalInputs)


class JobStarted(BaseModel):
    job_id: str


# ---------------------------------------------------------------- app

def create_app(store: Store | None = None, services: Services | None = None) -> FastAPI:
    settings = get_settings()
    store = store or Store(settings.store_path)
    svc = services or Services()
    jobs = JobRunner()
    qa_saver = InMemorySaver()     # chat memory per thread (lost on restart)
    cmp_graph: list[Any] = []      # created on first comparison (needs an API key)

    app = FastAPI(title="OfferLens API", version="1.0",
                  description="Agentic offer-letter, salary and payslip analyser.")
    app.state.jobs = jobs  # tests wait on jobs through this

    def analyses() -> dict[str, OfferAnalysis]:
        return store.load_all("offer", OfferAnalysis)

    def salaries() -> dict[str, CTCBreakdown]:
        """Analysed offers first, then the built-in samples (for the calculator)."""
        mine = {n: a.ctc.ctc for n, a in analyses().items() if a.ctc is not None}
        return {**SAMPLE_OFFERS, **mine}

    def started(job: Job) -> JobStarted:
        return JobStarted(job_id=job.id)

    # ----- general

    @app.get("/api/meta")
    def meta() -> dict:
        return {
            "provider": settings.llm_provider, "model": settings.llm_model,
            "judge": settings.llm_judge, "judge_model": settings.judge_model or settings.llm_model,
            "sample_offers": list(SAMPLE_FILES), "sample_payslips": list(SAMPLE_PAYSLIPS),
            "dimensions": {k: {"label": v[0], "help": v[1]} for k, v in DIMENSIONS.items()},
        }

    @app.get("/api/usage")
    def usage() -> dict:
        return {"text": usage_summary(Path(settings.usage_log_path))}

    @app.get("/api/jobs/{job_id}", response_model=Job)
    def job_status(job_id: str) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "No such job (the server may have restarted).")
        return job

    # ----- offers

    @app.get("/api/offers", response_model=list[OfferSummary])
    def list_offers() -> list[OfferSummary]:
        when = store.saved_at("offer")
        out = []
        for name, a in analyses().items():
            ok = a.ctc is not None and not a.ctc.needs_review
            out.append(OfferSummary(
                name=name, saved_at=when.get(name), salary_ok=ok,
                stated_ctc=a.ctc.ctc.stated_ctc if a.ctc else None,
                red_flags=sum(f.kind == "red_flag" for f in a.findings),
                cautions=sum(f.kind == "caution" for f in a.findings),
                positives=sum(f.kind == "positive" for f in a.findings),
                sample=name in SAMPLE_FILES))
        return out

    @app.get("/api/offers/{name}", response_model=OfferAnalysis)
    def get_offer(name: str) -> OfferAnalysis:
        a = analyses().get(name)
        if a is None:
            raise HTTPException(404, f"No saved offer called '{name}'.")
        return a

    @app.delete("/api/offers/{name}")
    def delete_offer(name: str) -> dict:
        store.delete("offer", name)
        return {"deleted": name}

    def load(file: UploadFile | None, text: str | None, sample: str | None,
             password: str | None, samples: dict[str, Path]) -> Document:
        """Fast and synchronous, so a locked PDF or empty input fails right away."""
        try:
            if file is not None and file.filename:
                return load_document(file.file.read(), file.filename, password or None)
            if text and text.strip():
                return from_text(text)
            if sample:
                if sample not in samples:
                    raise HTTPException(404, f"Unknown sample '{sample}'.")
                return load_path(samples[sample])
        except IngestError as e:
            raise HTTPException(422, str(e)) from e
        raise HTTPException(422, "Add a file, paste the text, or pick a sample.")

    @app.post("/api/offers/analyze", response_model=JobStarted)
    def analyze(file: Annotated[UploadFile | None, File()] = None, text: FormStr = None,
                sample: FormStr = None, password: FormStr = None
                ) -> JobStarted:
        doc = load(file, text, sample, password, SAMPLE_FILES)

        def run(step):
            step("Reading the letter: salary and clauses run in parallel")
            a = svc.analyze(doc, on_step=step)
            company = a.ctc.extraction.terms.company_name if a.ctc else None
            name = safe_name(sample or company or Path(doc.source).stem)
            store.save("offer", name, a)
            return {"name": name, "analysis": a.model_dump(mode="json")}

        return started(jobs.start("analyze", run))

    # ----- calculator

    @app.get("/api/salaries", response_model=dict[str, CTCBreakdown])
    def get_salaries() -> dict[str, CTCBreakdown]:
        return salaries()

    @app.post("/api/in-hand", response_model=InHandResult)
    def in_hand(req: InHandRequest) -> InHandResult:
        return compute_in_hand(req.ctc, req.personal)

    # ----- comparison (pauses for the user's priorities: human in the loop)

    def comparison():
        if not cmp_graph:
            cmp_graph.append(svc.comparison_graph())
        return cmp_graph[0]

    @app.post("/api/compare/start", response_model=JobStarted)
    def compare_start(req: CompareStart) -> JobStarted:
        known = analyses()
        unknown = [n for n in req.offers if n not in known and n not in SAMPLE_FILES]
        if unknown:
            raise HTTPException(404, f"Analyse these first: {unknown}")

        def run(step):
            have = analyses()
            for n in req.offers:  # samples not analysed yet are analysed first
                if n not in have:
                    step(f"Analysing {n} first")
                    have[n] = svc.analyze(load_path(SAMPLE_FILES[n]), on_step=step)
                    store.save("offer", n, have[n])
            bad = [n for n in req.offers if have[n].ctc is None]
            if bad:
                raise ValueError(f"The salary couldn't be read for: {bad}")
            facts = [build_facts(n, have[n], req.personal) for n in req.offers]
            thread = uuid.uuid4().hex
            step("Waiting for your priorities")
            question = start_comparison(comparison(), facts, thread)
            return {"thread": thread, "question": question}

        return started(jobs.start("compare_start", run))

    @app.post("/api/compare/finish", response_model=JobStarted)
    def compare_finish(req: CompareFinish) -> JobStarted:
        def run(step):
            step("Scoring with your priorities, then writing the trade-offs")
            res = finish_comparison(comparison(), req.thread, req.weights)
            return {**res.model_dump(mode="json"), "verdict": summarize(res.scores)}

        return started(jobs.start("compare_finish", run))

    # ----- payslips

    @app.get("/api/payslips")
    def list_payslips() -> list[dict]:
        when = store.saved_at("payslip")
        return [{"name": n, "saved_at": when.get(n), "result": r.model_dump(mode="json")}
                for n, r in store.load_all("payslip", PayslipResult).items()]

    @app.delete("/api/payslips/{name}")
    def delete_payslip(name: str) -> dict:
        store.delete("payslip", name)
        return {"deleted": name}

    @app.post("/api/payslips/read", response_model=JobStarted)
    def payslip_read(file: Annotated[UploadFile | None, File()] = None, text: FormStr = None,
                     sample: FormStr = None, password: FormStr = None
                     ) -> JobStarted:
        files = {n: s["file"] for n, s in SAMPLE_PAYSLIPS.items()}
        doc = load(file, text, sample, password, files)

        def run(step):
            step("Reading the payslip and checking that it adds up")
            res = svc.read_payslip(doc)
            p = res.payslip
            when = (f"{calendar.month_abbr[p.pay_month]} {p.pay_year}"
                    if p and p.pay_month and p.pay_year else "")
            name = safe_name(f"{(p.company_name if p else None) or 'Payslip'} {when}")
            store.save("payslip", name, res)
            return {"name": name, "result": res.model_dump(mode="json")}

        return started(jobs.start("payslip_read", run))

    @app.post("/api/payslips/{name}/check", response_model=PayslipCheckResponse)
    def payslip_check(name: str, req: PayslipCheckRequest) -> PayslipCheckResponse:
        res = store.load_all("payslip", PayslipResult).get(name)
        if res is None or res.payslip is None:
            raise HTTPException(404, f"No readable payslip called '{name}'.")
        p = res.payslip
        if req.compare_with == "current":
            est = estimate_from_payslip(p, req.current_ctc)
            check = check_against_offer(p, est.ctc, req.personal)
            return PayslipCheckResponse(compared_with="current", check=check, estimate=est)
        ctc = salaries().get(req.compare_with)
        if ctc is None:
            raise HTTPException(404, f"No offer called '{req.compare_with}'.")
        return PayslipCheckResponse(compared_with=req.compare_with,
                                    check=check_against_offer(p, ctc, req.personal))

    # ----- chat (Q&A agent with tools)

    @app.post("/api/chat", response_model=JobStarted)
    def chat(req: ChatRequest) -> JobStarted:
        thread = req.thread or uuid.uuid4().hex

        def run(step):
            step("The agent is choosing tools")
            tools = make_tools(analyses(), req.personal,
                               store.load_all("payslip", PayslipResult))
            graph = svc.qa_graph(tools, checkpointer=qa_saver)
            return {"thread": thread, **ask(graph, req.question, thread)}

        return started(jobs.start("chat", run))

    # ----- the React app

    if WEB_DIST.exists():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            file = WEB_DIST / path
            return FileResponse(file if path and file.is_file() else WEB_DIST / "index.html")

    return app


def main() -> None:
    """`offerlens-web`: start the API (+ the built web app) at http://localhost:8000."""
    import uvicorn

    from offerlens.tracing import setup_tracing

    print(setup_tracing())
    # HOST/PORT let a host platform choose (e.g. HOST=0.0.0.0 in a container); local default
    # stays private to this computer.
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("offerlens.api.app:create_app", factory=True, host=host, port=port)
