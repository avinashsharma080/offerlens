# OfferLens

[![CI](https://github.com/avinashsharma080/offerlens/actions/workflows/ci.yml/badge.svg)](https://github.com/avinashsharma080/offerlens/actions/workflows/ci.yml)

Agentic salary & offer-letter analyzer built with **LangGraph**.

- **Offer letter analyzer**: extracts CTC, flags risky clauses (clawbacks, bonds, non-competes, notice period) with citations to the exact line.
- **Multi-offer comparison**: normalizes offers to real in-hand money, weighs them by *your* priorities, and suggests what to negotiate.
- **CTC decoder & tax**: CTC → monthly in-hand, old vs new regime.
- **Payslip check**: reads a payslip (locked PDFs too) and checks every line, and the tax
  deducted, against your offer or your current salary.
- **Ask**: a tool-using chat agent over your offers and payslips; every figure comes from code.
- **Web app**: React + TypeScript front end on a FastAPI back end.

> Results are estimates for understanding an offer, not tax-filing advice.

## Design rules
1. **The LLM never does math.** All money numbers come from tested Python tools in `src/offerlens/tools/`.
2. **Every claim needs a citation.** A critic agent rejects pros/cons not backed by text in the letter.
3. **Provider-agnostic.** Groq / Gemini (free), OpenAI / Claude (your key), or Ollama (fully local).

## Tech stack
| Layer | Now | Later |
|---|---|---|
| Agents | LangGraph, LangChain, Pydantic v2 | LangGraph checkpointer (SQLite → Postgres) |
| LLM | Groq `openai/gpt-oss-120b` (free tier, default), Ollama `qwen3:4b-instruct` (local/private) | Gemini / OpenAI / Claude via your own key |
| Document parsing | pypdf, pikepdf (locked payslips) | docling for messy/scanned PDFs |
| Backend | FastAPI, background jobs + polling | streaming via SSE |
| Frontend | React 19, TypeScript, Vite, React Router | |
| Database | SQLite (saved results) | Postgres |
| Observability | usage log (`python -m offerlens.usage`), Phoenix tracing (OpenTelemetry) | Langfuse (self-hosted) |
| Testing / evals | pytest, ruff, custom eval sets, LLM-as-judge | DeepEval |
| DevOps | venv, Git, GitHub Actions CI (Python + web build) | Docker + Compose, deploy |

## Free-tier safety
- `python -m offerlens.check` verifies your key and lists the models your key can use.
- Every LLM call is logged to `data/usage.jsonl`; run `python -m offerlens.usage` to see today's calls and tokens.
- Set `LLM_MAX_REQUESTS_PER_MINUTE` / `LLM_DAILY_REQUEST_LIMIT` / `LLM_DAILY_TOKEN_LIMIT` in `.env` and the app stops itself before the provider does.
- Don't add a credit card to Groq/Gemini while learning: without billing, going over the limit returns an error (HTTP 429) instead of a charge.

## Setup
```bash
python -m venv .venv
# Activate once per terminal:
#   cmd:       .venv\Scripts\activate.bat
#   Git Bash:  source .venv/Scripts/activate
#   macOS/Linux: source .venv/bin/activate
pip install -e ".[ollama,groq,api,dev]"   # add gemini / openai / anthropic as needed
copy .env.example .env            # then paste your API key into .env
pytest

cd web && npm ci && npm run build && cd ..   # build the web app once (Node 20+)
offerlens-web                     # API + web app at http://localhost:8000
```
While working on the front end, run `offerlens-web` and, in a second terminal,
`cd web && npm run dev` (http://localhost:5173, reloads on save; `/api` is proxied to :8000).

## Web app
FastAPI (`src/offerlens/api/`) serves a JSON API and the built React app (`web/`).
- AI work (analysing a letter, reading a payslip) runs as a **background job**: the request
  returns a job id at once, and the page polls `GET /api/jobs/{id}` to show each step as it
  finishes. A plain thread pool is enough for one user; a queue (Celery/RQ) is the next step.
- The comparison's human-in-the-loop pause maps onto two requests: `POST /api/compare/start`
  runs until LangGraph's `interrupt()` and returns the question; `POST /api/compare/finish`
  resumes the same checkpointed thread with your priorities.
- Your tax situation (regime, rent, 80C, bonus payout...) stays in the browser and is sent
  with each calculation; only analysis results are saved on the server.
- Design notes for the UI are in `web/DESIGN.md`. API tests use FastAPI's `TestClient` with
  fake services, so CI needs no key.

## Deploying (optional)
OfferLens is built to run on your own computer. If you want it online, read this first:

> **There is no login.** Anyone who has the URL can use your AI key (and its daily quota),
> and see and delete every saved offer and payslip result. Put it behind your host's access
> control (password, private network, Cloudflare Access...) or keep it private to yourself.
> Never deploy it with real salary documents for other people.

What it needs from a host:
- **One process, one worker.** Background jobs, the comparison's paused threads and chat
  memory are kept in memory, so run a single instance (no autoscaling to 2+).
- **A persistent disk** for `data/` (the SQLite file and the usage log), or results are lost
  on every restart/redeploy. Point `STORE_PATH` / `USAGE_LOG_PATH` at it if it's mounted elsewhere.
- **Secrets as environment variables**, not a committed `.env`: `LLM_PROVIDER`, `LLM_MODEL`,
  the provider key (e.g. `GROQ_API_KEY`), optionally `JUDGE_MODEL` and the
  `LLM_DAILY_*_LIMIT` caps (set them; they're what keeps a public URL from draining your quota).
- `HOST=0.0.0.0` so the server accepts outside connections, and `PORT` if the host assigns one.

**With Docker** (a starting point; not tested in CI). Save as `Dockerfile` in the repo root:
```dockerfile
# 1) build the React app
FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# 2) Python app that serves the API and the built front end
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
COPY samples/ samples/
# -e: samples/ and web/dist are found next to the source, so install in place
RUN pip install --no-cache-dir -e ".[groq,api]"
COPY --from=web /web/dist web/dist
ENV HOST=0.0.0.0 PORT=8000
EXPOSE 8000
VOLUME /app/data
CMD ["offerlens-web"]
```
```bash
docker build -t offerlens .
docker run -p 8000:8000 -v offerlens-data:/app/data -e GROQ_API_KEY=... offerlens
```
Add `.venv`, `web/node_modules`, `data` and `.env` to a `.dockerignore` so they aren't copied
into the image.

**Without Docker** (a VM or any host that runs a start command):
```bash
pip install -e ".[groq,api]"      # -e: it finds samples/ and web/dist in this folder
cd web && npm ci && npm run build && cd ..
HOST=0.0.0.0 PORT=8000 offerlens-web
```
Behind a reverse proxy (nginx, Caddy) for HTTPS, keep `HOST=127.0.0.1` and proxy to it.

Platforms that run a Dockerfile with a persistent volume (Render, Railway, Fly.io, a small
VM) fit this app. Serverless hosts (Vercel/Netlify functions, Lambda) don't: they stop the
process between requests, which loses the background jobs.

## Project layout
```
web/                 React + TypeScript front end (Vite)
src/offerlens/
  api/               FastAPI app + background job runner
  config.py          settings from .env
  llm.py             provider switch (get_llm) + rate limit + usage tracking
  check.py           python -m offerlens.check: verify key, list models
  ingest.py          PDF/text -> numbered lines (password PDFs supported)
  schemas.py         what the extractor must fill (ExtractedCTC, OfferTerms)
  validate.py        deterministic checks + feedback for retries
  critic.py          citation checker: is each quote really in the letter?
  agents/
    extraction.py    LangGraph: extract <-> validate loop
    clauses.py       LangGraph: clause analyst <-> citation critic loop
    offer.py         parent graph: both agents in parallel, then merge
  evals/
    extraction.py    python -m offerlens.evals.extraction: score vs answer key
  samples.py         answer key for the sample letters
  tools/
    tax_rules.py     slabs per financial year (verify yearly)
    tax.py           old vs new regime calculator
    salary.py        CTC breakdown -> in-hand
tests/               unit tests (no LLM needed)
samples/offers/      FICTIONAL offer letters for testing
```

## Extraction agent (Phase 1)
```
START -> extract -> validate --ok-----------------> END
            ^           |
            +--retry----+  (errors fed back to the LLM, max 3 attempts)
                        +--still wrong------------> END (flagged "needs review")
```
- The LLM copies numbers exactly as written; code converts monthly -> annual.
- The validator checks the components add up to the stated CTC, and suggests specific
  fixes (e.g. "this table is monthly").
- Malformed model output counts as a failed attempt instead of crashing.
- Eval on 3 sample letters (`python -m offerlens.evals.extraction`): 100% field accuracy
  with `groq/openai/gpt-oss-120b`, 3 runs in a row.

## Full analysis graph (Phase 2)
```
          +--> extract_ctc    (Phase 1 subgraph) ----+
START ----+                                          +--> merge --> END
          +--> review_clauses (analyze <-> critic) --+
```
- Both branches run **in parallel**; `merge` waits for both and adds deterministic
  "not stated" checks.
- **Every finding must quote the letter.** The critic (`critic.py`, plain code) finds each
  quote in the text (tolerating OCR typos and line breaks) and recomputes its line number.
  Unverifiable findings are sent back once, then **dropped, never shown**.
- Eval (`python -m offerlens.evals.clauses`): 100% recall of must-flag issues, 0 invented
  red flags on the 4 sample letters (incl. fine-print clauses: working hours, outside-work
  bans, benefit withdrawal, role changes, acceptance deadlines).
- 'Not stated' claims are checked against the salary agent's results (code).
- Letter self-consistency: 12 x monthly vs annual columns; mismatches become HR questions.
- Output ends with **Questions to ask HR**; monthly in-hand is payroll-style (tax on
  projected annual income incl. bonuses), with a warning at the 12L rebate cliff.

## Comparison graph (Phase 3)
```
START -> interview (pause) -> score -> narrate -> check --ok--> judge --> END
          interrupt()         code      LLM       code  \--retry--/
```
- `interview` calls LangGraph's `interrupt()`: the run stops, its state is saved by a
  checkpointer, and it resumes when the user submits their priorities (0-5 per dimension).
- Scoring is code (`compare.py`): 7 dimensions, relative to the other offers, weighted by
  the user's priorities. "Not stated" is neutral, never a penalty.
- The overall verdict is written by **code** from the scores (`compare.summarize`); the
  LLM only writes pros/cons/negotiation tips. It gets ready-made comparison sentences, and
  code checks every rupee figure exists in the facts AND points the right way (a real
  figure called 'higher' when it's lower is caught); otherwise retry, then a warning.
- Judge (AI): each pro/con is read against the facts; an unsupported point is set aside in
  "check these yourself" with the reason, a half-supported one gets a note. Live example:
  it removed "fewer risky clauses" when both offers had three red flags.
- Structured calls go through `llm.structured()`, which rescues valid answers a provider
  rejected for small slips (misnamed tool, dangling comma, broken wrapper, trailing junk)
  instead of paying for a retry. `LLM_MAX_RETRIES` lets clients wait out free-tier rate
  limits instead of crashing.

## Q&A agent (Phase 4) - the first true agent
```
START -> agent --tool calls--> tools --> agent ... --answer--> check --ok--> judge --> END
           \--too many steps--> stop          figures not from a tool --> agent (once)
```
- The LLM decides which tools to call: `list_offers`, `offer_details`, `what_if_pay`,
  `what_if_compare`, `income_tax`, `payslip_check`. Tools are plain, tested code, so every number comes
  from code; tool errors are sent back to the agent so it can correct itself.
- Grounding check (code): every rupee figure in the answer must appear in a tool result or
  the user's own words; otherwise one retry with feedback, then a visible warning.
- Judge (AI, a second model): reads each statement of the answer against the tool results.
  An unsupported one sends the agent back once with the reason; if it persists, the answer is
  shown with the checker's note. Fails open, like the clause judge.
- Conversation memory per chat via a checkpointer; step limit stops runaway loops.

## Payslip check
Upload a payslip (password-protected PDFs work), and check it against the offer it belongs to.
```
START -> extract -> validate --adds up--> END     then, in code: check_against_offer()
            ^          |
            +--retry---+  (earnings/deductions/net don't add up -> feedback)
```
- Two separate checks: **does the slip add up?** (a failure = the AI misread it -> retry) and
  **does it match the offer?** (a difference = a question for HR, not an AI error).
- Each line vs the offer ÷ 12 (adjusted for unpaid days): Basic, HRA, Special, PF, tax
  deducted (flagged beyond ±30% of the payroll-style estimate), unexplained deductions.
- **After appraisals** (offer letter out of date): "Compare with: My current salary" rebuilds
  today's salary from the payslip (pay × 12 + employer PF + 4.81% gratuity). Enter the total
  CTC from your latest revision letter and the rest is treated as the bonus target; then tax
  deducted is checked against the tax on your *current* salary. On the samples, payslip + total
  CTC recovers the offer's bonus target to the rupee.
- **Whole-year tax from YTD columns**: when a slip shows year-to-date tax and bonus, the check
  compares tax due on (pay × 12 + bonus already paid) with tax deducted so far + remaining
  months. A bonus paid earlier raises later months' tax, which a month-by-month check wrongly
  flags as over-deduction.
- Eval (`python -m offerlens.evals.payslip`): 100% field accuracy on both models, and exactly
  the planted problems flagged on the fictional samples.

## LLM-as-judge (clause review)
Code (`critic.py`) proves a quote **exists**; it can't tell whether the quote **supports** the
claim (real case: "Positive: remote work" quoting "This role is based in the office").
`judge.py` adds one narrow AI call that reads every claim next to its quote and surrounding
lines and answers yes / partly / no:
- **yes** kept; **partly** kept with the checker's note; **no** set aside in "check these
  yourself" with the reason (never silently deleted).
- **Fails open**: if the judge errors or skips a claim, findings are kept unchanged.
- Eval with labelled right/wrong claims (`python -m offerlens.evals.judge`): 16/16 on both
  gpt-oss-120b and gpt-oss-20b (7/7 wrong claims caught, 0/9 false alarms). Default judge:
  `JUDGE_MODEL=openai/gpt-oss-20b` (cheaper, own quota, a different model checking the main
  one). About +20% tokens per analysis; `LLM_JUDGE=false` turns it off.

## Saved results
Analysed offers and payslip results are saved to `data/offerlens.db` (SQLite, part of Python,
git-ignored) and come back after a restart: they're listed on the Offers and Payslip pages,
so you don't pay for another analysis, and can be deleted there. Only results are stored, not
the letters or payslips themselves.

## Tracing (optional)
See every graph step, AI call (prompt, answer, tokens, timing) and tool call in a local UI.
```bash
pip install -e ".[trace]"     # once
phoenix serve                 # second terminal -> http://localhost:6006
```
Then set `OBSERVABILITY=phoenix` in `.env` and restart the app. Off by default; if Phoenix
isn't running, the app works normally and says so when the server starts.
- `tracing.py` uses plain **OpenTelemetry** (an open standard) plus OpenInference's
  LangChain instrumentor, so agent code is unchanged and another backend (e.g. Langfuse) can
  receive the same traces by changing the endpoint.
- Traces contain the letter text. Phoenix runs locally, so they stay on your machine.

## Roadmap
- [x] Project setup, provider switch
- [x] CTC / tax calculator tools + tests
- [x] Offer letter extraction agent + validation loop + eval
- [x] Clause-risk agent with citations + critic loop + eval
- [x] Multi-offer comparison + priority interview (human-in-the-loop)
- [x] Q&A agent with tools (what-ifs, comparisons, tax)
- [x] Payslip parser + check against the offer
- [x] Evals, tracing (Phoenix, OpenTelemetry), LLM-as-judge on clauses, chat and comparison
- [x] FastAPI + React web app (replaced the Streamlit prototype)
- [ ] v2: expense tracker from Gmail transactions
