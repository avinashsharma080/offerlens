"""OfferLens prototype UI.  Run:  streamlit run app/streamlit_app.py"""

import re
import time
import uuid
from pathlib import Path

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver

from offerlens.agents.comparison import (
    ComparisonResult,
    build_comparison_graph,
    finish_comparison,
    start_comparison,
)
from offerlens.agents.extraction import ExtractionResult
from offerlens.agents.offer import OfferAnalysis, analyze_offer
from offerlens.agents.payslip import PayslipResult, read_payslip
from offerlens.agents.qa import ask, build_qa_graph, make_tools
from offerlens.compare import DIMENSIONS, build_facts, summarize
from offerlens.config import get_settings
from offerlens.ingest import IngestError, from_text, load_document, load_path
from offerlens.payslip import check_against_offer, estimate_from_payslip
from offerlens.samples import SAMPLE_FILES, SAMPLE_OFFERS, SAMPLE_PAYSLIPS
from offerlens.store import Store
from offerlens.tools import CTCBreakdown, InHandResult, PersonalInputs, compute_in_hand
from offerlens.tracing import setup_tracing
from offerlens.usage import summary

st.set_page_config(page_title="OfferLens", page_icon="📄", layout="wide",
                   initial_sidebar_state="collapsed")
settings = get_settings()
tracing_status = setup_tracing()  # no-op unless OBSERVABILITY=phoenix
store = Store(settings.store_path)  # saved results survive restarts (data/offerlens.db)
if "analyses" not in st.session_state:
    # First run of this browser session: start from what was saved before
    st.session_state.analyses = store.load_all("offer", OfferAnalysis)  # name -> OfferAnalysis
    saved_slips = store.load_all("payslip", PayslipResult)
    if saved_slips:  # show the most recently read payslip again
        st.session_state.payslip_result = list(saved_slips.values())[-1].model_dump()
else:
    # Results saved before a code reload are instances of the OLD classes (missing new
    # fields). Round-trip them through the current schema; drop any that no longer fit.
    fresh = {}
    for name, res in st.session_state.analyses.items():
        try:
            fresh[name] = OfferAnalysis.model_validate(res.model_dump())
        except Exception:  # noqa: BLE001, S112 - stale result from an older app version
            continue  # dropped; the user can re-analyze
    st.session_state.analyses = fresh

CTC_LABELS = {
    "basic": "Basic",
    "hra": "HRA",
    "special_allowance": "Special allowance",
    "other_allowances": "Other allowances",
    "employee_pf_in_ctc": "Your PF (listed in CTC)",
    "employer_pf": "Employer PF",
    "gratuity": "Gratuity",
    "insurance": "Insurance",
    "variable_pay_target": "Variable (target)",
    "joining_bonus": "Joining bonus (one-time)",
    "esop_annual_value": "ESOPs / yr (not cash)",
}
TERM_LABELS = {
    "role_title": "Role",
    "location": "Location",
    "work_mode": "Work mode",
    "notice_period_days": "Notice period (days)",
    "probation_months": "Probation (months)",
    "joining_bonus_clawback_months": "Joining-bonus clawback (months)",
    "service_bond_months": "Service bond (months)",
    "service_bond_amount": "Bond recovery amount",
    "non_compete_months": "Non-compete (months)",
    "non_solicit_months": "Non-solicit (months)",
    "esop_units": "ESOP units",
    "esop_vesting_years": "ESOP vesting (years)",
    "esop_cliff_months": "ESOP cliff (months)",
    "annual_leave_days": "Annual leave (days)",
}


def all_offers() -> dict[str, CTCBreakdown]:
    """Analysed offers first, then the built-in samples."""
    analysed = {
        name: a.ctc.ctc for name, a in st.session_state.analyses.items() if a.ctc is not None
    }
    merged = {**analysed, **SAMPLE_OFFERS}
    # Streamlit's hot reload can leave objects built by not-yet-reloaded modules (old class
    # versions); re-validating gives every offer the current fields.
    return {name: CTCBreakdown.model_validate(o.model_dump()) for name, o in merged.items()}


def md_table(rows: list[tuple[str, str]], head: tuple[str, str]) -> str:
    lines = [f"| {head[0]} | {head[1]} |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines)


KIND_STYLE = {
    "red_flag": ("🚩", "Red flags"),
    "caution": ("⚠️", "Worth checking"),
    "missing_info": ("❓", "Not stated in the letter"),
    "positive": ("✅", "In your favour"),
}


def show_in_hand(r: InHandResult) -> None:
    """Monthly in-hand the way payroll does it: tax on projected annual income (bonuses
    included) is deducted evenly every month."""
    m1, m2, m3 = st.columns(3)
    m1.metric("Monthly in-hand (year 1)", inr(r.monthly_in_hand),
              help="Payroll deducts tax every month on your projected annual income, "
              "including expected bonuses - so bonuses lower each payslip.")
    m2.metric("First-year take-home", inr(r.first_year_take_home),
              help="Everything you receive in year 1, incl. expected variable and joining "
              "bonus, after PF, professional tax and income tax.")
    m3.metric(f"Tax, year 1 ({r.regime} regime)", inr(r.annual_tax_total))
    st.caption(
        f"Monthly from year 2 (no joining bonus): **{inr(r.monthly_in_hand_year2)}** · "
        f"if no bonus is paid at all: **{inr(r.monthly_in_hand_no_bonus)}** · "
        f"tax from year 2: {inr(r.annual_tax_year2)}"
    )
    st.caption("Pay rent, invest in 80C or expect less bonus? Open **⚙️ Tax settings** "
               "(the **>** arrow at the top-left) to fine-tune these figures.")
    if r.bonus_tax_note:
        st.warning("💸 " + r.bonus_tax_note.replace("Rs ", "₹"))


def show_salary(res: ExtractionResult, personal: PersonalInputs) -> None:
    for w in res.report.warnings:
        st.info(w)

    ctc_rows = [(lbl, inr(getattr(res.ctc, f))) for f, lbl in CTC_LABELS.items()
                if getattr(res.ctc, f)]
    ctc_rows.append(("**Sum of components**", f"**{inr(res.ctc.computed_ctc)}**"))
    if res.ctc.stated_ctc:
        ctc_rows.append(("**CTC in letter**", f"**{inr(res.ctc.stated_ctc)}**"))
    if res.ctc.variable_pay_target:
        ctc_rows.append(("Guaranteed CTC (without variable pay)",
                         inr(res.ctc.guaranteed_ctc)))

    term_rows = []
    for f, lbl in TERM_LABELS.items():
        v = getattr(res.extraction.terms, f)
        if v is None or v == "unspecified":
            continue
        term_rows.append((lbl, inr(v) if f == "service_bond_amount" else str(v)))

    col_a, col_b = st.columns(2)
    col_a.markdown(md_table(ctc_rows, ("Component (annual)", "₹")))
    col_b.markdown(md_table(term_rows, ("Term", "Value")) if term_rows else "_No terms found_")

    show_in_hand(compute_in_hand(res.ctc, personal))

    if res.extraction.notes:
        st.markdown("**Agent notes**\n" + "\n".join(f"- {n}" for n in res.extraction.notes))


def show_comparison(res: ComparisonResult) -> None:
    scores = res.scores
    st.markdown("**Fit with your priorities** (0–100, relative to the other offers)")
    for i, s in enumerate(scores.ranking):
        st.progress(min(1.0, s.total / 100), text=f"{'🥇 ' if i == 0 else ''}{s.name} — {s.total:.0f}")

    names = [s.name for s in scores.ranking]
    by_name = {s.name: s for s in scores.ranking}
    md = ["| Dimension | Your weight | " + " | ".join(names) + " |",
          "|---|:-:|" + ":-:|" * len(names)]
    for dim, (label, _help) in DIMENSIONS.items():
        cells = []
        for n in names:
            if n in scores.unknowns.get(dim, []):
                cells.append("not stated")
            else:
                v = f"{by_name[n].by_dimension[dim]:.0f}"
                cells.append(f"**{v}** ✓" if n in scores.best_per_dimension.get(dim, []) else v)
        md.append(f"| {label} | {scores.weights[dim]} | " + " | ".join(cells) + " |")
    st.markdown("\n".join(md))
    st.caption("Scores are computed by code from the extracted terms. ✓ = best on that "
               "dimension. 'Not stated' counts as neutral, not as a penalty.")
    st.info(summarize(scores))  # written by code, so it always matches the scores

    n = res.narrative
    if n is None:
        st.warning("The explanation couldn't be generated; the scores above still stand.")
        return
    if res.number_issues:
        st.warning("The explanation below may contain figures that aren't from your letters "
                   "(trust the tables instead): " + " ".join(res.number_issues))
    cols = st.columns(len(n.offers) or 1)
    for col, o in zip(cols, n.offers, strict=False):
        with col, st.container(border=True):
            st.markdown(f"**{o.name}**")
            if o.pros:
                st.markdown("✅ " + "\n\n✅ ".join(o.pros))
            if o.cons:
                st.markdown("⚠️ " + "\n\n⚠️ ".join(o.cons))
            if o.negotiate:
                st.markdown("**Negotiate**\n" + "\n".join(f"- {x}" for x in o.negotiate))
    for c in n.caveats:
        st.caption("ℹ️ " + c)
    with st.expander("Comparison agent log"):
        st.code("\n".join(res.log))


def show_clauses(analysis: OfferAnalysis) -> None:
    st.markdown("### Clause review")
    if analysis.summary:
        st.caption(analysis.summary)
    if not analysis.findings:
        st.info("No clause findings.")
    for kind, (icon, heading) in KIND_STYLE.items():
        group = [f for f in analysis.findings if f.kind == kind]
        if not group:
            continue
        st.markdown(f"**{icon} {heading} ({len(group)})**")
        for f in group:
            with st.container(border=True):
                st.markdown(f"**{f.title}** — {f.explanation}")
                if f.quote:
                    st.markdown(f"> *L{f.line}:* “{f.quote}”")
                if f.ask_hr:
                    st.caption(f"💬 Ask HR: {f.ask_hr}")
    doubted = len(analysis.dropped) + len(analysis.judged_out)
    if doubted:
        # Not shown as findings, but never silently hidden: scanned letters can garble a real
        # clause, and a checker can be wrong too.
        with st.expander(f"🔍 {doubted} finding(s) set aside — check these yourself"):
            if analysis.judged_out:
                st.caption(
                    "**The checker doesn't think the letter supports these.** A second AI "
                    "compared each claim with the exact text it quotes. Read the quote yourself."
                )
                for j in analysis.judged_out:
                    f = j.finding
                    st.markdown(f"- **{f.title}** — {f.explanation}  \n  _Quote (L{f.line}):_ "
                                f"“{f.quote}”  \n  _Checker:_ {j.reason}")
            if analysis.dropped:
                st.caption(
                    "**Quotes not found in the letter.** They may be made up, or the letter's "
                    "text may be garbled (common with scanned PDFs). Look in the original."
                )
                for f in analysis.dropped:
                    st.markdown(f"- **{f.title}** — {f.explanation}  \n  _AI's quote:_ "
                                f"“{f.quote or 'none given'}”")

    if analysis.hr_questions:
        st.markdown("### 💬 Questions to ask HR before signing")
        st.markdown("\n".join(f"{i}. {q}" for i, q in enumerate(analysis.hr_questions, 1)))
        with st.expander("Copy as text"):
            st.code("\n".join(f"{i}. {q}" for i, q in enumerate(analysis.hr_questions, 1)),
                    language=None)


def inr(x: float) -> str:
    """Indian digit grouping: 1234567 -> ₹12,34,567"""
    neg, x = x < 0, abs(round(x))
    s = str(x)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
        s = f"{head},{tail}"
    return f"{'-' if neg else ''}₹{s}"


# ---------------- sidebar ----------------
# Hidden by default (see set_page_config): only matters once you look at pay and tax.
with st.sidebar:
    st.header("⚙️ Tax settings")
    st.caption(
        "**Optional — the defaults are fine to start.** These are facts about *you* that an "
        "offer letter can't know. They fine-tune the in-hand pay and tax shown in every tab "
        "(mostly the old regime)."
    )
    st.caption("Changes apply instantly — there's no Save button. Type a value and press "
               "Enter, or move the slider.")
    personal = PersonalInputs(
        monthly_rent=st.number_input(
            "Monthly rent (₹)", 0, step=1000, value=0,
            help="Rent you pay. Lets you claim HRA exemption — old regime only.",
        ),
        metro_city=st.checkbox(
            "Metro city (for HRA)", value=True,
            help="Metro: HRA cap is 50% of basic, elsewhere 40%. Traditionally Delhi, Mumbai, "
            "Kolkata, Chennai; newer rules may add cities like Bengaluru — verify for your year.",
        ),
        extra_80c=st.number_input(
            "80C beyond PF (₹/yr)", 0, 150_000, step=5000, value=0,
            help="ELSS, PPF, LIC, home-loan principal… Your own PF is already counted. "
            "Max 1.5L total — old regime only.",
        ),
        section_80d=st.number_input(
            "Health insurance 80D (₹/yr)", 0, step=1000, value=0,
            help="Premium you pay yourself for health insurance — old regime only.",
        ),
        variable_payout_pct=st.slider(
            "Bonus you expect to actually get (% of target)", 0, 150, 80, step=5,
            help="CTC includes the bonus TARGET, but the payout depends on ratings and company "
            "results: it can be below 100% or, with a strong rating, above it. For a new offer "
            "~80% is a realistic guess; for your current job use what you've actually been "
            "getting. Changes year-1 take-home and the tax deducted each month; the 'if no "
            "bonus is paid' figure stays the same.",
        )
        / 100,
    )
    st.divider()
    st.caption("Estimates only — not tax-filing advice.")
    st.caption(f"AI model: **{settings.llm_provider} / {settings.llm_model}**")
    st.caption(tracing_status)

tab_an, tab_calc, tab_cmp, tab_pay, tab_llm = st.tabs(
    ["Analyze offer", "CTC → In-hand", "Compare offers", "Check payslip", "Ask about your offers"]
)

# ---------------- analyze (extraction agent) ----------------
with tab_an:
    st.markdown("**1.** Choose a sample letter, upload your PDF, or paste the text  →  "
                "**2.** click **Analyze**  →  **3.** read the salary, clause review and "
                "questions for HR below.")
    saved_when = store.saved_at("offer")
    if st.session_state.analyses:
        with st.expander(f"💾 Saved offers ({len(st.session_state.analyses)}) — open one "
                         "without re-analysing"):
            st.caption("Saved on this computer only (data/offerlens.db). The letters "
                       "themselves aren't stored, just the results.")
            for i, name in enumerate(list(st.session_state.analyses)):
                c_name, c_open, c_del = st.columns([6, 1, 1], vertical_alignment="center")
                c_name.markdown(f"**{name}**  \n"
                                f"<small>saved {saved_when.get(name, 'this session')}</small>",
                                unsafe_allow_html=True)
                if c_open.button("Open", key=f"open_{i}"):
                    st.session_state.last_analysis = name
                    st.rerun()
                if c_del.button("Delete", key=f"del_{i}"):
                    store.delete("offer", name)
                    st.session_state.analyses.pop(name, None)
                    if st.session_state.get("last_analysis") == name:
                        st.session_state.last_analysis = None
                    st.rerun()
    st.caption(
        f"An agent reads the letter with **{settings.llm_provider} / {settings.llm_model}**, "
        "and plain code checks that the numbers add up. If they don't, the agent retries "
        "with the error as feedback."
    )
    if settings.llm_provider != "ollama":
        st.caption(
            f"🔒 The letter's text is sent to {settings.llm_provider}. For documents you want "
            "to keep fully private, set LLM_PROVIDER=ollama in .env."
        )

    src = st.radio("Letter", ["Sample letter", "Upload PDF / text", "Paste text"], horizontal=True)
    upload, password, pasted, sample = None, None, "", None
    if src == "Upload PDF / text":
        upload = st.file_uploader("Offer letter", type=["pdf", "txt", "md"])
        password = st.text_input("PDF password (only if it's locked)", type="password") or None
    elif src == "Paste text":
        pasted = st.text_area("Paste the full offer letter text", height=250)
    else:
        sample = st.selectbox("Fictional sample", list(SAMPLE_FILES))

    if st.button("Analyze", type="primary"):
        doc = None
        try:
            if upload is not None:
                doc = load_document(upload.getvalue(), upload.name, password)
            elif pasted.strip():
                doc = from_text(pasted)
            elif sample:
                doc = load_path(SAMPLE_FILES[sample])
            else:
                st.warning("Add a letter first.")
        except IngestError as e:
            st.error(str(e))

        if doc is not None:
            with st.status("Two agents running in parallel: salary + clauses…",
                           expanded=True) as status:
                try:
                    analysis = analyze_offer(doc, on_step=status.write)
                except Exception as e:  # noqa: BLE001 - provider/budget errors shown in UI
                    status.update(label="Analysis failed", state="error")
                    st.error(f"{type(e).__name__}: {e}")
                else:
                    res = analysis.ctc
                    review = res is None or res.needs_review
                    status.update(
                        label="Done" + (" — salary needs your review" if review else ""),
                        state="error" if review else "complete",
                        expanded=False,
                    )
                    company = res.extraction.terms.company_name if res else None
                    name = company or Path(doc.source).stem
                    st.session_state.analyses[name] = analysis
                    store.save("offer", name, analysis)
                    st.session_state.last_analysis = name

    last = st.session_state.get("last_analysis")
    if last in st.session_state.analyses:
        analysis: OfferAnalysis = st.session_state.analyses[last]
        res = analysis.ctc
        st.subheader(last)
        if res is None:
            st.error(f"Salary extraction failed: {analysis.ctc_error} Clause review is below.")
        elif res.needs_review:
            st.warning(
                f"The numbers still didn't add up after {res.attempts} attempts. Check them "
                "against the letter in the 'CTC → In-hand' tab:\n\n- "
                + "\n- ".join(res.report.errors)
            )
        else:
            st.success(f"Breakup verified: it adds up to the CTC in the letter "
                       f"({res.attempts} attempt(s)).")
        if res is not None:
            show_salary(res, personal)
        show_clauses(analysis)
        st.caption(f"'{last}' is now available in the calculator and comparison tabs.")
        with st.expander("Agent log"):
            st.code("\n".join(analysis.log))

# ---------------- calculator ----------------
with tab_calc:
    offers = all_offers()
    preset = st.selectbox("Start from", ["Blank", *offers])
    base = offers.get(preset) or CTCBreakdown(basic=600_000)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Monthly salary parts (annual ₹)**")
        basic = st.number_input("Basic", 0, value=int(base.basic), step=10_000, key=f"b{preset}")
        hra = st.number_input("HRA", 0, value=int(base.hra), step=10_000, key=f"h{preset}")
        special = st.number_input(
            "Special allowance", 0, value=int(base.special_allowance), step=10_000, key=f"s{preset}"
        )
        other = st.number_input(
            "Other allowances", 0, value=int(base.other_allowances), key=f"o{preset}"
        )
    with c2:
        st.markdown("**Employer costs (not in hand)**")
        epf = st.number_input("Employer PF", 0, value=int(base.employer_pf), key=f"p{preset}")
        grat = st.number_input("Gratuity", 0, value=int(base.gratuity), key=f"g{preset}")
        ins = st.number_input("Insurance", 0, value=int(base.insurance), key=f"i{preset}")
    with c3:
        st.markdown("**Variable / one-time**")
        var = st.number_input(
            "Variable (target)", 0, value=int(base.variable_pay_target), key=f"v{preset}"
        )
        jb = st.number_input("Joining bonus", 0, value=int(base.joining_bonus), key=f"j{preset}")
        stated = st.number_input(
            "CTC written in letter", 0, value=int(base.stated_ctc or 0), key=f"c{preset}"
        )

    ctc = CTCBreakdown(
        basic=basic, hra=hra, special_allowance=special, other_allowances=other,
        employee_pf_in_ctc=base.employee_pf_in_ctc, employer_pf=epf, gratuity=grat, insurance=ins, variable_pay_target=var,
        joining_bonus=jb, esop_annual_value=base.esop_annual_value, stated_ctc=stated or None,
    )
    r = compute_in_hand(ctc, personal)

    st.divider()
    show_in_hand(r)
    st.caption(f"Never reaches your bank (employer PF, gratuity, insurance, ESOPs): "
               f"{inr(r.non_cash_ctc)} a year")

    saved = r.other_regime_tax_total - r.annual_tax_total
    st.info(f"**{r.regime.title()} regime** is better for you — saves {inr(saved)} a year.")
    if r.ctc_mismatch:
        st.warning(
            f"The breakup adds up to {inr(ctc.computed_ctc)}, but the letter says {inr(stated)} "
            f"(difference {inr(r.ctc_mismatch)}). Ask HR what's missing."
        )

# ---------------- comparison ----------------
with tab_cmp:
    st.caption("Same assumptions (sidebar) applied to every offer.")
    offers = all_offers()
    analysed = [n for n, a in st.session_state.analyses.items() if a.ctc is not None]
    chosen = st.multiselect(
        "Offers to compare",
        list(offers),
        default=analysed if len(analysed) >= 2 else list(SAMPLE_OFFERS)[:2],
    )
    rows = {
        "Stated CTC": lambda o, r: o.stated_ctc,
        "Monthly in-hand (year 1)": lambda o, r: r.monthly_in_hand,
        "Monthly from year 2": lambda o, r: r.monthly_in_hand_year2,
        "Monthly if no bonus paid": lambda o, r: r.monthly_in_hand_no_bonus,
        "First-year take-home": lambda o, r: r.first_year_take_home,
        "Tax (yr 1)": lambda o, r: r.annual_tax_total,
        "Employer PF": lambda o, r: o.employer_pf,
        "Joining bonus": lambda o, r: o.joining_bonus,
        "ESOPs / yr (not cash)": lambda o, r: o.esop_annual_value,
    }
    if not chosen:
        st.info("Pick at least one offer.")
    else:
        results = {name: compute_in_hand(offers[name], personal) for name in chosen}
        names = list(results)
        md = ["| | " + " | ".join(f"**{n}**" for n in names) + " |",
              "|---" * (len(names) + 1) + "|"]
        for label, f in rows.items():
            cells = [inr(f(offers[n], results[n]) or 0) for n in names]
            md.append(f"| {label} | " + " | ".join(cells) + " |")
        st.markdown("\n".join(md))
        best = max(results, key=lambda n: results[n].monthly_in_hand_no_bonus)
        st.success(f"Highest guaranteed monthly in-hand: **{best}**")

    # ----- Phase 3: comparison by YOUR priorities (graph pauses for the interview) -----
    st.divider()
    st.markdown("### Which offer fits *you*?")
    full = [n for n in chosen if n in analysed]
    # Selected sample letters that haven't been through the clause review yet
    missing = [n for n in chosen if n not in analysed and n in SAMPLE_FILES]
    if len(chosen) < 2:
        st.info("Pick at least two offers above to compare them by what matters to you.")
    elif missing:
        st.caption(
            f"This also compares notice periods, bonds and red flags, so {len(missing)} of the "
            "selected offers will be analysed first (about 5–8k tokens each). An agent then asks "
            "what matters to you, scores the offers with plain code, and explains the trade-offs."
        )
        if st.button(f"Compare {len(chosen)} offers", type="primary", key="cmp_go_analyze"):
            failed = []
            with st.status(f"Analysing {len(missing)} offer(s)…", expanded=True) as status:
                for n in missing:
                    status.write(f"Analysing {n}…")
                    try:
                        a = analyze_offer(load_path(SAMPLE_FILES[n]))
                    except Exception as e:  # noqa: BLE001 - provider/budget errors shown in UI
                        failed.append(f"{n}: {type(e).__name__}: {e}")
                        break
                    if a.ctc is None:
                        failed.append(f"{n}: the salary couldn't be read")
                        continue
                    st.session_state.analyses[n] = a  # keyed by the name you selected
                    store.save("offer", n, a)
                status.update(label="Analysis finished" if not failed else "Analysis stopped",
                              state="error" if failed else "complete")
            if failed:
                st.error("Couldn't analyse: " + "; ".join(failed))
            else:
                st.session_state.cmp_autostart = True  # go straight to the priority questions
                st.rerun()
    else:
        cmp = st.session_state.get("cmp")
        if cmp and cmp["names"] != full:  # selection changed: start over
            cmp = st.session_state.cmp = None

        if cmp is None:
            st.caption("An agent will ask what matters to you, score the offers with plain "
                       "code, then explain the trade-offs.")
            start = st.session_state.pop("cmp_autostart", False)
            if st.button(f"Compare {len(full)} offers", type="primary", key="cmp_go") or start:
                if "cmp_graph" not in st.session_state:
                    st.session_state.cmp_graph = build_comparison_graph()
                facts = [build_facts(n, st.session_state.analyses[n], personal) for n in full]
                thread = uuid.uuid4().hex
                # Runs until the graph's interview node calls interrupt(), then returns
                question = start_comparison(st.session_state.cmp_graph, facts, thread)
                st.session_state.cmp = {"names": full, "thread": thread,
                                        "question": question, "result": None}
                st.rerun()

        elif cmp["result"] is None:  # graph is paused, waiting for the user's answers
            q = cmp["question"]
            with st.form("priorities"):
                st.markdown(f"**{q['question']}**")
                cols = st.columns(2)
                answers = {}
                for i, (key, d) in enumerate(q["dimensions"].items()):
                    answers[key] = cols[i % 2].slider(d["label"], 0, 5, q["default"],
                                                      help=d["help"], key=f"w_{key}")
                go = st.form_submit_button("Show my comparison", type="primary")
            if go:
                with st.spinner("Scoring and writing the explanation…"):
                    try:
                        result = finish_comparison(st.session_state.cmp_graph, cmp["thread"],
                                                   answers)
                    except Exception as e:  # noqa: BLE001 - provider/budget errors shown in UI
                        st.error(f"{type(e).__name__}: {e}")
                    else:
                        cmp["result"] = result.model_dump()
                        st.rerun()

        else:
            show_comparison(ComparisonResult.model_validate(cmp["result"]))
            if st.button("Change my priorities"):
                st.session_state.cmp = None
                st.rerun()

# ---------------- payslip check ----------------
with tab_pay:
    st.markdown("**1.** Choose a sample payslip, upload yours, or paste its text  →  **2.** click "
                "**Read payslip**  →  **3.** pick the offer it belongs to and see what matches.")
    psrc = st.radio("Payslip", ["Sample payslip", "Upload PDF / text", "Paste text"],
                    horizontal=True, key="pay_src")
    pupload, ppassword, ppasted, psample = None, None, "", None
    if psrc == "Upload PDF / text":
        pupload = st.file_uploader("Payslip", type=["pdf", "txt", "md"], key="pay_file")
        ppassword = st.text_input(
            "PDF password (only if it's locked)", type="password", key="pay_pw",
            help="Many payslips are locked with a PAN- or birth-date-based password. It's used "
                 "only to open the file on this computer.") or None
    elif psrc == "Paste text":
        ppasted = st.text_area("Paste the payslip text", height=200, key="pay_text")
    else:
        psample = st.selectbox("Fictional sample", list(SAMPLE_PAYSLIPS), key="pay_sample")

    if st.button("Read payslip", type="primary", key="pay_go"):
        pdoc = None
        try:
            if pupload is not None:
                pdoc = load_document(pupload.getvalue(), pupload.name, ppassword)
            elif ppasted.strip():
                pdoc = from_text(ppasted, "pasted payslip")
            elif psample:
                pdoc = load_path(SAMPLE_PAYSLIPS[psample]["file"])
            else:
                st.warning("Add a payslip first.")
        except IngestError as e:
            st.error(str(e))
        if pdoc is not None:
            with st.spinner("Reading the payslip…"):
                try:
                    pres = read_payslip(pdoc)
                except Exception as e:  # noqa: BLE001 - provider/budget errors shown in UI
                    st.error(f"{type(e).__name__}: {e}")
                else:
                    st.session_state.payslip_result = pres.model_dump()
                    st.session_state.payslip_offer_hint = (
                        SAMPLE_PAYSLIPS[psample]["offer"] if psample else None)
                    slip = pres.payslip
                    label = (f"{slip.company_name or 'Payslip'} "
                             f"{slip.pay_month or '?'}/{slip.pay_year or '?'}"
                             if slip else pdoc.source)
                    store.save("payslip", label, pres)

    saved = st.session_state.get("payslip_result")
    if saved:
        pres = PayslipResult.model_validate(saved)
        ps = pres.payslip
        if ps is None:
            st.error("The payslip couldn't be read. Try pasting its text instead.")
        else:
            when = (f"{ps.pay_month:02d}/{ps.pay_year}" if ps.pay_month and ps.pay_year else "")
            st.subheader(f"{ps.company_name or 'Payslip'} {when}".strip())
            if pres.needs_review:
                st.warning("The payslip's own numbers didn't add up after "
                           f"{pres.attempts} attempts, so check these figures against it:\n\n- "
                           + "\n- ".join(pres.report.errors))
            else:
                st.success(f"Read and verified: earnings, deductions and net pay add up "
                           f"({pres.attempts} attempt(s)).")
            for w in pres.report.warnings:
                st.info(w)

            offers = all_offers()
            hint = st.session_state.get("payslip_offer_hint")
            current = "My current salary (no offer letter needed)"
            options = [current, *offers, "Don't compare"]
            choice = st.selectbox(
                "Compare with", options,
                index=options.index(hint) if hint in options else 0, key="pay_offer",
                help="After appraisals your offer letter is out of date: use 'My current "
                     "salary' to check this payslip against itself and your latest CTC.")

            def show_check(check, expected_label: str, skip_components: bool = False) -> None:
                icon = {"ok": "✅", "differs": "⚠️", "info": "ℹ️"}
                md = [f"| | Item | {expected_label} | Payslip | Note |", "|:-:|---|--:|--:|---|"]
                for line in check.lines:
                    if skip_components and line.item in ("Basic", "HRA", "Special allowance"):
                        continue  # rebuilt from this very payslip: always equal
                    exp = inr(line.expected) if line.expected is not None else "—"
                    act = inr(line.actual) if line.actual is not None else "—"
                    md.append(f"| {icon[line.status]} | {line.item} | {exp} | {act} | {line.note} |")
                st.markdown("\n".join(md))
                if check.problems:
                    st.warning(f"{len(check.problems)} thing(s) look off.")
                else:
                    st.success("Nothing looks off on this payslip.")
                if check.hr_questions:
                    st.markdown("### 💬 Questions for HR / payroll")
                    st.markdown("\n".join(f"{i}. {q}" for i, q in
                                          enumerate(check.hr_questions, 1)))

            if choice == current:
                stated = st.number_input(
                    "Your current annual CTC (from your latest appraisal / revision letter)",
                    0, step=1000, value=0, key="pay_ctc",
                    help="Optional. Without it we can't tell what your bonus target is, so the "
                         "tax estimate leaves the bonus out.")
                est = estimate_from_payslip(ps, stated or None)
                rows = [
                    ("Fixed pay (this month's regular pay × 12)", inr(est.fixed_annual)),
                    ("Employer PF (assumed equal to your PF)", inr(est.employer_pf)),
                    ("Gratuity (4.81% of basic)", inr(est.gratuity)),
                    ("**Estimated CTC without bonus**", f"**{inr(est.estimated_without_bonus)}**"),
                ]
                if est.stated_ctc:
                    rows.append(("Your CTC (as entered)", inr(est.stated_ctc)))
                if est.remainder is not None and est.remainder >= 0:
                    rows.append(("**Rest of your CTC → likely yearly bonus target**",
                                 f"**{inr(est.remainder)}**"))
                st.markdown("#### Your salary, rebuilt from this payslip")
                st.markdown(md_table(rows, ("", "Per year")))
                for w in est.warnings:
                    st.warning(w)
                with st.expander("Assumptions"):
                    st.markdown("\n".join(f"- {a}" for a in est.assumptions))
                st.markdown("#### Is the right tax being deducted?")
                show_check(check_against_offer(ps, est.ctc, personal),
                           "Expected (current salary)", skip_components=True)
                st.caption("Expected tax = the yearly tax on the salary above (incl. the bonus "
                           "target, using your ⚙️ Tax settings) ÷ 12. Tax deducted can differ by "
                           "±30% for normal reasons (declarations, mid-year changes), so only "
                           "bigger gaps are flagged.")
            elif choice != "Don't compare":
                show_check(check_against_offer(ps, offers[choice], personal),
                           "Offer says (this month)")
                st.caption("Expected figures come from the offer ÷ 12 (adjusted for unpaid days) "
                           "and the tax calculator, using your ⚙️ Tax settings. Tax deducted can "
                           "differ by ±30% for normal reasons, so only bigger gaps are flagged.")
        with st.expander("Agent log"):
            st.code("\n".join(pres.log))

# ---------------- Q&A agent (Phase 4) ----------------
with tab_llm:
    if "chat" not in st.session_state:
        st.session_state.chat = []  # list of {"role", "content", "tools", "meta", "warn"}
        st.session_state.qa_saver = InMemorySaver()  # conversation memory per thread
        st.session_state.qa_thread = uuid.uuid4().hex

    loaded = list(st.session_state.analyses)
    top_l, top_r = st.columns([4, 1])
    top_l.caption(
        f"An agent with tools over your analysed offers ({len(loaded)} loaded"
        + (f": {', '.join(loaded)}" if loaded else " - analyse letters first for offer-specific "
           "answers") + f"). Model: **{settings.llm_model}**. Try: *What if QuillPay adds "
        "1 lakh to fixed pay?* or *Which offer is better if I only care about leaving easily?*"
    )
    if top_r.button("Clear chat"):
        st.session_state.chat = []
        st.session_state.qa_thread = uuid.uuid4().hex  # new conversation, no memory

    history = st.container(height=440)
    with history:
        for m in st.session_state.chat:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("warn"):
                    st.warning(m["warn"])
                if m.get("tools"):
                    with st.expander(f"🔧 Used {len(m['tools'])} tool call(s)"):
                        st.code("\n".join(m["tools"]), language=None)
                if m.get("meta"):
                    st.caption(m["meta"])

    # A plain form instead of st.chat_input: chat_input is unreliable inside tabs.
    with st.form("ask", clear_on_submit=True, border=False):
        c_in, c_btn = st.columns([6, 1], vertical_alignment="bottom")
        q = c_in.text_input(
            "Your question",
            placeholder="Ask about your offers, pay, tax, clauses, what-ifs…  (Enter to send)",
            label_visibility="collapsed",
        )
        sent = c_btn.form_submit_button("Send", type="primary", width="stretch")
    q = q.strip() if sent else ""
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        # Tools are rebuilt each run over the CURRENT offers; the saver keeps the conversation.
        graph = build_qa_graph(make_tools(st.session_state.analyses, personal),
                               checkpointer=st.session_state.qa_saver)
        t0 = time.time()
        try:
            with st.spinner("The agent is working (it may call several tools)…"):
                res = ask(graph, q, st.session_state.qa_thread)
        except Exception as e:  # noqa: BLE001 - provider/budget errors shown in the chat
            st.session_state.chat.append({"role": "assistant",
                                          "content": f"⚠️ {type(e).__name__}: {e}"})
        else:
            warn = None
            if res["unverified"]:
                warn = ("These figures couldn't be traced to a calculation, treat them with "
                        "care: " + ", ".join(res["unverified"]))
            st.session_state.chat.append({
                "role": "assistant", "content": res["answer"], "tools": res["tools_used"],
                "warn": warn, "meta": f"{time.time() - t0:.1f}s",
            })
        st.rerun()

    with st.expander("Usage log"):
        st.code(summary(Path(settings.usage_log_path)))
