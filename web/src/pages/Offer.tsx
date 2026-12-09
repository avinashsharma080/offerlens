import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, type CTCBreakdown, type Finding, type InHandResult, type OfferAnalysis } from "../api";
import { CtcRuler } from "../components/CtcRuler";
import { days, inr, months } from "../format";
import { usePersonal } from "../personal";

const KINDS: { kind: Finding["kind"]; label: string; heading: string }[] = [
  { kind: "red_flag", label: "Red flag", heading: "Could cost you money or freedom" },
  { kind: "caution", label: "Check this", heading: "Worth understanding or negotiating" },
  { kind: "missing_info", label: "Not stated", heading: "Not in the letter" },
  { kind: "positive", label: "In your favour", heading: "In your favour" },
];
const KIND_LABEL = Object.fromEntries(KINDS.map((k) => [k.kind, k.label]));

const CTC_ROWS: [keyof CTCBreakdown, string][] = [
  ["basic", "Basic"],
  ["hra", "HRA"],
  ["special_allowance", "Special allowance"],
  ["other_allowances", "Other allowances"],
  ["employee_pf_in_ctc", "Your PF (listed in the CTC)"],
  ["employer_pf", "Employer PF"],
  ["gratuity", "Gratuity"],
  ["insurance", "Insurance"],
  ["variable_pay_target", "Variable pay (target)"],
  ["joining_bonus", "Joining bonus (one time)"],
  ["esop_annual_value", "ESOPs a year (not cash)"],
];

export function FindingItem({ f }: { f: Finding }) {
  return (
    <article className="finding">
      <div className="margin">{f.line ? `Line ${f.line}` : ""}</div>
      <div className="finding-body">
        <div className="finding-title">
          <span className={`kind kind-${f.kind}`}>{KIND_LABEL[f.kind]}</span>
          <h3 style={{ fontSize: "inherit" }}>{f.title}</h3>
        </div>
        <p>{f.explanation}</p>
        {f.quote && (
          <blockquote className="quote">
            <mark>{f.quote.replace(/\*\*|__/g, "")}</mark>
          </blockquote>
        )}
        {f.ask_hr && (
          <p className="ask-hr">
            <b>Ask HR:</b> {f.ask_hr}
          </p>
        )}
      </div>
    </article>
  );
}

export function OfferPage() {
  const { name = "" } = useParams();
  const { personal } = usePersonal();
  const [a, setA] = useState<OfferAnalysis | null>(null);
  const [pay, setPay] = useState<InHandResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setA(null);
    api.offer(name).then(setA, (e) => setError(e.message));
  }, [name]);

  const ctc = a?.ctc?.ctc;
  useEffect(() => {
    if (ctc) api.inHand(ctc, personal).then(setPay, (e) => setError(e.message));
  }, [ctc, personal]);

  if (error)
    return (
      <div className="page">
        <div className="note error" role="alert">
          {error} <Link to="/">Back to your offers</Link>
        </div>
      </div>
    );
  if (!a) return <p className="muted">Loading…</p>;

  const terms = a.ctc?.extraction.terms;
  const report = a.ctc?.report;
  const subtitle = [terms?.role_title, terms?.location,
    terms && terms.work_mode !== "unspecified" ? terms.work_mode : null].filter(Boolean);

  return (
    <div className="page">
      <div className="page-head">
        <Link to="/" className="small muted">Your offers</Link>
        <h1>{name}</h1>
        {subtitle.length > 0 && <p>{subtitle.join(", ")}</p>}
      </div>

      {/* ---- money */}
      {a.ctc && ctc && pay ? (
        <section className="page-head" style={{ gap: 18 }} aria-label="Pay">
          <div className="headline-money">
            <span className="amount">{inr(pay.monthly_in_hand)}</span>
            <span>a month in your bank in year 1</span>
          </div>
          <p className="muted">
            {inr(pay.monthly_in_hand_year2)} a month from year 2, and{" "}
            {inr(pay.monthly_in_hand_no_bonus)} if no bonus is paid at all. Tax is deducted
            each month on your projected yearly income, bonuses included, the way payroll does
            it ({pay.regime} regime).
          </p>
          <CtcRuler ctc={ctc} pay={pay} payoutPct={personal.variable_payout_pct} />
          {pay.bonus_tax_note && <div className="note">{pay.bonus_tax_note}</div>}
          {a.ctc.needs_review && (
            <div className="note error">
              The salary figures didn't add up after {a.ctc.attempts} tries, so check them
              against your letter:
              <ul>{report?.errors.map((e) => <li key={e}>{e}</li>)}</ul>
            </div>
          )}
          {report && report.warnings.length > 0 && (
            <div className="note">
              <ul style={{ margin: 0 }}>{report.warnings.map((w) => <li key={w}>{w}</li>)}</ul>
            </div>
          )}
        </section>
      ) : (
        <div className="note error">
          The salary couldn't be read from this letter
          {a.ctc_error ? `: ${a.ctc_error}` : "."} The clause review below still stands.
        </div>
      )}

      {/* ---- clauses */}
      <section className="section" aria-labelledby="watch">
        <div className="page-head">
          <h2 id="watch">What the letter says</h2>
          {a.summary && <p>{a.summary}</p>}
        </div>
        {KINDS.map(({ kind, heading }) => {
          const group = a.findings.filter((f) => f.kind === kind);
          if (!group.length) return null;
          return (
            <div key={kind} className="findings" aria-label={heading}>
              {group.map((f, i) => <FindingItem key={i} f={f} />)}
            </div>
          );
        })}
        {a.findings.length === 0 && <p className="muted">No clause findings.</p>}
        {a.judged_out.length > 0 && (
          <details>
            <summary>
              {a.judged_out.length} claim(s) set aside by the checker: check these yourself
            </summary>
            {a.judged_out.map((j, i) => (
              <div key={i}>
                <FindingItem f={j.finding} />
                <p className="small muted" style={{ marginLeft: 68 }}>Checker: {j.reason}</p>
              </div>
            ))}
          </details>
        )}
        {a.dropped.length > 0 && (
          <details>
            <summary>
              {a.dropped.length} claim(s) dropped because their quote wasn't found in the letter
            </summary>
            {a.dropped.map((f, i) => <FindingItem key={i} f={f} />)}
          </details>
        )}
      </section>

      {a.hr_questions.length > 0 && (
        <section className="section" aria-labelledby="hr">
          <h2 id="hr">Questions to ask HR</h2>
          <ol className="questions">
            {a.hr_questions.map((q) => <li key={q}>{q}</li>)}
          </ol>
        </section>
      )}

      {ctc && (
        <section className="section" aria-labelledby="breakup">
          <h2 id="breakup">Salary breakdown</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Component</th>
                  <th className="num">A year</th>
                  <th className="num">A month</th>
                </tr>
              </thead>
              <tbody>
                {CTC_ROWS.filter(([k]) => Number(ctc[k])).map(([k, label]) => (
                  <tr key={k}>
                    <td>{label}</td>
                    <td className="num">{inr(Number(ctc[k]))}</td>
                    <td className="num">{inr(Number(ctc[k]) / 12)}</td>
                  </tr>
                ))}
                {ctc.stated_ctc && (
                  <tr className="total">
                    <td>CTC as written in the letter</td>
                    <td className="num">{inr(ctc.stated_ctc)}</td>
                    <td className="num" />
                  </tr>
                )}
              </tbody>
            </table>
          </div>
          {report?.ok && !a.ctc?.needs_review && (
            <p className="small muted">
              Checked: the components add up to the CTC written in the letter.
            </p>
          )}
        </section>
      )}

      {terms && (
        <section className="section" aria-labelledby="terms">
          <h2 id="terms">Terms</h2>
          <dl className="terms">
            <div><dt>Notice period</dt><dd>{days(terms.notice_period_days)}</dd></div>
            <div><dt>Probation</dt><dd>{months(terms.probation_months)}</dd></div>
            <div><dt>Service bond</dt><dd>{months(terms.service_bond_months)}</dd></div>
            <div><dt>Bond amount</dt><dd>{terms.service_bond_amount ? inr(terms.service_bond_amount) : "None stated"}</dd></div>
            <div><dt>Joining bonus clawback</dt><dd>{months(terms.joining_bonus_clawback_months)}</dd></div>
            <div><dt>Non-compete</dt><dd>{months(terms.non_compete_months)}</dd></div>
            <div><dt>Annual leave</dt><dd>{days(terms.annual_leave_days)}</dd></div>
            <div><dt>Work mode</dt><dd>{terms.work_mode === "unspecified" ? "Not stated" : terms.work_mode}</dd></div>
          </dl>
        </section>
      )}

      <details>
        <summary>What the agents did</summary>
        <pre className="log">{a.log.join("\n")}</pre>
      </details>
    </div>
  );
}
