import { type FormEvent, useEffect, useState } from "react";
import { api, type PayslipCheckResponse, type PayslipResult } from "../api";
import { useMeta } from "../App";
import { ErrorNote, useJob, Working } from "../components/Job";
import { emptySource, isReady, SourcePicker, toForm } from "../components/SourcePicker";
import { inr, lakh, MONTHS, parseInr } from "../format";
import { usePersonal } from "../personal";

const CURRENT = "current";
const STATUS = {
  ok: { text: "Matches", cls: "mark-ok" },
  differs: { text: "Differs", cls: "mark-bad" },
  info: { text: "Note", cls: "muted" },
};

export function PayslipPage() {
  const meta = useMeta();
  const { personal } = usePersonal();
  const [slips, setSlips] = useState<{ name: string; result: PayslipResult }[]>([]);
  const [selected, setSelected] = useState("");
  const [source, setSource] = useState(emptySource());
  const [offers, setOffers] = useState<string[]>([]);
  const [compareWith, setCompareWith] = useState(CURRENT);
  const [currentCtc, setCurrentCtc] = useState(0); // the CTC the check uses
  const [ctcDraft, setCtcDraft] = useState(""); // what's typed, applied on submit
  const [checking, setChecking] = useState(false);
  const [check, setCheck] = useState<PayslipCheckResponse | null>(null);
  const [checkError, setCheckError] = useState<string | null>(null);
  const job = useJob<{ name: string; result: PayslipResult }>();

  const refresh = (pick?: string) =>
    api.payslips().then((s) => {
      setSlips(s);
      setSelected(pick ?? (s.length ? s[s.length - 1].name : ""));
    });

  useEffect(() => {
    refresh();
    api.salaries().then((s) => setOffers(Object.keys(s)));
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const slip = slips.find((s) => s.name === selected)?.result;
  const p = slip?.payslip;

  // Default comparison: the analysed offer from the same employer, else current salary
  useEffect(() => {
    if (!p) return;
    const company = (p.company_name ?? "").toLowerCase();
    const same = offers.filter((o) => company && company.includes(o.split(" ")[0].toLowerCase()));
    setCompareWith(same.length === 1 ? same[0] : CURRENT);
  }, [selected, offers]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!p) return setCheck(null);
    setCheckError(null);
    setChecking(true);
    api
      .checkPayslip(selected, compareWith, compareWith === CURRENT ? currentCtc || null : null, personal)
      .then(setCheck, (e) => setCheckError(e.message))
      .finally(() => setChecking(false));
  }, [selected, compareWith, currentCtc, personal, p]);

  const draftValue = parseInr(ctcDraft) ?? 0; // "16,17,000", "16.17 lakh", "20 LPA"...
  const draftOk = draftValue > 0;
  const applyCtc = (e: FormEvent) => {
    e.preventDefault();
    if (draftOk) setCurrentCtc(draftValue);
  };
  const clearCtc = () => {
    setCtcDraft("");
    setCurrentCtc(0);
  };

  const read = async () => {
    const r = await job.run(() => api.readPayslip(toForm(source)));
    if (r) refresh(r.name);
  };

  const remove = async () => {
    await api.deletePayslip(selected);
    refresh();
  };

  const lines =
    check?.check.lines.filter(
      (l) => !(check.compared_with === CURRENT && ["Basic", "HRA", "Special allowance"].includes(l.item)),
    ) ?? [];
  const problems = lines.filter((l) => l.status === "differs").length;

  return (
    <div className="page">
      <div className="page-head">
        <h1>Check a payslip</h1>
        <p>
          Two questions, answered separately: did we read your payslip right (its own numbers must
          add up), and does it match what you were promised, including whether the right tax is
          being deducted over the whole year.
        </p>
      </div>

      <section className="section" aria-labelledby="add-slip">
        <h2 id="add-slip">Add a payslip</h2>
        <SourcePicker
          what="payslip"
          value={source}
          onChange={setSource}
          samples={meta?.sample_payslips ?? []}
          passwordHint="Payslips are often locked with your PAN or date of birth. It's used only to open the file here."
        />
        <div className="row">
          <button type="button" onClick={read} disabled={!isReady(source) || job.running}>
            Read payslip
          </button>
        </div>
        {job.running && <Working title="Reading the payslip" steps={job.steps} />}
        <ErrorNote message={job.error} />
      </section>

      {slips.length > 0 && (
        <section className="section" aria-labelledby="result">
          <div className="section-head">
            <h2 id="result">
              {p ? `${p.company_name ?? "Payslip"}, ${p.pay_month ? MONTHS[p.pay_month] : ""} ${p.pay_year ?? ""}` : selected}
            </h2>
            <div className="row">
              {slips.length > 1 && (
                <label className="visually-hidden" htmlFor="slip">Payslip</label>
              )}
              {slips.length > 1 && (
                <select id="slip" value={selected} onChange={(e) => setSelected(e.target.value)} style={{ width: "auto" }}>
                  {slips.map((s) => <option key={s.name}>{s.name}</option>)}
                </select>
              )}
              <button type="button" className="link danger" onClick={remove}>
                Delete
              </button>
            </div>
          </div>

          {!p ? (
            <div className="note error">This payslip couldn't be read. Try pasting its text instead.</div>
          ) : (
            <>
              {slip!.report.ok ? (
                <div className="note good">
                  Read and verified: earnings, deductions and net pay add up ({slip!.attempts}{" "}
                  {slip!.attempts === 1 ? "try" : "tries"}).
                </div>
              ) : (
                <div className="note error">
                  The payslip's own numbers didn't add up, so check these figures against it:
                  <ul>{slip!.report.errors.map((e) => <li key={e}>{e}</li>)}</ul>
                </div>
              )}
              {slip!.report.warnings.map((w) => <div className="note" key={w}>{w}</div>)}

              <div className="grid-2">
                <label>
                  Check it against
                  <select value={compareWith} onChange={(e) => setCompareWith(e.target.value)}>
                    <option value={CURRENT}>My current salary (after appraisals)</option>
                    {offers.map((o) => <option key={o} value={o}>Offer: {o}</option>)}
                  </select>
                  <span className="hint">
                    After a raise your offer letter is out of date: "current salary" rebuilds it
                    from this payslip.
                  </span>
                </label>
                {compareWith === CURRENT && (
                  <form className="field" onSubmit={applyCtc}>
                    <label htmlFor="current-ctc">
                      Your current yearly CTC{" "}
                      <span className="hint">optional, from your latest revision letter</span>
                    </label>
                    <div className="input-action">
                      <input
                        id="current-ctc"
                        type="text"
                        inputMode="numeric"
                        value={ctcDraft}
                        placeholder="e.g. 16,17,000 or 16.17 lakh"
                        aria-describedby="ctc-status"
                        aria-invalid={ctcDraft.trim() !== "" && !draftOk}
                        onChange={(e) => setCtcDraft(e.target.value)}
                      />
                      <button type="submit" disabled={!draftOk || draftValue === currentCtc || checking}>
                        {checking && currentCtc ? "Checking…" : "Use this CTC"}
                      </button>
                    </div>
                    <span id="ctc-status" className="hint" aria-live="polite">
                      {ctcDraft.trim() !== "" && !draftOk ? (
                        <span className="mark-bad">Enter a yearly amount, like 16,17,000 or 16.17 lakh.</span>
                      ) : currentCtc ? (
                        <>
                          <span className="mark-ok">
                            Checking with {inr(currentCtc)} ({lakh(currentCtc)}) a year.
                          </span>{" "}
                          {draftOk && draftValue !== currentCtc && "Press the button to use the new amount. "}
                          <button type="button" className="link" onClick={clearCtc}>Clear</button>
                        </>
                      ) : (
                        "Without it the bonus target is unknown, so tax is estimated without it."
                      )}
                    </span>
                  </form>
                )}
              </div>
              <ErrorNote message={checkError} />

              {check && (
                <>
                  {check.estimate && (
                    <div className="table-wrap">
                      <table>
                        <caption className="visually-hidden">Your salary, rebuilt from this payslip</caption>
                        <tbody>
                          <tr><td>Fixed pay (this month's regular pay × 12)</td><td className="num">{inr(check.estimate.fixed_annual)}</td></tr>
                          <tr><td>Employer PF (assumed equal to yours)</td><td className="num">{inr(check.estimate.employer_pf)}</td></tr>
                          <tr><td>Gratuity (4.81% of basic)</td><td className="num">{inr(check.estimate.gratuity)}</td></tr>
                          <tr className="total"><td>Your salary without bonus, a year</td><td className="num">{inr(check.estimate.estimated_without_bonus)}</td></tr>
                          {check.estimate.remainder !== null && check.estimate.remainder >= 0 && (
                            <tr className="total"><td>Rest of your CTC, most likely your bonus target</td><td className="num">{inr(check.estimate.remainder)}</td></tr>
                          )}
                        </tbody>
                      </table>
                    </div>
                  )}
                  {check.estimate?.warnings.map((w) => <div className="note error" key={w}>{w}</div>)}
                  {check.estimate && (
                    <p className="small muted">
                      Basic, HRA and special allowance aren't checked here: the expected salary is
                      rebuilt from this same payslip. Check against your offer to see them.
                    </p>
                  )}

                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Line</th>
                          <th className="num">Expected</th>
                          <th className="num">On the payslip</th>
                          <th className="status">Result</th>
                        </tr>
                      </thead>
                      <tbody>
                        {lines.map((l) => (
                          <tr key={l.item}>
                            <td>
                              <div style={{ fontWeight: 600 }}>{l.item}</div>
                              {l.note && <div className="small muted" style={{ maxWidth: "60ch" }}>{l.note}</div>}
                            </td>
                            <td className="num">{inr(l.expected)}</td>
                            <td className="num">{inr(l.actual)}</td>
                            <td className={`status ${STATUS[l.status].cls}`}>{STATUS[l.status].text}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <div className={`note ${problems ? "error" : "good"}`}>
                    {problems
                      ? `${problems} ${problems === 1 ? "line differs" : "lines differ"} from what you were promised.`
                      : "Nothing looks off on this payslip."}
                  </div>
                  {check.check.hr_questions.length > 0 && (
                    <div className="page-head">
                      <h3>Questions for HR or payroll</h3>
                      <ol className="questions">
                        {check.check.hr_questions.map((q) => <li key={q}>{q}</li>)}
                      </ol>
                    </div>
                  )}
                </>
              )}
            </>
          )}
        </section>
      )}
    </div>
  );
}
