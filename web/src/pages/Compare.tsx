import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  api,
  type CompareQuestion,
  type ComparisonResult,
  type CTCBreakdown,
  type InHandResult,
} from "../api";
import { useMeta } from "../App";
import { ErrorNote, useJob, Working } from "../components/Job";
import { inr } from "../format";
import { usePersonal } from "../personal";

const MONEY_ROWS: [string, (p: InHandResult, c: CTCBreakdown) => number | null][] = [
  ["CTC in the letter", (_p, c) => c.stated_ctc],
  ["A month, guaranteed (no bonus)", (p) => p.monthly_in_hand_no_bonus],
  ["A month in year 1", (p) => p.monthly_in_hand],
  ["First year in your bank", (p) => p.first_year_take_home],
  ["Income tax, year 1", (p) => p.annual_tax_total],
];

function Scale({ value, onChange, label }: { value: number; onChange: (v: number) => void; label: string }) {
  return (
    <div className="scale" role="radiogroup" aria-label={label}>
      {[0, 1, 2, 3, 4, 5].map((n) => (
        <button
          key={n}
          type="button"
          role="radio"
          aria-checked={value === n}
          aria-pressed={value === n}
          onClick={() => onChange(n)}
        >
          {n}
        </button>
      ))}
    </div>
  );
}

export function ComparePage() {
  const meta = useMeta();
  const { personal } = usePersonal();
  const [salaries, setSalaries] = useState<Record<string, CTCBreakdown>>({});
  const [analysed, setAnalysed] = useState<string[]>([]);
  const [picked, setPicked] = useState<string[]>([]);
  const [pay, setPay] = useState<Record<string, InHandResult>>({});
  const [question, setQuestion] = useState<{ thread: string; q: CompareQuestion } | null>(null);
  const [weights, setWeights] = useState<Record<string, number>>({});
  const [result, setResult] = useState<ComparisonResult | null>(null);
  const start = useJob<{ thread: string; question: CompareQuestion }>();
  const finish = useJob<ComparisonResult>();

  useEffect(() => {
    api.salaries().then(setSalaries, (e) => start.setError(e.message));
    api.offers().then((o) => {
      const names = o.filter((x) => x.salary_ok).map((x) => x.name);
      setAnalysed(names);
      setPicked(names.slice(0, 3));
    });
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Every offer we can compare: yours first, then samples not analysed yet
  const choices = useMemo(() => {
    const samples = (meta?.sample_offers ?? []).filter((s) => !analysed.includes(s));
    return [...analysed, ...samples];
  }, [meta, analysed]);

  useEffect(() => {
    picked.forEach((n) => {
      if (salaries[n]) api.inHand(salaries[n], personal).then((r) => setPay((p) => ({ ...p, [n]: r })));
    });
  }, [picked, salaries, personal]);

  const toggle = (n: string) => {
    setQuestion(null);
    setResult(null);
    setPicked((p) => (p.includes(n) ? p.filter((x) => x !== n) : [...p, n]));
  };

  const begin = async () => {
    setResult(null);
    const r = await start.run(() => api.compareStart(picked, personal));
    if (r) {
      setQuestion({ thread: r.thread, q: r.question });
      setWeights(Object.fromEntries(Object.keys(r.question.dimensions).map((k) => [k, r.question.default])));
      if (!analysed.length || picked.some((n) => !analysed.includes(n)))
        api.offers().then((o) => setAnalysed(o.filter((x) => x.salary_ok).map((x) => x.name)));
    }
  };

  const submit = async () => {
    if (!question) return;
    const r = await finish.run(() => api.compareFinish(question.thread, weights));
    if (r) {
      setResult(r);
      setQuestion(null);
    }
  };

  const toAnalyse = picked.filter((n) => !analysed.includes(n));
  const shown = picked.filter((n) => salaries[n] && pay[n]);
  const best = (row: (p: InHandResult, c: CTCBreakdown) => number | null, higherIsBetter = true) => {
    const vals = shown.map((n) => row(pay[n], salaries[n]) ?? -Infinity);
    const top = higherIsBetter ? Math.max(...vals) : Math.min(...vals);
    return shown.filter((_n, i) => vals[i] === top);
  };

  return (
    <div className="page">
      <div className="page-head">
        <h1>Compare offers</h1>
        <p>
          Money side by side first. Then tell the comparison agent what matters to you: it scores
          the offers with plain code and explains the trade-offs.
        </p>
      </div>

      <section className="section" aria-labelledby="pick">
        <h2 id="pick">Which offers?</h2>
        {choices.length === 0 ? (
          <p className="muted">
            <Link to="/">Analyse a letter</Link> first, or pick samples once they load.
          </p>
        ) : (
          <div className="pick">
            {choices.map((n) => (
              <label className="check" key={n}>
                <input type="checkbox" checked={picked.includes(n)} onChange={() => toggle(n)} />
                {n}
                {!analysed.includes(n) && !/sample/i.test(n) && (
                  <span className="small muted">(sample)</span>
                )}
              </label>
            ))}
          </div>
        )}
      </section>

      {shown.length > 0 && (
        <section className="section" aria-labelledby="money">
          <h2 id="money">The money</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th />
                  {shown.map((n) => <th key={n} className="num">{n}</th>)}
                </tr>
              </thead>
              <tbody>
                {MONEY_ROWS.map(([label, f], i) => {
                  const winners = best(f, i !== MONEY_ROWS.length - 1);
                  return (
                    <tr key={label}>
                      <td>{label}</td>
                      {shown.map((n) => (
                        <td key={n} className={`num${i > 0 && winners.includes(n) ? " best" : ""}`}>
                          {inr(f(pay[n], salaries[n]))}
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="small muted">Bold is the best in each row. Uses your tax situation.</p>
        </section>
      )}

      <section className="section" aria-labelledby="fit">
        <h2 id="fit">Which fits you?</h2>
        {picked.length < 2 ? (
          <p className="muted">Pick at least two offers.</p>
        ) : !question && !result ? (
          <div className="page-head">
            {toAnalyse.length > 0 && (
              <p className="small muted">
                {toAnalyse.length} of these haven't been analysed yet, so their clauses are read
                first (about a minute each).
              </p>
            )}
            <div className="row">
              <button type="button" onClick={begin} disabled={start.running}>
                Compare {picked.length} offers
              </button>
            </div>
          </div>
        ) : null}
        {start.running && <Working title="Getting the offers ready" steps={start.steps} />}
        <ErrorNote message={start.error} />

        {question && (
          <form
            className="page-head"
            onSubmit={(e) => {
              e.preventDefault();
              submit();
            }}
          >
            <p>{question.q.question}</p>
            <div>
              {Object.entries(question.q.dimensions).map(([key, d]) => (
                <div className="priority" key={key}>
                  <span style={{ fontWeight: 600 }}>{d.label}</span>
                  <Scale
                    label={d.label}
                    value={weights[key]}
                    onChange={(v) => setWeights((w) => ({ ...w, [key]: v }))}
                  />
                  <span className="help">{d.help}</span>
                </div>
              ))}
            </div>
            <div className="row">
              <button type="submit" disabled={finish.running}>
                Show my comparison
              </button>
            </div>
          </form>
        )}
        {finish.running && <Working title="Scoring and writing the trade-offs" steps={finish.steps} />}
        <ErrorNote message={finish.error} />

        {result && <Result r={result} dims={meta?.dimensions ?? {}} onRedo={begin} />}
      </section>
    </div>
  );
}

function Result({
  r,
  dims,
  onRedo,
}: {
  r: ComparisonResult;
  dims: Record<string, { label: string }>;
  onRedo: () => void;
}) {
  const names = r.scores.ranking.map((x) => x.name);
  const byName = Object.fromEntries(r.scores.ranking.map((x) => [x.name, x]));
  return (
    <div className="page-head" style={{ gap: 28 }}>
      <p className="verdict">{r.verdict}</p>

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>What matters</th>
              <th className="num">Your weight</th>
              {names.map((n) => <th key={n} className="num">{n}</th>)}
            </tr>
          </thead>
          <tbody>
            {Object.entries(r.scores.weights).map(([d, w]) => (
              <tr key={d}>
                <td>{dims[d]?.label ?? d}</td>
                <td className="num">{w}</td>
                {names.map((n) => (
                  <td key={n} className={`num${r.scores.best_per_dimension[d]?.includes(n) ? " best" : ""}`}>
                    {Math.round(byName[n].by_dimension[d])}
                  </td>
                ))}
              </tr>
            ))}
            <tr className="total">
              <td>Overall, weighted</td>
              <td />
              {names.map((n) => <td key={n} className="num">{Math.round(byName[n].total)}</td>)}
            </tr>
          </tbody>
        </table>
      </div>
      <p className="small muted">
        Scores are 0 to 100, relative to the other offers, computed by code. Bold leads that row.
        "Not stated" counts as neutral, not as a penalty.
      </p>

      {r.number_issues.length > 0 && (
        <div className="note error">
          The explanation below may contain figures that aren't from your letters; trust the
          tables instead.
        </div>
      )}
      {r.narrative && (
        <div className="columns">
          {r.narrative.offers.map((o) => (
            <div key={o.name}>
              <h3>{o.name}</h3>
              <ul className="points pro">{o.pros.map((p) => <li key={p}>{p}</li>)}</ul>
              <ul className="points con" style={{ marginTop: 8 }}>{o.cons.map((p) => <li key={p}>{p}</li>)}</ul>
              {o.negotiate.length > 0 && (
                <>
                  <p className="small muted" style={{ margin: "14px 0 6px" }}>Ask for</p>
                  <ul className="points ask">{o.negotiate.map((p) => <li key={p}>{p}</li>)}</ul>
                </>
              )}
            </div>
          ))}
        </div>
      )}
      {r.narrative?.caveats.map((c) => <p key={c} className="small muted">{c}</p>)}
      {r.judged_out.length > 0 && (
        <details>
          <summary>{r.judged_out.length} point(s) set aside by the checker: check these yourself</summary>
          <ul>{r.judged_out.map((x) => <li key={x}>{x}</li>)}</ul>
        </details>
      )}
      <div className="row">
        <button type="button" className="quiet" onClick={onRedo}>
          Change my priorities
        </button>
      </div>
    </div>
  );
}
