import type { CTCBreakdown, InHandResult } from "../api";
import { inr } from "../format";

/**
 * One bar that splits the year-1 package into what actually happens to it, so the gap
 * between "CTC" and "in hand" explains itself. The pieces add up to the package:
 *   cash you're paid (fixed + expected bonuses) - tax - your PF - professional tax = in hand
 *   + non-cash items (employer PF, gratuity, insurance, ESOPs)
 *   + bonus target you don't expect to be paid (the payout setting)
 */
export function CtcRuler({
  ctc,
  pay,
  payoutPct,
}: {
  ctc: CTCBreakdown;
  pay: InHandResult;
  payoutPct: number;
}) {
  const unpaidBonus = Math.max(0, ctc.variable_pay_target * (1 - payoutPct));
  const parts = [
    { key: "hand", label: "Reaches your bank", value: pay.first_year_take_home },
    { key: "tax", label: "Income tax", value: pay.annual_tax_total },
    { key: "pf", label: "Your PF and professional tax", value: pay.employee_pf + pay.professional_tax },
    { key: "noncash", label: "Not paid as cash (employer PF, gratuity, insurance)", value: pay.non_cash_ctc },
    { key: "bonus", label: "Bonus target you don't expect", value: unpaidBonus },
  ].filter((p) => p.value > 0);
  const total = parts.reduce((a, p) => a + p.value, 0);

  return (
    <figure className="ruler" style={{ margin: 0 }}>
      <figcaption className="small muted">
        Your first-year package of {inr(total)}, split by where the money goes
      </figcaption>
      <div className="ruler-bar" aria-hidden="true">
        {parts.map((p) => (
          <span key={p.key} className={`seg-${p.key}`} style={{ width: `${(100 * p.value) / total}%` }} />
        ))}
      </div>
      <ul className="ruler-legend">
        {parts.map((p) => (
          <li key={p.key}>
            <span className={`swatch seg-${p.key}`} />
            {p.label} <b>{inr(p.value)}</b>
          </li>
        ))}
      </ul>
    </figure>
  );
}
