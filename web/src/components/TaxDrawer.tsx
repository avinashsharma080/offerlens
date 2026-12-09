import { useEffect, useRef } from "react";
import type { PersonalInputs } from "../api";
import { DEFAULT_PERSONAL, usePersonal } from "../personal";

function Money({
  label,
  hint,
  value,
  onChange,
}: {
  label: string;
  hint?: string;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <label>
      {label} {hint && <span className="hint">{hint}</span>}
      <input
        type="number"
        min={0}
        step={500}
        inputMode="numeric"
        value={value}
        onChange={(e) => onChange(Math.max(0, Number(e.target.value) || 0))}
      />
    </label>
  );
}

/** Settings that change the numbers on every page, kept in one place. */
export function TaxDrawer({ onClose }: { onClose: () => void }) {
  const { personal, setPersonal } = usePersonal();
  const set = (patch: Partial<PersonalInputs>) => setPersonal({ ...personal, ...patch });
  const first = useRef<HTMLInputElement>(null);

  useEffect(() => {
    first.current?.focus();
    const esc = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [onClose]);

  return (
    <>
      <div className="drawer-backdrop" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-modal="true" aria-labelledby="tax-title">
        <div className="page-head">
          <h2 id="tax-title">Your tax situation</h2>
          <p className="muted">
            An offer letter doesn't know these. They're used for every in-hand figure and
            stay in this browser.
          </p>
        </div>

        <label>
          Bonus you expect to get: {Math.round(personal.variable_payout_pct * 100)}% of target
          <input
            ref={first}
            type="range"
            min={0}
            max={150}
            step={5}
            value={Math.round(personal.variable_payout_pct * 100)}
            onChange={(e) => set({ variable_payout_pct: Number(e.target.value) / 100 })}
          />
          <span className="hint">
            Variable pay is a target, not a promise. 100% = the full target; a strong rating
            can pay more, a weak year less.
          </span>
        </label>

        <Money
          label="Rent you pay each month"
          hint="for HRA, old regime only"
          value={personal.monthly_rent}
          onChange={(v) => set({ monthly_rent: v })}
        />
        <label className="check">
          <input
            type="checkbox"
            checked={personal.metro_city}
            onChange={(e) => set({ metro_city: e.target.checked })}
          />
          I live in Delhi, Mumbai, Kolkata or Chennai
        </label>
        <Money
          label="Other 80C investments a year"
          hint="ELSS, PPF, life insurance… beyond your PF"
          value={personal.extra_80c}
          onChange={(v) => set({ extra_80c: v })}
        />
        <Money
          label="Health insurance premium (80D) a year"
          value={personal.section_80d}
          onChange={(v) => set({ section_80d: v })}
        />
        <Money
          label="Other deductions a year"
          hint="NPS, home-loan interest…"
          value={personal.other_deductions}
          onChange={(v) => set({ other_deductions: v })}
        />
        <Money
          label="Professional tax a year"
          hint="set by your state"
          value={personal.professional_tax}
          onChange={(v) => set({ professional_tax: v })}
        />

        <p className="small muted">
          The cheaper of the old and new regime is picked for you (FY 2025-26 rules). These
          are estimates, not tax advice.
        </p>
        <div className="row">
          <button type="button" onClick={onClose}>
            Done
          </button>
          <button type="button" className="quiet" onClick={() => setPersonal(DEFAULT_PERSONAL)}>
            Reset to defaults
          </button>
        </div>
      </aside>
    </>
  );
}
