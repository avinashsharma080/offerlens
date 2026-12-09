// "Your tax situation": things an offer letter doesn't know about you. They change the
// numbers on every page, so they live in one place and are remembered in this browser.

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import type { PersonalInputs } from "./api";

export const DEFAULT_PERSONAL: PersonalInputs = {
  monthly_rent: 0,
  metro_city: true,
  extra_80c: 0,
  section_80d: 0,
  other_deductions: 0,
  professional_tax: 2400,
  employee_pf: null,
  variable_payout_pct: 1,
};

const KEY = "offerlens.personal";

const Ctx = createContext<{
  personal: PersonalInputs;
  setPersonal: (p: PersonalInputs) => void;
}>({ personal: DEFAULT_PERSONAL, setPersonal: () => {} });

export function PersonalProvider({ children }: { children: ReactNode }) {
  const [personal, setPersonal] = useState<PersonalInputs>(() => {
    try {
      return { ...DEFAULT_PERSONAL, ...JSON.parse(localStorage.getItem(KEY) ?? "{}") };
    } catch {
      return DEFAULT_PERSONAL;
    }
  });
  useEffect(() => localStorage.setItem(KEY, JSON.stringify(personal)), [personal]);
  return <Ctx.Provider value={{ personal, setPersonal }}>{children}</Ctx.Provider>;
}

export const usePersonal = () => useContext(Ctx);

/** True when anything differs from the defaults: shown as a reminder in the rail. */
export function isCustomised(p: PersonalInputs): boolean {
  return (Object.keys(DEFAULT_PERSONAL) as (keyof PersonalInputs)[]).some(
    (k) => p[k] !== DEFAULT_PERSONAL[k],
  );
}
