// Typed client for the OfferLens API (src/offerlens/api/app.py).
// The types mirror the Pydantic models; FastAPI's /docs shows the same shapes.

export type FindingKind = "red_flag" | "caution" | "positive" | "missing_info";

export interface Finding {
  kind: FindingKind;
  topic: string;
  title: string;
  explanation: string;
  quote: string | null;
  line: number | null;
  ask_hr: string | null;
}

export interface CTCBreakdown {
  basic: number;
  hra: number;
  special_allowance: number;
  other_allowances: number;
  employee_pf_in_ctc: number;
  employer_pf: number;
  gratuity: number;
  insurance: number;
  variable_pay_target: number;
  joining_bonus: number;
  esop_annual_value: number;
  stated_ctc: number | null;
}

export interface OfferTerms {
  company_name: string | null;
  role_title: string | null;
  location: string | null;
  work_mode: "office" | "hybrid" | "remote" | "unspecified";
  notice_period_days: number | null;
  probation_months: number | null;
  joining_bonus_clawback_months: number | null;
  service_bond_months: number | null;
  service_bond_amount: number | null;
  non_compete_months: number | null;
  non_solicit_months: number | null;
  esop_units: number | null;
  esop_vesting_years: number | null;
  esop_cliff_months: number | null;
  annual_leave_days: number | null;
}

export interface ValidationReport {
  ok: boolean;
  errors: string[];
  warnings: string[];
  hr_questions: string[];
}

export interface ExtractionResult {
  extraction: { terms: OfferTerms; notes: string[] };
  ctc: CTCBreakdown;
  report: ValidationReport;
  attempts: number;
  needs_review: boolean;
  log: string[];
}

export interface OfferAnalysis {
  ctc: ExtractionResult | null;
  ctc_error: string | null;
  findings: Finding[];
  dropped: Finding[];
  judged_out: { finding: Finding; reason: string }[];
  summary: string | null;
  hr_questions: string[];
  log: string[];
}

export interface OfferSummary {
  name: string;
  saved_at: string | null;
  salary_ok: boolean;
  stated_ctc: number | null;
  red_flags: number;
  cautions: number;
  positives: number;
  sample: boolean;
}

export interface PersonalInputs {
  monthly_rent: number;
  metro_city: boolean;
  extra_80c: number;
  section_80d: number;
  other_deductions: number;
  professional_tax: number;
  employee_pf: number | null;
  variable_payout_pct: number;
}

export interface InHandResult {
  regime: "new" | "old";
  monthly_in_hand: number;
  monthly_in_hand_year2: number;
  monthly_in_hand_no_bonus: number;
  annual_fixed_take_home: number;
  first_year_take_home: number;
  annual_tax_on_fixed: number;
  annual_tax_total: number;
  annual_tax_year2: number;
  bonus_tax_note: string | null;
  employee_pf: number;
  professional_tax: number;
  non_cash_ctc: number;
  ctc_mismatch: number | null;
  other_regime_tax_total: number;
  note: string;
}

export interface Meta {
  provider: string;
  model: string;
  judge: boolean;
  judge_model: string;
  sample_offers: string[];
  sample_payslips: string[];
  dimensions: Record<string, { label: string; help: string }>;
}

export interface Job<T = unknown> {
  id: string;
  kind: string;
  status: "running" | "done" | "error";
  steps: string[];
  result: T | null;
  error: string | null;
}

export interface CompareQuestion {
  question: string;
  dimensions: Record<string, { label: string; help: string }>;
  default: number;
  offers: string[];
}

export interface OfferFacts {
  name: string;
  stated_ctc: number | null;
  guaranteed_ctc: number;
  monthly_in_hand_no_bonus: number;
  monthly_in_hand_year1: number;
  first_year_take_home: number;
  variable_pay_target: number;
  joining_bonus: number;
  work_mode: string;
  notice_period_days: number | null;
  service_bond_months: number | null;
  joining_bonus_clawback_months: number | null;
  non_compete_months: number | null;
  annual_leave_days: number | null;
  red_flags: string[];
}

export interface ComparisonResult {
  facts: OfferFacts[];
  scores: {
    weights: Record<string, number>;
    ranking: { name: string; total: number; by_dimension: Record<string, number> }[];
    best_per_dimension: Record<string, string[]>;
    unknowns: Record<string, string[]>;
  };
  narrative: {
    offers: { name: string; pros: string[]; cons: string[]; negotiate: string[] }[];
    caveats: string[];
  } | null;
  number_issues: string[];
  judged_out: string[];
  verdict: string;
  log: string[];
}

export interface PayslipExtraction {
  company_name: string | null;
  pay_month: number | null;
  pay_year: number | null;
  days_in_month: number | null;
  days_paid: number | null;
  basic: number | null;
  hra: number | null;
  special_allowance: number | null;
  net_pay_stated: number | null;
  gross_earnings_stated: number | null;
  income_tax: number | null;
  [key: string]: unknown;
}

export interface PayslipResult {
  payslip: PayslipExtraction | null;
  report: ValidationReport;
  attempts: number;
  log: string[];
}

export interface PayslipLine {
  item: string;
  expected: number | null;
  actual: number | null;
  status: "ok" | "differs" | "info";
  note: string;
}

export interface PayslipCheckResponse {
  compared_with: string;
  check: { lines: PayslipLine[]; hr_questions: string[]; proration: number };
  estimate: {
    fixed_annual: number;
    employer_pf: number;
    gratuity: number;
    estimated_without_bonus: number;
    stated_ctc: number | null;
    remainder: number | null;
    assumptions: string[];
    warnings: string[];
  } | null;
}

export interface ChatAnswer {
  thread: string;
  answer: string;
  tools_used: string[];
  unverified: string[];
  checker_notes: string[];
}

// ---------------------------------------------------------------- fetch helpers

export class ApiError extends Error {}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let resp: Response;
  try {
    resp = await fetch(path, init);
  } catch {
    throw new ApiError("Can't reach the OfferLens server. Start it with offerlens-web.");
  }
  if (!resp.ok) {
    const body = await resp.json().catch(() => null);
    const detail = body?.detail;
    throw new ApiError(
      typeof detail === "string" ? detail : `The server answered ${resp.status}.`,
    );
  }
  return resp.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

const enc = encodeURIComponent;

export const api = {
  meta: () => call<Meta>("/api/meta"),
  usage: () => call<{ text: string }>("/api/usage"),
  job: <T>(id: string) => call<Job<T>>(`/api/jobs/${id}`),

  offers: () => call<OfferSummary[]>("/api/offers"),
  offer: (name: string) => call<OfferAnalysis>(`/api/offers/${enc(name)}`),
  deleteOffer: (name: string) => call(`/api/offers/${enc(name)}`, { method: "DELETE" }),
  analyze: (form: FormData) =>
    call<{ job_id: string }>("/api/offers/analyze", { method: "POST", body: form }),

  salaries: () => call<Record<string, CTCBreakdown>>("/api/salaries"),
  inHand: (ctc: CTCBreakdown, personal: PersonalInputs) =>
    call<InHandResult>("/api/in-hand", json({ ctc, personal })),

  compareStart: (offers: string[], personal: PersonalInputs) =>
    call<{ job_id: string }>("/api/compare/start", json({ offers, personal })),
  compareFinish: (thread: string, weights: Record<string, number>) =>
    call<{ job_id: string }>("/api/compare/finish", json({ thread, weights })),

  payslips: () =>
    call<{ name: string; saved_at: string | null; result: PayslipResult }[]>("/api/payslips"),
  deletePayslip: (name: string) => call(`/api/payslips/${enc(name)}`, { method: "DELETE" }),
  readPayslip: (form: FormData) =>
    call<{ job_id: string }>("/api/payslips/read", { method: "POST", body: form }),
  checkPayslip: (
    name: string,
    compare_with: string,
    current_ctc: number | null,
    personal: PersonalInputs,
  ) =>
    call<PayslipCheckResponse>(
      `/api/payslips/${enc(name)}/check`,
      json({ compare_with, current_ctc, personal }),
    ),

  chat: (question: string, thread: string | null, personal: PersonalInputs) =>
    call<{ job_id: string }>("/api/chat", json({ question, thread, personal })),
};

/** Poll a background job until it finishes. `onStep` gets the live progress lines. */
export async function waitForJob<T>(
  jobId: string,
  onStep: (steps: string[]) => void,
  signal?: AbortSignal,
): Promise<T> {
  for (;;) {
    if (signal?.aborted) throw new ApiError("Stopped.");
    const job = await api.job<T>(jobId);
    onStep(job.steps);
    if (job.status === "done") return job.result as T;
    if (job.status === "error") throw new ApiError(job.error ?? "The job failed.");
    await new Promise((r) => setTimeout(r, 700));
  }
}
