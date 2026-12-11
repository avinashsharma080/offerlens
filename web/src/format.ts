// Indian number formatting: ₹12,34,567 (lakh grouping), and plain-language durations.

const inrFormat = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 });

export function inr(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  const sign = n < 0 ? "−" : "";
  return `${sign}₹${inrFormat.format(Math.abs(Math.round(n)))}`;
}

/** ₹16.5 L, ₹1.2 Cr — for headings where the exact rupee doesn't matter. */
export function lakh(n: number | null | undefined): string {
  if (n === null || n === undefined) return "—";
  if (Math.abs(n) >= 1e7) return `₹${(n / 1e7).toFixed(2).replace(/\.?0+$/, "")} Cr`;
  return `₹${(n / 1e5).toFixed(2).replace(/\.?0+$/, "")} L`;
}

export function months(n: number | null | undefined): string {
  if (n === null || n === undefined) return "Not stated";
  return n === 1 ? "1 month" : `${n} months`;
}

export function days(n: number | null | undefined): string {
  if (n === null || n === undefined) return "Not stated";
  return n === 1 ? "1 day" : `${n} days`;
}

export function savedWhen(iso: string | null): string {
  if (!iso) return "";
  const d = new Date(iso);
  return d.toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" });
}

export const MONTHS = [
  "", "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December",
];

/** A yearly amount as people type it: "16,17,000", "₹1617000", "16.17 lakh", "20L", "20 LPA",
 *  "1.2 Cr". Returns rupees, or null if it isn't an amount. */
export function parseInr(text: string): number | null {
  const m = text
    .toLowerCase()
    .replace(/[₹,\s]|rs\.?|inr/g, "")
    .match(/^(\d+(?:\.\d+)?)(lakhs?|lacs?|lpa|l|crores?|cr)?$/);
  if (!m) return null;
  const unit = m[2] ?? "";
  const scale = unit.startsWith("c") ? 1e7 : unit ? 1e5 : 1;
  const n = Math.round(Number(m[1]) * scale);
  return n > 0 ? n : null;
}
