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
