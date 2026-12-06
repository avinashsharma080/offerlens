"""Score the payslip reader against the sample payslips' answer keys.

Run:  python -m offerlens.evals.payslip [--model openai/gpt-oss-20b]

Also checks the end result: does comparing the slip with its offer flag exactly the planted
problems (none for the correct slip; HRA, tax and the canteen deduction for the other)?
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from offerlens.agents.payslip import read_payslip
from offerlens.ingest import load_path
from offerlens.payslip import check_against_offer
from offerlens.samples import SAMPLE_OFFERS, SAMPLE_PAYSLIPS

FIELDS = ["pay_month", "pay_year", "days_in_month", "days_paid", "basic", "hra",
          "special_allowance", "other_earnings", "one_time_earnings", "gross_earnings_stated",
          "employee_pf", "professional_tax", "income_tax", "other_deductions",
          "total_deductions_stated", "net_pay_stated"]
EXPECTED_PROBLEMS = {
    "QuillPay Dec 2026 (sample, correct)": set(),
    "NimbusCloud Nov 2026 (sample, has problems)": {"HRA", "Income tax", "Other deductions"},
}


def _same(got, want) -> bool:
    if want is None:
        return got in (None, 0)
    return got is not None and abs(float(got) - float(want)) < 1


def evaluate(model: str | None = None) -> dict:
    from offerlens.config import get_settings
    from offerlens.llm import structured
    from offerlens.schemas import PayslipExtraction

    model = model or get_settings().llm_model
    reader = structured(PayslipExtraction, model=model)
    rows = []
    for name, sample in SAMPLE_PAYSLIPS.items():
        t0 = time.time()
        res = read_payslip(load_path(sample["file"]), reader)
        p, want = res.payslip, sample["expected"]
        wrong = [(f, getattr(p, f) if p else None, getattr(want, f)) for f in FIELDS
                 if not _same(getattr(p, f) if p else None, getattr(want, f))]
        flagged = set()
        if p is not None:
            check = check_against_offer(p, SAMPLE_OFFERS[sample["offer"]])
            flagged = {line.item.split(" (")[0] for line in check.problems}
        rows.append({
            "sample": name, "accuracy": round(1 - len(wrong) / len(FIELDS), 3),
            "wrong": wrong, "attempts": res.attempts, "adds_up": not res.needs_review,
            "flagged": sorted(flagged), "flags_right": flagged == EXPECTED_PROBLEMS[name],
            "seconds": round(time.time() - t0, 1),
        })
    summary = {"model": model, "time": datetime.now().isoformat(timespec="seconds"),
               "accuracy": round(sum(r["accuracy"] for r in rows) / len(rows), 3), "rows": rows}
    out = Path("data/evals")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"payslip_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    summary["saved_to"] = str(path)
    return summary


def main() -> None:
    from offerlens.tracing import setup_tracing

    print(setup_tracing())
    p = argparse.ArgumentParser()
    p.add_argument("--model", help="override LLM_MODEL for this run")
    s = evaluate(p.parse_args().model)
    print(f"\nModel: {s['model']}")
    for r in s["rows"]:
        print(f"{r['sample']:<46} fields {r['accuracy']:>5.0%}  attempts {r['attempts']}  "
              f"adds up {'yes' if r['adds_up'] else 'NO'}  flags {'right' if r['flags_right'] else 'WRONG'}"
              f" {r['flagged']}")
        for field, got, want in r["wrong"]:
            print(f"    x {field}: got {got!r}, expected {want!r}")
    print(f"\nOverall field accuracy: {s['accuracy']:.1%}   (saved {s['saved_to']})")


if __name__ == "__main__":
    main()
