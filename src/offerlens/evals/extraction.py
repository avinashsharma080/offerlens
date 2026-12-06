"""Score the extraction agent against the hand-checked sample letters.

Run:  python -m offerlens.evals.extraction            (uses the provider in .env)
      python -m offerlens.evals.extraction --model qwen/qwen3.8-27b

Results are also saved to data/evals/ so you can compare models and prompt changes over time.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from offerlens.agents.extraction import run_extraction
from offerlens.config import get_settings
from offerlens.ingest import load_path
from offerlens.samples import SAMPLE_FILES, SAMPLE_OFFERS, SAMPLE_TERMS

CTC_FIELDS = [
    "basic", "hra", "special_allowance", "other_allowances", "employer_pf", "gratuity",
    "insurance", "variable_pay_target", "joining_bonus", "esop_annual_value", "stated_ctc",
]
TEXT_FIELDS = {"company_name", "role_title", "location"}


def _same(field: str, got, want) -> bool:
    if field in TEXT_FIELDS:
        if not want:
            return True  # not graded
        return bool(got) and (want.lower() in got.lower() or got.lower() in want.lower())
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        return abs(got - want) < 1
    return got == want


def evaluate(
    model: str | None = None, max_attempts: int = 3, provider: str | None = None
) -> dict:
    from offerlens.llm import structured
    from offerlens.schemas import OfferExtraction

    s = get_settings()
    provider = provider or s.llm_provider
    model_name = model or s.llm_model
    extract_fn = structured(OfferExtraction, provider, model_name)
    results = []
    for name, path in SAMPLE_FILES.items():
        t0 = time.time()
        res = run_extraction(load_path(path), max_attempts, extract_fn)
        took = time.time() - t0

        wrong = []
        checks = 0
        for f in CTC_FIELDS:
            checks += 1
            got, want = getattr(res.ctc, f), getattr(SAMPLE_OFFERS[name], f)
            if not _same(f, got, want):
                wrong.append((f"ctc.{f}", got, want))
        for f, want in SAMPLE_TERMS[name].model_dump().items():
            checks += 1
            got = getattr(res.extraction.terms, f)
            if not _same(f, got, want):
                wrong.append((f"terms.{f}", got, want))

        results.append({
            "sample": name,
            "attempts": res.attempts,
            "validated": res.report.ok,
            "accuracy": round(1 - len(wrong) / checks, 3),
            "checks": checks,
            "wrong": wrong,
            "seconds": round(took, 1),
            "log": res.log,
            "notes": res.extraction.notes,
        })

    summary = {
        "model": f"{provider}/{model_name}",
        "time": datetime.now().isoformat(timespec="seconds"),
        "overall_accuracy": round(sum(r["accuracy"] for r in results) / len(results), 3),
        "results": results,
    }
    out = Path("data/evals")
    out.mkdir(parents=True, exist_ok=True)
    fname = f"extraction_{datetime.now():%Y%m%d_%H%M%S}.json"
    (out / fname).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    summary["saved_to"] = str(out / fname)
    return summary


def main() -> None:
    from offerlens.tracing import setup_tracing

    print(setup_tracing())
    p = argparse.ArgumentParser()
    p.add_argument("--provider", help="override LLM_PROVIDER for this run, e.g. ollama")
    p.add_argument("--model", help="override LLM_MODEL for this run")
    p.add_argument("--max-attempts", type=int, default=3)
    a = p.parse_args()

    s = evaluate(a.model, a.max_attempts, a.provider)
    print(f"\nModel: {s['model']}")
    print(f"{'sample':<34}{'accuracy':>9}{'attempts':>10}{'valid':>7}{'secs':>7}")
    for r in s["results"]:
        print(f"{r['sample']:<34}{r['accuracy']:>9.0%}{r['attempts']:>10}"
              f"{'yes' if r['validated'] else 'NO':>7}{r['seconds']:>7}")
        for field, got, want in r["wrong"]:
            print(f"    x {field}: got {got!r}, expected {want!r}")
        if r["attempts"] > 1:
            for line in r["log"]:
                print(f"    . {line}")
    print(f"\nOverall field accuracy: {s['overall_accuracy']:.1%}   (saved {s['saved_to']})")


if __name__ == "__main__":
    main()
