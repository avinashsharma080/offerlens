"""Score the clause-review agent against the sample letters' answer key.

Run:  python -m offerlens.evals.clauses

Metrics per letter:
- recall: share of must-flag topics found (as red_flag or caution)
- false red flags: red flags on topics the letter doesn't contain
- citations: verified vs dropped (quotes the critic couldn't find in the letter)
"""

import json
import time
from datetime import datetime
from pathlib import Path

from offerlens.agents.clauses import build_clause_graph
from offerlens.agents.offer import reconcile_missing_info
from offerlens.config import get_settings
from offerlens.ingest import load_path
from offerlens.samples import SAMPLE_CLAUSE_KEY, SAMPLE_FILES, SAMPLE_TERMS


def evaluate(
    max_attempts: int = 2, provider: str | None = None, model: str | None = None
) -> dict:
    from offerlens.llm import structured
    from offerlens.schemas import ClauseReview

    s = get_settings()
    provider, model = provider or s.llm_provider, model or s.llm_model
    graph = build_clause_graph(structured(ClauseReview, provider, model))
    rows = []
    for name, path in SAMPLE_FILES.items():
        key = SAMPLE_CLAUSE_KEY[name]
        t0 = time.time()
        doc = load_path(path)
        out = graph.invoke({"document": doc, "clause_attempts": 0,
                            "max_clause_attempts": max_attempts, "log": []})
        raw = out.get("findings", [])
        # Same code check the full app runs in `merge`, fed the answer-key terms
        findings, _removed = reconcile_missing_info(raw, SAMPLE_TERMS[name], True, doc)
        flagged = {f.topic for f in findings if f.kind in ("red_flag", "caution")}
        # Long hours can fairly be filed under either topic; both surface the same issue
        if flagged & {"working_hours", "overtime_on_call"}:
            flagged |= {"working_hours", "overtime_on_call"}
        red = {f.topic for f in findings if f.kind == "red_flag"}
        must = key["must_flag"]

        def false_missing(fs, not_missing=key["not_missing"]):
            return sorted({f.topic for f in fs if f.kind == "missing_info"} & not_missing)

        rows.append({
            "sample": name,
            "recall": round(len(must & flagged) / len(must), 3) if must else 1.0,
            "missed": sorted(must - flagged),
            "false_red_flags": sorted(red & key["no_red_flag"]),
            "false_missing_raw": false_missing(raw),
            "false_missing": false_missing(findings),
            "verified": len(findings),
            "dropped": len(out.get("dropped", [])),
            "attempts": out.get("clause_attempts"),
            "seconds": round(time.time() - t0, 1),
            "findings": [
                {"kind": f.kind, "topic": f.topic, "title": f.title, "line": f.line}
                for f in findings
            ],
        })
    summary = {
        "model": f"{provider}/{model}",
        "time": datetime.now().isoformat(timespec="seconds"),
        "mean_recall": round(sum(r["recall"] for r in rows) / len(rows), 3),
        "false_red_flags": sum(len(r["false_red_flags"]) for r in rows),
        "false_missing_raw": sum(len(r["false_missing_raw"]) for r in rows),
        "false_missing": sum(len(r["false_missing"]) for r in rows),
        "dropped": sum(r["dropped"] for r in rows),
        "results": rows,
    }
    out_dir = Path("data/evals")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"clauses_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["saved_to"] = str(path)
    return summary


def main() -> None:
    from offerlens.tracing import setup_tracing

    print(setup_tracing())
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--provider", help="override LLM_PROVIDER for this run, e.g. ollama")
    p.add_argument("--model", help="override LLM_MODEL for this run")
    a = p.parse_args()
    s = evaluate(provider=a.provider, model=a.model)
    print(f"\nModel: {s['model']}")
    print(f"{'sample':<34}{'recall':>7}{'false red':>10}{'kept':>6}{'dropped':>9}{'tries':>7}")
    for r in s["results"]:
        print(f"{r['sample']:<34}{r['recall']:>7.0%}{len(r['false_red_flags']):>10}"
              f"{r['verified']:>6}{r['dropped']:>9}{r['attempts']:>7}")
        if r["missed"]:
            print(f"    missed: {', '.join(r['missed'])}")
        if r["false_red_flags"]:
            print(f"    false red flags: {', '.join(r['false_red_flags'])}")
        if r["false_missing_raw"]:
            print(f"    false 'missing' from LLM: {', '.join(r['false_missing_raw'])}"
                  f"  -> after code check: {', '.join(r['false_missing']) or 'none'}")
        for f in r["findings"]:
            print(f"    {f['kind']:<12} {f['topic']:<24} L{f['line']}: {f['title']}")
    print(f"\nMean recall {s['mean_recall']:.0%} | false red flags {s['false_red_flags']} | "
          f"false 'missing' {s['false_missing_raw']} -> {s['false_missing']} after code check | "
          f"dropped {s['dropped']}   (saved {s['saved_to']})")


if __name__ == "__main__":
    main()
