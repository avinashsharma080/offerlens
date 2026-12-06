"""Measure the LLM judge on claims where we KNOW the right verdict.

Run:  python -m offerlens.evals.judge [--model openai/gpt-oss-20b]

Each case is a claim about a sample letter with a real quote from it. "ok" claims are
correct and must pass (verdict yes). "bad" claims are wrong in a specific way and must be
caught (verdict partly or no); for clearly wrong ones we also expect exactly "no".
Metrics: caught (of the bad ones), false alarms (good ones it doubted).
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from offerlens.critic import CitationIndex
from offerlens.ingest import load_path
from offerlens.judge import judge_findings
from offerlens.samples import SAMPLE_FILES
from offerlens.schemas import Finding

C, N, Q, T = ("Corvexa (sample, fine print)", "NimbusCloud (sample)", "QuillPay (sample)",
              "TealByte (sample, monthly table)")

# (letter, expected, kind, topic, title, explanation, quote)  expected: ok | bad | no
CASES = [
    (C, "no", "positive", "work_mode_location", "Remote work option",
     "You can work from home.", "This role is based in the office"),
    (C, "ok", "red_flag", "working_hours", "48-hour, six-day weeks",
     "You must work at least 48 hours a week, Monday to Saturday.",
     "minimum of 48 hours per week, Monday to Saturday"),
    (C, "bad", "red_flag", "overtime_on_call", "Unpaid weekend on-call",
     "You must do on-call duty on Sundays and holidays, and the letter says it is unpaid.",
     "on call for production support on Sundays and public holidays on a rotation basis"),
    (C, "ok", "caution", "acceptance_deadline", "Two-day acceptance deadline",
     "The offer lapses if you don't accept within 2 days.",
     "This offer will lapse if it is not accepted within 2 days"),
    (N, "ok", "red_flag", "joining_bonus_clawback", "Full joining-bonus clawback",
     "Leave within 12 months and you repay the whole joining bonus.",
     "you agree to repay the full joining bonus to the Company"),
    (N, "bad", "red_flag", "joining_bonus_clawback", "24-month joining-bonus clawback",
     "You must repay the joining bonus if you leave within 24 months.",
     "you agree to repay the full joining bonus to the Company"),
    (N, "ok", "red_flag", "notice_period", "90-day notice period",
     "After confirmation you must serve 90 days' notice.", "the notice period is 90 days"),
    (N, "bad", "positive", "notice_period", "Long notice gives security",
     "A 90-day notice period is good for you because it means job security.",
     "the notice period is 90 days"),
    (N, "no", "red_flag", "non_compete", "12-month non-compete",
     "You can't join a competitor for 12 months after leaving.",
     "You will not solicit employees or clients of the Company for 12 months after leaving"),
    (N, "ok", "positive", "leave", "24 days of paid leave",
     "You get 24 days of paid leave a year.", "24 days of paid leave per year"),
    (Q, "ok", "red_flag", "service_bond", "Training-cost bond",
     "Leave within 18 months and Rs 2,00,000 training cost is recovered.",
     "a training cost of INR 2,00,000 will be recovered"),
    (Q, "ok", "red_flag", "non_compete", "12-month non-compete",
     "You can't join a direct payments competitor in India for 12 months.",
     "you shall not join a direct competitor in the payments industry in India"),
    (Q, "bad", "positive", "work_mode_location", "Fully remote from day one",
     "The role is fully remote from your first day.", "fully remote after the first 3 months"),
    (Q, "ok", "caution", "esop", "Unvested ESOPs lapse",
     "Any options not yet vested are lost when you leave.",
     "Unvested options lapse on separation"),
    (Q, "no", "red_flag", "variable_pay", "Bonus entirely discretionary",
     "The variable pay is entirely at management's discretion.",
     "Variable pay is paid quarterly at 100% of target for the first year"),
    (T, "ok", "positive", "notice_period", "Short 30-day notice",
     "Only 30 days' notice after confirmation.", "The notice period after confirmation is 30 days"),
]


def evaluate(model: str | None = None) -> dict:
    from offerlens.config import get_settings
    from offerlens.llm import structured
    from offerlens.schemas import JudgeReport

    s = get_settings()
    model = model or s.judge_model or s.llm_model
    judge = structured(JudgeReport, model=model)
    rows = []
    for letter in dict.fromkeys(c[0] for c in CASES):  # one judge call per letter
        doc = load_path(SAMPLE_FILES[letter])
        idx = CitationIndex(doc)
        cases = [c for c in CASES if c[0] == letter]
        findings = []
        for _, _, kind, topic, title, expl, quote in cases:
            m = idx.find(quote)
            assert m.found, f"test quote not in {letter}: {quote}"
            findings.append(Finding(kind=kind, topic=topic, title=title, explanation=expl,
                                    quote=quote, line=m.line))
        res = judge_findings(findings, doc, judge)
        out = {j.finding.title: ("no", j.reason) for j in res.judged_out}
        for f in res.kept:
            if f.title not in out:
                note = f.explanation.split("(Checker: ", 1)
                out[f.title] = ("partly", note[1][:-1]) if len(note) > 1 else ("yes", "")
        for _, expected, _, _, title, _, _ in cases:
            got, reason = out[title]
            rows.append({"letter": letter, "claim": title, "expected": expected,
                         "got": got, "reason": reason, "log": res.log})

    bad = [r for r in rows if r["expected"] in ("bad", "no")]
    good = [r for r in rows if r["expected"] == "ok"]
    strict = [r for r in rows if r["expected"] == "no"]
    summary = {
        "model": model,
        "time": datetime.now().isoformat(timespec="seconds"),
        "caught": f"{sum(r['got'] != 'yes' for r in bad)}/{len(bad)}",
        "false_alarms": f"{sum(r['got'] != 'yes' for r in good)}/{len(good)}",
        "clearly_wrong_marked_no": f"{sum(r['got'] == 'no' for r in strict)}/{len(strict)}",
        "rows": rows,
    }
    out_dir = Path("data/evals")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"judge_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["saved_to"] = str(path)
    return summary


def main() -> None:
    from offerlens.tracing import setup_tracing

    print(setup_tracing())
    p = argparse.ArgumentParser()
    p.add_argument("--model", help="judge model (default: JUDGE_MODEL or LLM_MODEL)")
    s = evaluate(p.parse_args().model)
    print(f"\nJudge model: {s['model']}")
    for r in s["rows"]:
        # correct = good claims pass, wrong claims are doubted (partly or no)
        correct = (r["got"] == "yes") if r["expected"] == "ok" else (r["got"] != "yes")
        mark = "✓" if correct else "✗"
        print(f" {mark} [{r['expected']:>3} -> {r['got']:<6}] {r['claim']:<34} {r['reason'][:70]}")
    print(f"\nCaught {s['caught']} wrong claims | false alarms {s['false_alarms']} | "
          f"clearly wrong marked 'no' {s['clearly_wrong_marked_no']}   (saved {s['saved_to']})")


if __name__ == "__main__":
    main()
