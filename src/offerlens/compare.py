"""Multi-offer comparison: facts and scoring. Pure code, no LLM.

Every offer becomes an `OfferFacts` row (same assumptions for all), then gets a 0-100 score
on each dimension relative to the other offers, weighted by the user's priorities.
The LLM later explains these numbers; it never produces them.
"""

from pydantic import BaseModel, Field

from offerlens.agents.offer import OfferAnalysis
from offerlens.tools.salary import PersonalInputs, compute_in_hand

# dimension key -> (label shown to the user, what a high score means)
DIMENSIONS: dict[str, tuple[str, str]] = {
    "guaranteed_pay": ("Guaranteed monthly pay", "in-hand each month even if no bonus is paid"),
    "total_first_year": ("Total money in year 1", "everything received incl. expected bonuses"),
    "upside": ("Bonus and stock upside", "variable pay and stock you could earn on top"),
    "flexibility": ("Remote / flexible work", "remote beats hybrid beats office"),
    "exit_freedom": ("Freedom to leave", "short notice, no bond, clawback or non-compete"),
    "low_risk": ("Fewer risky clauses", "fewer red flags and cautions in the letter"),
    "leave": ("Paid leave", "more paid leave days"),
}
DEFAULT_WEIGHT = 3  # on a 0-5 scale
WORK_MODE_SCORE = {"remote": 1.0, "hybrid": 0.6, "unspecified": 0.4, "office": 0.2}


class OfferFacts(BaseModel):
    """Everything the comparison (and the LLM's explanation) is allowed to use."""

    name: str
    stated_ctc: float | None
    guaranteed_ctc: float
    monthly_in_hand_no_bonus: float
    monthly_in_hand_year1: float
    first_year_take_home: float
    variable_pay_target: float
    esop_annual_value: float
    joining_bonus: float
    work_mode: str
    notice_period_days: int | None
    probation_months: int | None
    joining_bonus_clawback_months: int | None
    service_bond_months: int | None
    service_bond_amount: float | None
    non_compete_months: int | None
    annual_leave_days: int | None
    red_flags: list[str] = Field(default_factory=list)
    cautions: list[str] = Field(default_factory=list)
    positives: list[str] = Field(default_factory=list)
    not_stated: list[str] = Field(default_factory=list)
    salary_verified: bool = True


def build_facts(name: str, analysis: OfferAnalysis, personal: PersonalInputs) -> OfferFacts:
    if analysis.ctc is None:
        raise ValueError(f"'{name}' has no salary data to compare.")
    ctc, terms = analysis.ctc.ctc, analysis.ctc.extraction.terms
    pay = compute_in_hand(ctc, personal)

    def titles(kind: str) -> list[str]:
        return [f.title for f in analysis.findings if f.kind == kind]

    return OfferFacts(
        name=name,
        stated_ctc=ctc.stated_ctc,
        guaranteed_ctc=round(ctc.guaranteed_ctc),
        monthly_in_hand_no_bonus=pay.monthly_in_hand_no_bonus,
        monthly_in_hand_year1=pay.monthly_in_hand,
        first_year_take_home=pay.first_year_take_home,
        variable_pay_target=ctc.variable_pay_target,
        esop_annual_value=ctc.esop_annual_value,
        joining_bonus=ctc.joining_bonus,
        work_mode=terms.work_mode,
        notice_period_days=terms.notice_period_days,
        probation_months=terms.probation_months,
        joining_bonus_clawback_months=terms.joining_bonus_clawback_months,
        service_bond_months=terms.service_bond_months,
        service_bond_amount=terms.service_bond_amount,
        non_compete_months=terms.non_compete_months,
        annual_leave_days=terms.annual_leave_days,
        red_flags=titles("red_flag"),
        cautions=titles("caution"),
        positives=titles("positive"),
        not_stated=titles("missing_info"),
        salary_verified=analysis.ctc.report.ok,
    )


def raw_values(f: OfferFacts) -> dict[str, float | None]:
    """One number per dimension where HIGHER IS BETTER. None = unknown."""
    exit_penalty = (
        (f.notice_period_days or 0) / 30          # 30 days = 1 point, 90 days = 3
        + (f.non_compete_months or 0) / 6
        + (f.service_bond_months or 0) / 6
        + (1 if f.service_bond_amount else 0)
        + (f.joining_bonus_clawback_months or 0) / 6
    )
    return {
        "guaranteed_pay": f.monthly_in_hand_no_bonus,
        "total_first_year": f.first_year_take_home,
        "upside": f.variable_pay_target + f.esop_annual_value,
        "flexibility": WORK_MODE_SCORE.get(f.work_mode, 0.4),
        "exit_freedom": None if f.notice_period_days is None else -exit_penalty,
        "low_risk": -(2 * len(f.red_flags) + len(f.cautions)),
        "leave": f.annual_leave_days,
    }


class OfferScore(BaseModel):
    name: str
    total: float  # 0-100, weighted by the user's priorities
    by_dimension: dict[str, float]  # 0-100 relative to the other offers; 50 = unknown/tie


class ComparisonScores(BaseModel):
    weights: dict[str, int]
    ranking: list[OfferScore]  # best first
    best_per_dimension: dict[str, list[str]]  # dimension -> offer name(s) leading it
    unknowns: dict[str, list[str]]  # dimension -> offers where the letter doesn't say


def summarize(scores: ComparisonScores) -> str:
    """The headline, written by code from the scores, so it can never contradict them.
    Dimensions are listed in order of the user's priority; ones they gave 0 are left out."""
    top, *rest = scores.ranking
    totals = " vs ".join(f"{s.total:.0f}" for s in scores.ranking)
    lines = [f"{top.name} fits your priorities best ({totals})."]
    ordered = sorted(DIMENSIONS, key=lambda d: scores.weights[d], reverse=True)
    for s in scores.ranking:
        wins = [DIMENSIONS[d][0] for d in ordered
                if scores.weights[d] > 0 and scores.best_per_dimension.get(d) == [s.name]]
        if wins:
            lines.append(f"{s.name} is better on: {', '.join(wins)}.")
    if rest and top.total - rest[0].total < 10:
        lines.append("It's close: a small change in your priorities could flip the result.")
    return " ".join(lines)


def clean_weights(weights: dict | None) -> dict[str, int]:
    """Fill in defaults and clamp to 0-5, whatever the caller sent."""
    out = {}
    for key in DIMENSIONS:
        try:
            out[key] = max(0, min(5, int((weights or {}).get(key, DEFAULT_WEIGHT))))
        except (TypeError, ValueError):
            out[key] = DEFAULT_WEIGHT
    return out


def score_offers(facts: list[OfferFacts], weights: dict | None = None) -> ComparisonScores:
    if len(facts) < 2:
        raise ValueError("Need at least two offers to compare.")
    w = clean_weights(weights)
    raws = {f.name: raw_values(f) for f in facts}

    by_dim: dict[str, dict[str, float]] = {}
    best: dict[str, list[str]] = {}
    unknowns: dict[str, list[str]] = {}
    for dim in DIMENSIONS:
        known = {n: r[dim] for n, r in raws.items() if r[dim] is not None}
        unknowns[dim] = [n for n, r in raws.items() if r[dim] is None]
        lo, hi = (min(known.values()), max(known.values())) if known else (0, 0)
        scores = {}
        for name in raws:
            if name not in known or hi == lo:
                scores[name] = 50.0  # unknown or a tie: neutral
            else:
                scores[name] = round(100 * (known[name] - lo) / (hi - lo), 1)
        by_dim[dim] = scores
        best[dim] = [n for n, v in known.items() if v == hi] if known and hi != lo else []

    total_w = sum(w.values()) or 1
    ranking = [
        OfferScore(
            name=f.name,
            total=round(sum(w[d] * by_dim[d][f.name] for d in DIMENSIONS) / total_w, 1),
            by_dimension={d: by_dim[d][f.name] for d in DIMENSIONS},
        )
        for f in facts
    ]
    ranking.sort(key=lambda s: s.total, reverse=True)
    return ComparisonScores(
        weights=w, ranking=ranking, best_per_dimension=best,
        unknowns={d: u for d, u in unknowns.items() if u},
    )
