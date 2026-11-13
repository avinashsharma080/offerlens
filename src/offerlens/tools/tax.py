"""Deterministic income-tax calculator (old vs new regime). No LLM involved.

Simplifications (documented on purpose, shown to the user as "estimate"):
- Salaried resident individual below 60, salary income only.
- No marginal relief on surcharge (only matters above Rs 50 lakh).
"""

from typing import Literal

from pydantic import BaseModel, Field

from offerlens.tools.tax_rules import DEFAULT_FY, TAX_RULES

Regime = Literal["old", "new"]


class OldRegimeDeductions(BaseModel):
    """Inputs that only matter in the old regime. All amounts are annual, in rupees."""

    hra_exemption: float = Field(0, ge=0, description="Exempt HRA (see salary.hra_exemption)")
    section_80c: float = Field(0, ge=0, description="PF + ELSS + LIC + PPF etc. (capped at 1.5L)")
    section_80d: float = Field(0, ge=0, description="Health insurance premium")
    professional_tax: float = Field(0, ge=0)
    other_deductions: float = Field(0, ge=0, description="80CCD(1B) NPS, 24(b) home loan, etc.")


class TaxResult(BaseModel):
    regime: Regime
    fy: str
    gross_income: float
    taxable_income: float
    slab_tax: float
    rebate_87a: float
    surcharge: float
    cess: float
    total_tax: float
    effective_rate: float


def _slab_tax(income: float, slabs: list[tuple[float | None, float]]) -> float:
    tax, lower = 0.0, 0.0
    for upper, rate in slabs:
        if income <= lower:
            break
        top = income if upper is None else min(income, upper)
        tax += (top - lower) * rate
        if upper is None:
            break
        lower = upper
    return tax


def compute_tax(
    gross_income: float,
    regime: Regime = "new",
    deductions: OldRegimeDeductions | None = None,
    fy: str = DEFAULT_FY,
) -> TaxResult:
    """Annual income tax on salary income for one regime."""
    if gross_income < 0:
        raise ValueError("gross_income must be >= 0")
    rules = TAX_RULES[fy]
    r = rules[regime]

    taxable = gross_income - r["standard_deduction"]
    if regime == "old" and deductions:
        d = deductions
        taxable -= (
            d.hra_exemption
            + min(d.section_80c, r["limit_80c"])
            + d.section_80d
            + d.professional_tax
            + d.other_deductions
        )
    taxable = max(0.0, taxable)

    slab = _slab_tax(taxable, r["slabs"])

    # Section 87A rebate
    rebate = 0.0
    limit = r["rebate_87a_limit"]
    if taxable <= limit:
        rebate = min(slab, r["rebate_87a_max"])
    elif r["rebate_marginal_relief"]:
        # tax payable can't exceed the income earned above the rebate limit
        excess = taxable - limit
        if slab > excess:
            rebate = slab - excess
    tax_after_rebate = slab - rebate

    surcharge_rate = 0.0
    for threshold, rate in r["surcharge"]:
        if taxable > threshold:
            surcharge_rate = rate
    surcharge = tax_after_rebate * surcharge_rate

    cess = (tax_after_rebate + surcharge) * rules["cess"]
    total = round(tax_after_rebate + surcharge + cess)

    return TaxResult(
        regime=regime,
        fy=fy,
        gross_income=round(gross_income),
        taxable_income=round(taxable),
        slab_tax=round(slab),
        rebate_87a=round(rebate),
        surcharge=round(surcharge),
        cess=round(cess),
        total_tax=total,
        effective_rate=round(total / gross_income, 4) if gross_income else 0.0,
    )


class RegimeComparison(BaseModel):
    new: TaxResult
    old: TaxResult
    better_regime: Regime
    savings: float


def compare_regimes(
    gross_income: float,
    deductions: OldRegimeDeductions | None = None,
    fy: str = DEFAULT_FY,
) -> RegimeComparison:
    new = compute_tax(gross_income, "new", fy=fy)
    old = compute_tax(gross_income, "old", deductions, fy=fy)
    better: Regime = "new" if new.total_tax <= old.total_tax else "old"
    return RegimeComparison(
        new=new, old=old, better_regime=better, savings=abs(new.total_tax - old.total_tax)
    )
