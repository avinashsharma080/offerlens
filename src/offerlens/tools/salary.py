"""CTC decoder: turn a CTC breakup into what actually reaches your bank. No LLM involved.

All amounts are ANNUAL rupees unless the field name says monthly.
"""

from pydantic import BaseModel, Field, computed_field

from offerlens.tools.tax import OldRegimeDeductions, Regime, compare_regimes, compute_tax
from offerlens.tools.tax_rules import DEFAULT_FY


class CTCBreakdown(BaseModel):
    """Structured CTC, as extracted from an offer letter (annual amounts)."""

    # Paid in your monthly salary
    basic: float = Field(ge=0)
    hra: float = Field(0, ge=0)
    special_allowance: float = Field(0, ge=0)
    other_allowances: float = Field(0, ge=0)
    employee_pf_in_ctc: float = Field(
        0,
        ge=0,
        description="Some companies list YOUR OWN PF contribution as a CTC line. It's part of "
        "gross salary (and taxable), then deducted before payout.",
    )

    # Part of CTC but never in your monthly salary
    employer_pf: float = Field(0, ge=0)
    gratuity: float = Field(0, ge=0)
    insurance: float = Field(0, ge=0, description="Employer-paid insurance premiums")

    # Not guaranteed / not recurring
    variable_pay_target: float = Field(0, ge=0)
    joining_bonus: float = Field(0, ge=0, description="One-time, first year only")
    esop_annual_value: float = Field(0, ge=0, description="Stated grant value per year, not cash")

    stated_ctc: float | None = Field(None, description="CTC figure written in the letter")

    @computed_field
    @property
    def fixed_cash(self) -> float:
        """Gross salary paid monthly, before your PF and tax are deducted."""
        return (
            self.basic
            + self.hra
            + self.special_allowance
            + self.other_allowances
            + self.employee_pf_in_ctc
        )

    @computed_field
    @property
    def computed_ctc(self) -> float:
        """Recurring CTC: fixed + employer costs + target variable (excludes one-time/ESOPs)."""
        return (
            self.fixed_cash
            + self.employer_pf
            + self.gratuity
            + self.insurance
            + self.variable_pay_target
        )


class PersonalInputs(BaseModel):
    """Things the offer letter doesn't know about you (needed for old-regime math)."""

    monthly_rent: float = Field(0, ge=0)
    metro_city: bool = True
    extra_80c: float = Field(0, ge=0, description="80C investments beyond your own PF")
    section_80d: float = Field(0, ge=0)
    other_deductions: float = Field(0, ge=0)
    professional_tax: float = Field(2_400, ge=0, description="State-dependent; ~2,400-2,500/yr")
    employee_pf: float | None = Field(
        None, description="Your PF contribution; defaults to the employer's share"
    )
    variable_payout_pct: float = Field(
        1.0, ge=0, le=2, description="Expected fraction of target variable actually paid"
    )


def hra_exemption(
    hra_received: float, basic: float, annual_rent: float, metro_city: bool
) -> float:
    """Sec 10(13A): least of HRA received, rent - 10% basic, 50%/40% of basic."""
    if annual_rent <= 0:
        return 0.0
    return max(
        0.0,
        min(hra_received, annual_rent - 0.10 * basic, (0.50 if metro_city else 0.40) * basic),
    )


class InHandResult(BaseModel):
    regime: Regime
    monthly_in_hand: float = Field(description="Guaranteed monthly credit from fixed pay")
    annual_fixed_take_home: float
    first_year_take_home: float = Field(description="Incl. expected variable + joining bonus")
    annual_tax_on_fixed: float
    annual_tax_total: float
    employee_pf: float
    professional_tax: float
    non_cash_ctc: float = Field(description="Employer PF + gratuity + insurance + ESOPs")
    ctc_mismatch: float | None = Field(
        None, description="stated_ctc - computed_ctc; non-zero means the breakup doesn't add up"
    )
    other_regime_tax_total: float
    note: str = "Estimate only. Verify against incometax.gov.in or a CA for filing."


def compute_in_hand(
    ctc: CTCBreakdown,
    personal: PersonalInputs | None = None,
    regime: Regime | None = None,
    fy: str = DEFAULT_FY,
) -> InHandResult:
    """CTC -> in-hand. If regime is None, the cheaper regime is chosen automatically."""
    p = personal or PersonalInputs()
    if p.employee_pf is not None:
        emp_pf = p.employee_pf
    else:  # the letter's figure for your PF if listed, else assume it mirrors the employer's
        emp_pf = ctc.employee_pf_in_ctc or ctc.employer_pf

    def deductions() -> OldRegimeDeductions:
        return OldRegimeDeductions(
            hra_exemption=hra_exemption(ctc.hra, ctc.basic, p.monthly_rent * 12, p.metro_city),
            section_80c=emp_pf + p.extra_80c,
            section_80d=p.section_80d,
            professional_tax=p.professional_tax,
            other_deductions=p.other_deductions,
        )

    variable = ctc.variable_pay_target * p.variable_payout_pct
    total_income = ctc.fixed_cash + variable + ctc.joining_bonus

    cmp = compare_regimes(total_income, deductions(), fy)
    chosen: Regime = regime or cmp.better_regime
    other: Regime = "old" if chosen == "new" else "new"

    tax_total = getattr(cmp, chosen).total_tax
    tax_fixed = compute_tax(
        ctc.fixed_cash, chosen, deductions() if chosen == "old" else None, fy
    ).total_tax

    fixed_take_home = ctc.fixed_cash - emp_pf - p.professional_tax - tax_fixed
    first_year = total_income - emp_pf - p.professional_tax - tax_total

    mismatch = None
    if ctc.stated_ctc is not None:
        mismatch = round(ctc.stated_ctc - ctc.computed_ctc)

    return InHandResult(
        regime=chosen,
        monthly_in_hand=round(fixed_take_home / 12),
        annual_fixed_take_home=round(fixed_take_home),
        first_year_take_home=round(first_year),
        annual_tax_on_fixed=tax_fixed,
        annual_tax_total=tax_total,
        employee_pf=round(emp_pf),
        professional_tax=round(p.professional_tax),
        non_cash_ctc=round(
            ctc.employer_pf + ctc.gratuity + ctc.insurance + ctc.esop_annual_value
        ),
        ctc_mismatch=mismatch,
        other_regime_tax_total=getattr(cmp, other).total_tax,
    )
