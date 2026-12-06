"""What the extraction agent must fill in from an offer letter.

Rules baked into the schema (and repeated in the prompt):
- Copy numbers exactly as written. The LLM never converts monthly -> annual; code does.
- None means "not mentioned in the letter". Never guess, never default to 0.
"""

from typing import Literal

from pydantic import BaseModel, Field

from offerlens.tools.salary import CTCBreakdown


class MonthlyColumn(BaseModel):
    """The monthly column of a table that shows BOTH monthly and annual amounts. Used only to
    cross-check the annual figures (12 x monthly should equal annual)."""

    basic: float | None = None
    hra: float | None = None
    special_allowance: float | None = None
    other_allowances: float | None = None
    employee_pf_in_ctc: float | None = None
    employer_pf: float | None = None


class ExtractedCTC(BaseModel):
    amounts_period: Literal["annual", "monthly"] = Field(
        description="Period of the salary-breakup amounts you copied (basic, HRA, special "
        "allowance, other allowances, PF, gratuity). If the table has BOTH monthly and annual "
        "columns, copy the annual column and set 'annual'."
    )
    basic: float | None = Field(None, description="Basic salary, as written")
    hra: float | None = Field(None, description="House Rent Allowance, as written")
    special_allowance: float | None = Field(
        None, description="Special / flexi / supplementary allowance, as written"
    )
    other_allowances: float | None = Field(
        None, description="Sum of any other fixed allowances paid in salary, as written"
    )
    employer_pf: float | None = Field(None, description="Employer's PF contribution, as written")
    employee_pf_in_ctc: float | None = Field(
        None,
        description="ONLY if the CTC table lists the EMPLOYEE's own PF contribution as a "
        "separate line that counts towards the CTC total, as written. Otherwise null.",
    )
    gratuity: float | None = Field(None, description="Gratuity, as written")

    insurance_annual: float | None = Field(
        None, description="Employer-paid insurance premium per year (only if a rupee amount)"
    )
    variable_pay_annual: float | None = Field(
        None, description="Target performance bonus / variable pay per year"
    )
    joining_bonus: float | None = Field(None, description="One-time joining / sign-on bonus")
    esop_annual_value: float | None = Field(
        None, description="Stated rupee value of stock grants per year, if given"
    )
    monthly_column: MonthlyColumn | None = Field(
        None,
        description="ONLY if the salary table has BOTH a monthly and an annual column: copy the "
        "MONTHLY column here exactly as written (the main fields hold the annual column). "
        "Otherwise null.",
    )
    stated_ctc_annual: float | None = Field(
        None,
        description="The FINAL total annual CTC in the letter, in rupees. Not a subtotal "
        "like 'Total Cash', 'Gross Salary' or 'Fixed Pay' - the grand total labelled CTC.",
    )

    def to_breakdown(self) -> CTCBreakdown:
        """Deterministic conversion to annual amounts (the LLM never does this math)."""
        k = 12 if self.amounts_period == "monthly" else 1

        def a(x: float | None) -> float:
            return (x or 0) * k

        return CTCBreakdown(
            basic=a(self.basic),
            hra=a(self.hra),
            special_allowance=a(self.special_allowance),
            other_allowances=a(self.other_allowances),
            employer_pf=a(self.employer_pf),
            employee_pf_in_ctc=a(self.employee_pf_in_ctc),
            gratuity=a(self.gratuity),
            insurance=self.insurance_annual or 0,
            variable_pay_target=self.variable_pay_annual or 0,
            joining_bonus=self.joining_bonus or 0,
            esop_annual_value=self.esop_annual_value or 0,
            stated_ctc=self.stated_ctc_annual,
        )


class OfferTerms(BaseModel):
    company_name: str | None = None
    role_title: str | None = None
    location: str | None = None
    work_mode: Literal["office", "hybrid", "remote", "unspecified"] = "unspecified"

    notice_period_days: int | None = Field(None, description="After confirmation")
    probation_months: int | None = None
    joining_bonus_clawback_months: int | None = Field(
        None, description="Repay joining bonus if you leave within this many months"
    )
    service_bond_months: int | None = Field(
        None, description="Minimum stay required by a bond / training agreement"
    )
    service_bond_amount: float | None = Field(
        None, description="Amount recoverable if the bond is broken"
    )
    non_compete_months: int | None = Field(
        None, description="Ban on joining competitors after leaving (not non-solicit)"
    )
    non_solicit_months: int | None = Field(
        None, description="Ban on poaching employees/clients after leaving"
    )
    esop_units: int | None = None
    esop_vesting_years: float | None = None
    esop_cliff_months: int | None = None
    annual_leave_days: int | None = Field(None, description="Only if a number is stated")


FindingKind = Literal["red_flag", "caution", "positive", "missing_info"]
Topic = Literal[
    "joining_bonus_clawback",
    "service_bond",
    "non_compete",
    "non_solicit",
    "notice_period",
    "probation",
    "variable_pay",
    "esop",
    "leave",
    "insurance_benefits",
    "work_mode_location",
    "termination",
    "salary_structure",
    "working_hours",       # e.g. "minimum 45 hours a week", 6-day weeks
    "overtime_on_call",    # extra hours / weekend / on-call / shifts, and whether they're paid
    "outside_work",        # bans on side jobs, freelancing, other paid activity
    "benefits_change",     # benefits/pay components the company can modify or withdraw
    "role_change",         # duties/role/team can be changed at the company's discretion
    "acceptance_deadline",
    "other",
]


class Finding(BaseModel):
    kind: FindingKind = Field(
        description="red_flag: can cost the candidate money or freedom. caution: worth "
        "understanding or negotiating. positive: genuinely favourable. missing_info: something "
        "important the letter does not state."
    )
    topic: Topic
    title: str = Field(description="Short headline, max 8 words")
    explanation: str = Field(description="Why it matters to the candidate, 1-2 plain sentences")
    quote: str | None = Field(
        None,
        description="REQUIRED unless kind is missing_info: the exact words from the letter "
        "(5-40 words, copied, not paraphrased) that support this finding.",
    )
    line: int | None = Field(None, description="Line number (from L<n>:) where the quote starts")
    ask_hr: str | None = Field(
        None, description="Optional: a specific question to ask or change to negotiate"
    )


class ClauseReview(BaseModel):
    findings: list[Finding] = Field(description="At most 10, most important first")
    summary: str = Field(description="One or two sentences: overall, how candidate-friendly is it?")


class OfferExtraction(BaseModel):
    ctc: ExtractedCTC
    terms: OfferTerms
    notes: list[str] = Field(
        default_factory=list,
        description="Anything ambiguous or unusual worth flagging to the user (short).",
    )


class OfferVerdict(BaseModel):
    name: str = Field(description="Offer name exactly as given in the facts")
    pros: list[str] = Field(description="Up to 4 short points in this offer's favour")
    cons: list[str] = Field(description="Up to 4 short points against it")
    negotiate: list[str] = Field(
        default_factory=list, description="Up to 3 concrete things to ask this employer for"
    )


class ComparisonNarrative(BaseModel):
    # No headline: the summary of which offer fits best is written by code from the scores
    # (compare.summarize), because the LLM's version sometimes contradicted them.
    offers: list[OfferVerdict]
    caveats: list[str] = Field(
        default_factory=list,
        description="Up to 3 things the comparison can't see (unknowns, unverified salary...)",
    )


class JudgeVerdict(BaseModel):
    id: int = Field(description="The id of the claim being judged")
    verdict: Literal["yes", "partly", "no"] = Field(
        description="yes: the letter text fully supports the claim. partly: the gist is right "
        "but a detail (number, duration, condition, severity) is wrong or overstated. no: the "
        "text says something different or the opposite, or doesn't say it."
    )
    reason: str = Field(description="One short sentence, citing what the text actually says")


class JudgeReport(BaseModel):
    verdicts: list[JudgeVerdict]


class PayslipExtraction(BaseModel):
    """One month's payslip. Copy amounts EXACTLY as written (monthly figures); None = not shown."""

    company_name: str | None = None
    pay_month: int | None = Field(None, ge=1, le=12, description="Month number, 1-12")
    pay_year: int | None = None
    days_in_month: float | None = Field(None, description="Working/calendar days in the month")
    days_paid: float | None = Field(None, description="Paid days (days in month minus LOP)")

    basic: float | None = None
    hra: float | None = None
    special_allowance: float | None = Field(None, description="Special / flexi allowance")
    other_earnings: float | None = Field(
        None, description="Sum of any OTHER regular earnings lines (conveyance, LTA...)")
    one_time_earnings: float | None = Field(
        None, description="Bonus, arrears, joining bonus or reimbursements paid this month")
    gross_earnings_stated: float | None = Field(None, description="Gross / total earnings line")

    employee_pf: float | None = Field(None, description="Employee's own PF contribution")
    professional_tax: float | None = None
    income_tax: float | None = Field(None, description="Income tax / TDS deducted this month")
    other_deductions: float | None = Field(
        None, description="Sum of any OTHER deductions (canteen, insurance, loans, LWF...)")
    other_deduction_labels: list[str] = Field(
        default_factory=list, description="Names of those other deductions, as written")
    total_deductions_stated: float | None = None
    net_pay_stated: float | None = Field(None, description="Net pay / take-home credited")

    # Year-to-date (financial year, April onwards), only if the slip has a YTD column
    income_tax_ytd: float | None = Field(
        None, description="Income tax deducted so far this financial year (YTD column)")
    one_time_earnings_ytd: float | None = Field(
        None, description="Sum of the YTD column for bonus / arrears / one-time lines "
        "(e.g. Performance Bonus paid earlier this year), even if this month shows '-'")
