"""Payslip checks. Plain code, no AI.

Two different questions, kept apart on purpose:

1. validate_payslip(): are the payslip's OWN numbers consistent (earnings add up to gross,
   deductions to total, gross - deductions = net)? A failure means the AI misread the slip,
   so the agent retries with feedback.

2. check_against_offer(): does the slip match what the OFFER promised? A difference here is
   not an AI error - it's something to raise with HR, so it becomes a question, not a retry.
"""

from typing import Literal

from pydantic import BaseModel, Field

from offerlens.schemas import PayslipExtraction
from offerlens.tools.salary import CTCBreakdown, PersonalInputs, compute_in_hand
from offerlens.validate import ValidationReport, _inr

ROUNDING = 2  # payslips round each line; allow a couple of rupees on totals


def _sum(*xs: float | None) -> float:
    return sum(x or 0 for x in xs)


def earnings_total(p: PayslipExtraction) -> float:
    return _sum(p.basic, p.hra, p.special_allowance, p.other_earnings, p.one_time_earnings)


def deductions_total(p: PayslipExtraction) -> float:
    return _sum(p.employee_pf, p.professional_tax, p.income_tax, p.other_deductions)


def validate_payslip(p: PayslipExtraction) -> ValidationReport:
    errors, warnings = [], []
    if not p.basic:
        errors.append("Basic is missing or zero. Every Indian payslip shows Basic.")
    if p.net_pay_stated is None:
        errors.append("net_pay_stated is missing: look for Net Pay / Net Salary / Take Home.")

    earned, deducted = earnings_total(p), deductions_total(p)
    if p.gross_earnings_stated is not None and abs(earned - p.gross_earnings_stated) > ROUNDING:
        diff = p.gross_earnings_stated - earned
        errors.append(
            f"Earnings lines add up to {_inr(earned)} but the slip's gross is "
            f"{_inr(p.gross_earnings_stated)} ({_inr(abs(diff))} {'missing' if diff > 0 else 'too much'}). "
            "Put every other regular allowance in other_earnings and any bonus/arrears in "
            "one_time_earnings; don't count the gross line itself as an earning.")
    if p.total_deductions_stated is not None and abs(deducted - p.total_deductions_stated) > ROUNDING:
        diff = p.total_deductions_stated - deducted
        errors.append(
            f"Deduction lines add up to {_inr(deducted)} but the slip's total deductions are "
            f"{_inr(p.total_deductions_stated)} ({_inr(abs(diff))} "
            f"{'missing' if diff > 0 else 'too much'}). Put any other deduction (canteen, "
            "insurance, loan, LWF...) in other_deductions and name it in other_deduction_labels.")
    gross = p.gross_earnings_stated if p.gross_earnings_stated is not None else earned
    total = p.total_deductions_stated if p.total_deductions_stated is not None else deducted
    if p.net_pay_stated is not None and abs(gross - total - p.net_pay_stated) > ROUNDING:
        errors.append(
            f"Gross {_inr(gross)} minus deductions {_inr(total)} is {_inr(gross - total)}, but "
            f"net pay was read as {_inr(p.net_pay_stated)}. Re-read the net pay line.")

    if p.days_in_month and p.days_paid is not None and p.days_paid < p.days_in_month:
        warnings.append(f"Only {p.days_paid:g} of {p.days_in_month:g} days paid (loss of pay), "
                        "so this month's pay is lower than usual.")
    return ValidationReport(ok=not errors, errors=errors, warnings=warnings)


# ---------------------------------------------------------------- payslip vs offer

class PayslipLine(BaseModel):
    item: str
    expected: float | None  # per the offer, for this month
    actual: float | None    # on the payslip
    status: Literal["ok", "differs", "info"]
    note: str = ""


class PayslipCheck(BaseModel):
    lines: list[PayslipLine]
    hr_questions: list[str] = Field(default_factory=list)
    proration: float = 1.0  # days paid / days in month

    @property
    def problems(self) -> list[PayslipLine]:
        return [line for line in self.lines if line.status == "differs"]


TDS_BAND = 0.30  # TDS legitimately varies (declarations, joining month); flag beyond +/-30%


def _close(expected: float, actual: float) -> bool:
    return abs(expected - actual) <= max(10, 0.005 * expected)


def check_against_offer(p: PayslipExtraction, ctc: CTCBreakdown,
                        personal: PersonalInputs | None = None) -> PayslipCheck:
    personal = personal or PersonalInputs()
    pay = compute_in_hand(ctc, personal)
    k = (p.days_paid / p.days_in_month) if p.days_in_month and p.days_paid is not None else 1.0
    lines: list[PayslipLine] = []
    questions: list[str] = []

    for label, annual, actual in [
        ("Basic", ctc.basic, p.basic),
        ("HRA", ctc.hra, p.hra),
        ("Special allowance", ctc.special_allowance, p.special_allowance),
    ]:
        if not annual and not actual:
            continue
        expected = annual / 12 * k
        if actual is None:
            lines.append(PayslipLine(item=label, expected=expected, actual=None, status="differs",
                                     note="In your offer but not on the payslip."))
            questions.append(f"My offer includes {label} ({_inr(annual)} a year) but it isn't on "
                             "my payslip. Where is it paid?")
        elif _close(expected, actual):
            lines.append(PayslipLine(item=label, expected=expected, actual=actual, status="ok"))
        else:
            gap = actual - expected
            lines.append(PayslipLine(
                item=label, expected=expected, actual=actual, status="differs",
                note=f"{_inr(abs(gap))} {'more' if gap > 0 else 'less'} than the offer "
                     f"({_inr(annual)} a year ÷ 12{' × days paid' if k < 1 else ''})."))
            questions.append(f"My {label} is {_inr(actual)} on the payslip but my offer says "
                             f"{_inr(annual)} a year ({_inr(expected)} a month). Why the difference?")

    pf_expected = pay.employee_pf / 12 * k
    if p.employee_pf is not None:
        ok = _close(pf_expected, p.employee_pf)
        lines.append(PayslipLine(
            item="Your PF", expected=pf_expected, actual=p.employee_pf,
            status="ok" if ok else "differs",
            note="" if ok else "Usually 12% of basic, or capped at ₹1,800/month; check which "
                               "your employer uses."))
        if not ok:
            questions.append(f"My PF deduction is {_inr(p.employee_pf)} but I expected about "
                             f"{_inr(pf_expected)}. Is PF on full basic or capped?")

    if p.professional_tax is not None:
        lines.append(PayslipLine(item="Professional tax", expected=None, actual=p.professional_tax,
                                 status="info", note="Set by your state (often ₹200/month)."))

    tds_expected = pay.annual_tax_total / 12
    year_check = year_tax_check(p, ctc, personal)
    if year_check is not None:  # the slip has YTD figures: judge the whole year instead
        line, question = year_check
        lines.append(line)
        if question:
            questions.append(question)
    elif p.income_tax is not None:
        if tds_expected == 0:
            status = "ok" if p.income_tax == 0 else "differs"
            note = "" if status == "ok" else "We expect no tax for this offer this year."
        else:
            ratio = p.income_tax / tds_expected
            status = "ok" if abs(ratio - 1) <= TDS_BAND else "differs"
            note = ("Projected over 12 months this matches the year's expected tax "
                    f"({_inr(pay.annual_tax_total)}, {pay.regime} regime)." if status == "ok" else
                    f"{ratio:.0%} of the expected {_inr(tds_expected)} a month "
                    f"({_inr(pay.annual_tax_total)} a year, {pay.regime} regime). ")
            if status == "differs":
                note += ("Too high may mean the old regime was applied, investment proofs are "
                         "missing, or you joined mid-year (tax spread over fewer months)."
                         if ratio > 1 else
                         "Too low means you may owe more later in the year or at filing.")
                questions.append(
                    f"My tax deduction is {_inr(p.income_tax)} this month, but I expected about "
                    f"{_inr(tds_expected)} ({pay.regime} regime). Which regime and declarations "
                    "is payroll using?")
        lines.append(PayslipLine(item="Income tax (TDS)", expected=tds_expected,
                                 actual=p.income_tax, status=status, note=note))

    if p.other_deductions:
        names = ", ".join(p.other_deduction_labels) or "other deductions"
        lines.append(PayslipLine(item=f"Other deductions ({names})", expected=0,
                                 actual=p.other_deductions, status="differs",
                                 note="Not part of your offer."))
        questions.append(f"What is the {names} deduction of {_inr(p.other_deductions)} for, and "
                         "did I agree to it?")

    if p.one_time_earnings:
        lines.append(PayslipLine(item="One-time earnings (bonus, arrears...)", expected=None,
                                 actual=p.one_time_earnings, status="info",
                                 note="Not a monthly amount; it also raises this month's tax."))

    if p.net_pay_stated is not None:
        expected_net = pay.monthly_in_hand * k
        lines.append(PayslipLine(
            item="Net pay", expected=expected_net, actual=p.net_pay_stated,
            status="ok" if abs(p.net_pay_stated - expected_net) <= max(100, 0.01 * expected_net)
            else "info",
            note="Follows from the lines above (expected = year-1 monthly in-hand, "
                 "payroll-style)."))

    return PayslipCheck(lines=lines, hr_questions=questions, proration=k)


# ---------------------------------------------------------------- current salary from a payslip
# For when the offer letter is out of date (appraisals): the payslip has the CURRENT breakup,
# a revision letter usually has only the new total CTC. Together they describe today's salary.

GRATUITY_RATE = 0.0481  # 15/26 days of basic per year of service: the standard CTC formula


class SalaryEstimate(BaseModel):
    ctc: CTCBreakdown       # today's salary, rebuilt from the payslip (+ the CTC you entered)
    fixed_annual: float     # regular monthly pay x 12
    employer_pf: float
    gratuity: float
    estimated_without_bonus: float
    stated_ctc: float | None
    remainder: float | None  # stated CTC - estimate: most likely bonus target + other items
    assumptions: list[str]
    warnings: list[str] = Field(default_factory=list)


def estimate_from_payslip(p: PayslipExtraction, stated_ctc: float | None = None
                          ) -> SalaryEstimate:
    """Rebuild an annual salary from one month's payslip. Plain arithmetic, every assumption
    listed: employer PF = your PF, gratuity = 4.81% of basic, and whatever the stated CTC has on
    top is treated as the yearly bonus target (for the tax estimate)."""
    k = (p.days_paid / p.days_in_month) if p.days_in_month and p.days_paid else 1.0

    def full_year(monthly: float | None) -> float:
        return (monthly or 0) / k * 12  # undo loss-of-pay proration, then x 12

    basic, hra = full_year(p.basic), full_year(p.hra)
    special, other = full_year(p.special_allowance), full_year(p.other_earnings)
    fixed = basic + hra + special + other
    employer_pf = full_year(p.employee_pf)
    gratuity = GRATUITY_RATE * basic
    estimate = fixed + employer_pf + gratuity

    assumptions = [
        "Fixed pay = this month's regular earnings × 12"
        + (f" (scaled up from {p.days_paid:g} of {p.days_in_month:g} paid days)" if k < 1 else ""),
        "Employer PF = the same as your PF deduction (the usual rule)",
        "Gratuity = 4.81% of annual basic (the standard CTC formula)",
    ]
    if p.one_time_earnings:
        assumptions.append("One-time earnings this month (bonus, arrears) are left out of fixed pay")
    warnings: list[str] = []
    remainder = None
    variable = 0.0
    if stated_ctc:
        remainder = stated_ctc - estimate
        if remainder >= 0:
            variable = remainder
            assumptions.append(
                f"The rest of your CTC ({_inr(remainder)}) is treated as your yearly bonus "
                "target. It can also include insurance, or your own PF if your company counts "
                "it inside CTC.")
        else:
            warnings.append(
                f"This payslip adds up to {_inr(estimate)} a year, {_inr(-remainder)} more than "
                f"the CTC you entered ({_inr(stated_ctc)}). Is the CTC from your latest "
                "revision letter, and does this month include arrears?")
    else:
        assumptions.append("No CTC entered, so no bonus is included in the tax estimate")

    ctc = CTCBreakdown(basic=basic, hra=hra, special_allowance=special, other_allowances=other,
                       employer_pf=employer_pf, gratuity=gratuity, variable_pay_target=variable,
                       stated_ctc=stated_ctc)
    return SalaryEstimate(ctc=ctc, fixed_annual=fixed, employer_pf=employer_pf,
                          gratuity=gratuity, estimated_without_bonus=estimate,
                          stated_ctc=stated_ctc, remainder=remainder,
                          assumptions=assumptions, warnings=warnings)


# ---------------------------------------------------------------- whole-year tax from YTD figures

YEAR_TAX_TOLERANCE = 0.10  # within 10% (or Rs 2,000) of the year's tax counts as on track


def fy_month(calendar_month: int) -> int:
    """April = 1 ... March = 12 (the Indian financial year)."""
    return (calendar_month - 4) % 12 + 1


def year_tax_check(p: PayslipExtraction, ctc: CTCBreakdown, personal: PersonalInputs
                   ) -> tuple[PayslipLine, str | None] | None:
    """Is TDS on track for the WHOLE financial year? Uses the slip's YTD tax, so a bonus paid
    earlier in the year (which raises later months' TDS) no longer looks like over-deduction.

    Tax due    = tax on (this month's regular pay x 12 + bonus already paid this year, or the
                 expected bonus if none has been paid yet)
    Tax paid   = tax deducted so far + remaining months x this month's deduction
    Returns None when the slip has no YTD tax or month (the monthly check is used instead)."""
    if p.income_tax_ytd is None or p.income_tax is None or not p.pay_month:
        return None
    months_left = 12 - fy_month(p.pay_month)
    bonus_paid = p.one_time_earnings_ytd or 0
    year = estimate_from_payslip(p).ctc.model_copy(update={
        # a bonus already paid is income for sure; otherwise expect the target from the CTC
        "variable_pay_target": 0 if bonus_paid else ctc.variable_pay_target,
        "joining_bonus": bonus_paid,
    })
    pay = compute_in_hand(year, personal)
    due = pay.annual_tax_total
    projected = p.income_tax_ytd + months_left * p.income_tax
    income = year.fixed_cash + bonus_paid + (
        0 if bonus_paid else ctc.variable_pay_target * personal.variable_payout_pct)
    how = (f"{_inr(p.income_tax_ytd)} deducted so far + {months_left} more month(s) × "
           f"{_inr(p.income_tax)} = {_inr(projected)} for the year. Tax due on "
           f"{_inr(income)} ({'incl. ' + _inr(bonus_paid) + ' bonus already paid' if bonus_paid else 'incl. expected bonus'}"
           f", {pay.regime} regime) is {_inr(due)}.")
    gap = projected - due
    if abs(gap) <= max(YEAR_TAX_TOLERANCE * due, 2_000):
        return PayslipLine(item="Income tax (TDS), whole year", expected=due, actual=projected,
                           status="ok", note="On track. " + how), None
    note = (f"{_inr(abs(gap))} {'more' if gap > 0 else 'less'} than needed. " + how + " "
            + ("You'd get the extra back as a refund when you file, but you could ask payroll "
               "to recheck your regime and declarations." if gap > 0 else
               "You may owe the difference when you file. Check that payroll has your latest "
               "salary and bonus."))
    question = (f"By my estimate I'll have paid {_inr(projected)} in tax this year but owe about "
                f"{_inr(due)} ({pay.regime} regime). Can you check my projected income, regime "
                "and declarations?")
    return PayslipLine(item="Income tax (TDS), whole year", expected=due, actual=projected,
                       status="differs", note=note), question
