"""Payslip: arithmetic check, comparison with the offer, and the extract<->validate loop."""

from langchain_core.messages import HumanMessage

from offerlens.agents.payslip import read_payslip
from offerlens.ingest import load_path
from offerlens.payslip import check_against_offer, validate_payslip
from offerlens.samples import SAMPLE_OFFERS, SAMPLE_PAYSLIPS

GOOD = SAMPLE_PAYSLIPS["QuillPay Dec 2026 (sample, correct)"]
BAD = SAMPLE_PAYSLIPS["NimbusCloud Nov 2026 (sample, has problems)"]


def slip(sample, **changes):
    return sample["expected"].model_copy(update=changes)


# ---------- 1. does the slip add up? (AI misreading -> retry) ----------

def test_both_sample_slips_add_up():
    assert validate_payslip(slip(GOOD)).ok and validate_payslip(slip(BAD)).ok


def test_missed_deduction_line_is_caught_with_a_hint():
    r = validate_payslip(slip(BAD, other_deductions=None, other_deduction_labels=[]))
    assert not r.ok and "₹1,500 missing" in r.errors[0] and "other_deductions" in r.errors[0]


def test_wrong_net_pay_is_caught():
    r = validate_payslip(slip(GOOD, net_pay_stated=151_592))  # transposed digits
    assert not r.ok and "Re-read the net pay line" in r.errors[0]


def test_loss_of_pay_is_a_warning_not_an_error():
    r = validate_payslip(slip(GOOD, days_paid=29))
    assert r.ok and "loss of pay" in r.warnings[0]


# ---------- 2. does it match the offer? (difference -> HR question) ----------

def test_correct_slip_matches_its_offer():
    c = check_against_offer(slip(GOOD), SAMPLE_OFFERS[GOOD["offer"]])
    assert c.problems == [] and c.hr_questions == []
    assert next(line for line in c.lines if line.item == "Net pay").status == "ok"


def test_planted_problems_are_each_caught_with_an_hr_question():
    c = check_against_offer(slip(BAD), SAMPLE_OFFERS[BAD["offer"]])
    assert {line.item.split(" (")[0] for line in c.problems} == {
        "HRA", "Income tax", "Other deductions"}
    assert len(c.hr_questions) == 3
    assert any("Canteen Recovery" in q for q in c.hr_questions)


def test_loss_of_pay_scales_what_we_expect():
    # 29 of 31 days paid: a correctly prorated basic is NOT flagged
    k = 29 / 31
    p = slip(GOOD, days_paid=29, basic=round(55_000 * k), hra=round(22_000 * k),
             special_allowance=round(49_974 * k))
    c = check_against_offer(p, SAMPLE_OFFERS[GOOD["offer"]])
    assert [line for line in c.problems if line.item in ("Basic", "HRA", "Special allowance")] == []


def test_tax_within_normal_variation_is_ok():
    c = check_against_offer(slip(GOOD, income_tax=10_500), SAMPLE_OFFERS[GOOD["offer"]])
    assert next(line for line in c.lines if line.item == "Income tax (TDS)").status == "ok"


# ---------- 3. the agent loop ----------

class Scripted:
    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), []

    def __call__(self, messages):
        self.calls.append(messages)
        return self.outputs[min(len(self.calls), len(self.outputs)) - 1]


def test_misread_slip_is_retried_with_feedback_then_fixed():
    misread = slip(BAD, other_deductions=None, other_deduction_labels=[])
    fake = Scripted(misread, slip(BAD))
    res = read_payslip(load_path(BAD["file"]), fake)
    assert res.attempts == 2 and not res.needs_review
    feedback = [m for m in fake.calls[1] if isinstance(m, HumanMessage)][-1].content
    assert "other_deductions" in feedback


def test_unfixable_slip_is_flagged_for_review():
    res = read_payslip(load_path(GOOD["file"]), Scripted(slip(GOOD, net_pay_stated=1)))
    assert res.attempts == 3 and res.needs_review


# ---------- current salary from a payslip (offer letter out of date) ----------

def test_payslip_plus_total_ctc_rebuilds_the_offer_exactly():
    from offerlens.payslip import estimate_from_payslip

    e = estimate_from_payslip(slip(GOOD), stated_ctc=1_650_000)
    offer = SAMPLE_OFFERS[GOOD["offer"]]
    assert round(e.fixed_annual) == offer.fixed_cash
    assert round(e.employer_pf) == offer.employer_pf and round(e.gratuity) == offer.gratuity
    assert round(e.remainder) == offer.variable_pay_target  # the bonus target, recovered


def test_tax_is_checked_against_the_current_salary():
    from offerlens.payslip import estimate_from_payslip

    good = estimate_from_payslip(slip(GOOD), stated_ctc=1_650_000)
    tax = next(x for x in check_against_offer(slip(GOOD), good.ctc).lines if x.item.startswith("Income"))
    assert tax.status == "ok"
    bad = estimate_from_payslip(slip(BAD), stated_ctc=1_800_000)
    tax = next(x for x in check_against_offer(slip(BAD), bad.ctc).lines if x.item.startswith("Income"))
    assert tax.status == "differs"  # NimbusCloud's planted over-deduction is still caught


def test_loss_of_pay_is_undone_before_annualising():
    from offerlens.payslip import estimate_from_payslip

    k = 29 / 31
    p = slip(GOOD, days_paid=29, basic=55_000 * k, hra=22_000 * k, special_allowance=49_974 * k,
             employee_pf=1_800 * k)
    assert round(estimate_from_payslip(p).fixed_annual) == 1_523_688
    assert "scaled up from 29 of 31" in estimate_from_payslip(p).assumptions[0]


def test_without_a_ctc_no_bonus_is_assumed():
    from offerlens.payslip import estimate_from_payslip

    e = estimate_from_payslip(slip(GOOD))
    assert e.remainder is None and e.ctc.variable_pay_target == 0
    assert any("No CTC entered" in a for a in e.assumptions)


def test_ctc_lower_than_the_payslip_is_questioned():
    from offerlens.payslip import estimate_from_payslip

    e = estimate_from_payslip(slip(GOOD), stated_ctc=1_400_000)  # e.g. an old letter's CTC
    assert e.warnings and "more than" in e.warnings[0] and e.ctc.variable_pay_target == 0


# ---------- whole-year tax from the year-to-date columns ----------

def _mid_year_slip(**changes):
    """Fictional November slip: bonus paid earlier this year, so monthly tax looks high."""
    from offerlens.schemas import PayslipExtraction

    base = {"pay_month": 11, "pay_year": 2026, "days_in_month": 30, "days_paid": 30,
            "basic": 50_000, "hra": 20_000, "special_allowance": 35_000,
            "gross_earnings_stated": 105_000, "employee_pf": 1_800, "professional_tax": 200,
            "income_tax": 9_000, "total_deductions_stated": 11_000, "net_pay_stated": 94_000,
            "one_time_earnings_ytd": 150_000}
    base.update(changes)
    return PayslipExtraction(**base)


def _year_line(p, ctc=None):
    from offerlens.payslip import estimate_from_payslip

    ctc = ctc or estimate_from_payslip(p).ctc
    return next(x for x in check_against_offer(p, ctc).lines if x.item.startswith("Income tax"))


def test_fy_month_counts_from_april():
    from offerlens.payslip import fy_month

    assert [fy_month(m) for m in (4, 11, 12, 1, 3)] == [1, 8, 9, 10, 12]


def test_bonus_paid_earlier_makes_high_monthly_tax_correct_for_the_year():
    due = _year_line(_mid_year_slip(income_tax_ytd=0)).expected  # the year's tax due
    # deducted so far chosen so the year lands within Rs 1,000 of the tax due
    p = _mid_year_slip(income_tax_ytd=due - 4 * 9_000 + 1_000)
    line = _year_line(p)
    assert line.item == "Income tax (TDS), whole year" and line.status == "ok"
    assert "already paid" in line.note and "4 more month(s)" in line.note
    # without YTD figures, the old month-by-month check would have flagged the same slip
    monthly = _year_line(_mid_year_slip(income_tax_ytd=None, one_time_earnings_ytd=None))
    assert monthly.item == "Income tax (TDS)" and monthly.status == "differs"


def test_under_deduction_over_the_year_is_flagged():
    due = _year_line(_mid_year_slip(income_tax_ytd=0)).expected
    line = _year_line(_mid_year_slip(income_tax_ytd=due - 4 * 9_000 - 30_000))
    assert line.status == "differs" and "less than needed" in line.note
    assert "owe the difference" in line.note
