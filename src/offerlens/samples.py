"""Hand-checked ground truth for the FICTIONAL letters in samples/offers/.

Used as UI presets, and as the answer key for the extraction eval.
"""

from pathlib import Path

from offerlens.schemas import OfferTerms, PayslipExtraction
from offerlens.tools.salary import CTCBreakdown

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "samples" / "offers"

SAMPLE_FILES: dict[str, Path] = {
    "NimbusCloud (sample)": SAMPLES_DIR / "offer_nimbuscloud.md",
    "QuillPay (sample)": SAMPLES_DIR / "offer_quillpay.md",
    "TealByte (sample, monthly table)": SAMPLES_DIR / "offer_tealbyte.md",
    "Corvexa (sample, fine print)": SAMPLES_DIR / "offer_corvexa.md",
}

SAMPLE_OFFERS: dict[str, CTCBreakdown] = {
    "NimbusCloud (sample)": CTCBreakdown(
        basic=720_000,
        hra=360_000,
        special_allowance=413_368,
        employer_pf=86_400,
        gratuity=34_632,
        insurance=15_000,
        variable_pay_target=170_600,
        joining_bonus=150_000,
        stated_ctc=1_800_000,
    ),
    "QuillPay (sample)": CTCBreakdown(
        basic=660_000,
        hra=264_000,
        special_allowance=599_688,
        employer_pf=21_600,
        gratuity=31_746,
        variable_pay_target=72_966,
        esop_annual_value=100_000,
        stated_ctc=1_650_000,
    ),
    "TealByte (sample, monthly table)": CTCBreakdown(
        basic=480_000,
        hra=240_000,
        special_allowance=300_312,
        employer_pf=21_600,
        gratuity=23_088,
        insurance=15_000,
        variable_pay_target=120_000,
        stated_ctc=1_200_000,
    ),
    "Corvexa (sample, fine print)": CTCBreakdown(
        basic=600_000,
        hra=300_000,
        special_allowance=360_500,  # annual column as written (12 x 30,000 = 3,60,000)
        employer_pf=21_600,
        gratuity=28_860,
        insurance=12_000,
        variable_pay_target=177_040,
        stated_ctc=1_500_000,
    ),
}

# Clause-review answer key: topics that MUST be flagged (red_flag or caution), and topics
# that must NOT be flagged as red flags because the letter doesn't contain them, and topics
# that must NOT be called 'missing info' (the letter states them, or there's nothing to miss).
SAMPLE_CLAUSE_KEY: dict[str, dict[str, set[str]]] = {
    "NimbusCloud (sample)": {
        "must_flag": {"joining_bonus_clawback", "notice_period", "variable_pay"},
        "no_red_flag": {"service_bond", "non_compete"},
        "not_missing": {"leave", "salary_structure", "esop", "notice_period", "probation",
                        "non_compete", "service_bond", "working_hours", "overtime_on_call"},
    },
    "QuillPay (sample)": {
        "must_flag": {"service_bond", "non_compete", "esop"},
        "no_red_flag": {"joining_bonus_clawback"},
        "not_missing": {"salary_structure", "notice_period", "probation", "non_compete",
                        "working_hours", "overtime_on_call"},
    },
    "TealByte (sample, monthly table)": {
        "must_flag": set(),
        "no_red_flag": {"joining_bonus_clawback", "service_bond", "non_compete", "notice_period"},
        "not_missing": {"leave", "salary_structure", "esop", "notice_period", "probation",
                        "non_compete", "service_bond", "joining_bonus_clawback",
                        "working_hours", "overtime_on_call"},
    },
    "Corvexa (sample, fine print)": {
        "must_flag": {"working_hours", "outside_work", "benefits_change", "role_change",
                      "acceptance_deadline"},
        "no_red_flag": {"joining_bonus_clawback", "service_bond", "non_compete"},
        "not_missing": {"leave", "salary_structure", "esop", "notice_period", "probation",
                        "non_compete", "service_bond", "joining_bonus_clawback"},
    },
}

SAMPLE_TERMS: dict[str, OfferTerms] = {
    "NimbusCloud (sample)": OfferTerms(
        company_name="NimbusCloud Technologies Pvt. Ltd.",
        role_title="Software Engineer II (Level L3)",
        location="Bengaluru",
        work_mode="hybrid",
        notice_period_days=90,
        probation_months=6,
        joining_bonus_clawback_months=12,
        non_solicit_months=12,
        annual_leave_days=24,
    ),
    "QuillPay (sample)": OfferTerms(
        company_name="QuillPay Fintech Pvt. Ltd.",
        role_title="Backend Engineer",
        location="Pune",
        work_mode="remote",
        notice_period_days=60,
        probation_months=3,
        service_bond_months=18,
        service_bond_amount=200_000,
        non_compete_months=12,
        esop_units=2000,
        esop_vesting_years=4,
        esop_cliff_months=12,
    ),
    "TealByte (sample, monthly table)": OfferTerms(
        company_name="TealByte Labs Pvt. Ltd.",
        role_title="Associate Software Engineer",
        location="Hyderabad",
        work_mode="office",
        notice_period_days=30,
        probation_months=6,
        annual_leave_days=18,
    ),
    "Corvexa (sample, fine print)": OfferTerms(
        company_name="Corvexa Systems Pvt. Ltd.",
        role_title="Senior Software Engineer",
        location="Chennai",
        work_mode="office",
        notice_period_days=60,
        probation_months=3,
        annual_leave_days=21,
    ),
}


# ---------- payslips (fictional): file, the offer they belong to, and the answer key ----------

PAYSLIPS_DIR = SAMPLES_DIR.parent / "payslips"

SAMPLE_PAYSLIPS: dict[str, dict] = {
    "QuillPay Dec 2026 (sample, correct)": {
        "file": PAYSLIPS_DIR / "payslip_quillpay_2026-12.md",
        "offer": "QuillPay (sample)",
        "expected": PayslipExtraction(
            company_name="QuillPay Fintech Pvt. Ltd.", pay_month=12, pay_year=2026,
            days_in_month=31, days_paid=31,
            basic=55_000, hra=22_000, special_allowance=49_974, gross_earnings_stated=126_974,
            employee_pf=1_800, professional_tax=200, income_tax=9_382,
            total_deductions_stated=11_382, net_pay_stated=115_592,
        ),
    },
    "NimbusCloud Nov 2026 (sample, has problems)": {
        "file": PAYSLIPS_DIR / "payslip_nimbuscloud_2026-11.md",
        "offer": "NimbusCloud (sample)",
        "expected": PayslipExtraction(
            company_name="NimbusCloud Technologies Pvt. Ltd.", pay_month=11, pay_year=2026,
            days_in_month=30, days_paid=30,
            basic=60_000, hra=28_000, special_allowance=34_447, gross_earnings_stated=122_447,
            employee_pf=7_200, professional_tax=200, income_tax=18_500,
            other_deductions=1_500, other_deduction_labels=["Canteen Recovery"],
            total_deductions_stated=27_400, net_pay_stated=95_047,
        ),
    },
}
