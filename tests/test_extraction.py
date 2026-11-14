"""Extractor <-> Validator loop, tested with fake extractors (no LLM, no API key)."""

import pytest
from langchain_core.messages import HumanMessage

from offerlens.agents.extraction import ExtractionFailed, run_extraction
from offerlens.ingest import from_text
from offerlens.schemas import ExtractedCTC, OfferExtraction, OfferTerms
from offerlens.validate import validate_extraction

DOC = from_text("Offer letter for a fictional company. " * 5)


def tealbyte(period: str = "monthly", **ctc_overrides) -> OfferExtraction:
    """Correct extraction of the TealByte sample (monthly table) unless overridden."""
    ctc = {
        "amounts_period": period,
        "basic": 40_000,
        "hra": 20_000,
        "special_allowance": 25_026,
        "employer_pf": 1_800,
        "gratuity": 1_924,
        "insurance_annual": 15_000,
        "variable_pay_annual": 120_000,
        "stated_ctc_annual": 1_200_000,
    }
    ctc.update(ctc_overrides)
    return OfferExtraction(ctc=ExtractedCTC(**ctc), terms=OfferTerms(notice_period_days=30))


# ---------- validator ----------

def test_correct_extraction_passes():
    r = validate_extraction(tealbyte())
    assert r.ok, r.errors


def test_monthly_table_marked_annual_gets_specific_hint():
    r = validate_extraction(tealbyte(period="annual"))
    assert not r.ok
    assert "MONTHLY" in r.errors[0]


def test_wrong_digit_is_caught():
    r = validate_extraction(tealbyte(special_allowance=52_026))
    assert not r.ok
    assert "more than the stated CTC" in r.errors[0]


def test_ctc_including_joining_bonus_is_a_warning_not_error():
    ex = tealbyte(joining_bonus=100_000, stated_ctc_annual=1_300_000)
    r = validate_extraction(ex)
    assert r.ok
    assert any("one-time bonus" in w for w in r.warnings)


def test_missing_basic_is_error():
    assert not validate_extraction(tealbyte(basic=None)).ok


def test_missing_stated_ctc_is_never_verified():
    # Regression: a weak model that skipped the total got a green "verified" tick
    r = validate_extraction(tealbyte(stated_ctc_annual=None))
    assert not r.ok
    assert "stated_ctc_annual is missing" in r.errors[0]


def test_monthly_converted_to_annual_by_code():
    ctc = tealbyte().ctc.to_breakdown()
    assert ctc.basic == 480_000
    assert ctc.insurance == 15_000  # annual fields are not multiplied
    assert ctc.computed_ctc == 1_200_000


# ----- letters with a "Total Cash" subtotal and employee PF inside CTC (fictional numbers) -----

def subtotal_letter(**ctc_overrides) -> OfferExtraction:
    """Correct extraction: Basic+HRA+Special = 'Total Cash (A)' 12,00,000; CTC 13,92,060."""
    ctc = {
        "amounts_period": "annual",
        "basic": 600_000,
        "hra": 240_000,
        "special_allowance": 360_000,
        "employee_pf_in_ctc": 21_600,
        "employer_pf": 21_600,
        "gratuity": 28_860,
        "variable_pay_annual": 120_000,
        "stated_ctc_annual": 1_392_060,
    }
    ctc.update(ctc_overrides)
    return OfferExtraction(ctc=ExtractedCTC(**ctc), terms=OfferTerms())


def test_employee_pf_in_ctc_adds_up_and_is_deducted_once():
    ex = subtotal_letter()
    assert validate_extraction(ex).ok
    ctc = ex.ctc.to_breakdown()
    assert ctc.fixed_cash == 1_221_600  # gross includes your own PF...
    from offerlens.tools.salary import compute_in_hand

    r = compute_in_hand(ctc)
    assert r.employee_pf == 21_600  # ...which is deducted exactly once


def test_subtotal_used_as_stated_ctc_gets_specific_hint():
    r = validate_extraction(subtotal_letter(stated_ctc_annual=1_200_000))
    assert not r.ok
    assert "subtotal" in r.errors[0] and "grand total" in r.errors[0]


def test_subtotal_used_as_a_component_gets_specific_hint():
    # model copied 'Total Cash' 12,00,000 into other_allowances -> double counting
    r = validate_extraction(subtotal_letter(other_allowances=1_221_600))
    assert not r.ok
    assert any("SUBTOTAL" in e and "other_allowances" in e for e in r.errors)


def test_bonus_filed_as_insurance_is_caught():
    r = validate_extraction(subtotal_letter(variable_pay_annual=None, insurance_annual=120_000))
    assert not r.ok
    assert any("insurance_annual" in e and "variable_pay_annual" in e for e in r.errors)


def test_normal_insurance_premium_is_fine():
    ex = subtotal_letter(insurance_annual=15_000, stated_ctc_annual=1_407_060)
    assert validate_extraction(ex).ok


# ---------- monthly x 12 vs annual cross-check (fictional Corvexa sample) ----------

def corvexa(**monthly) -> OfferExtraction:
    from offerlens.schemas import MonthlyColumn

    cols = {"basic": 50_000, "hra": 25_000, "special_allowance": 30_000, "employer_pf": 1_800}
    cols.update(monthly)
    return OfferExtraction(
        ctc=ExtractedCTC(
            amounts_period="annual", basic=600_000, hra=300_000, special_allowance=360_500,
            employer_pf=21_600, gratuity=28_860, insurance_annual=12_000,
            variable_pay_annual=177_040, stated_ctc_annual=1_500_000,
            monthly_column=MonthlyColumn(**cols),
        ),
        terms=OfferTerms(),
    )


def test_letter_typo_between_columns_is_flagged_for_hr_not_retried():
    r = validate_extraction(corvexa())
    assert r.ok  # the extraction is right; the LETTER is inconsistent - no retry
    assert len(r.warnings) == 1 and "Special allowance" in r.warnings[0]
    assert len(r.hr_questions) == 1 and "corrected annexure" in r.hr_questions[0]


def test_rupee_rounding_between_columns_is_not_flagged():
    # a few rupees between 12 x monthly and the annual figure is rounding, not a typo
    ex = corvexa(special_allowance=30_042)  # 12 x 30,042 = 3,60,504 vs 3,60,500
    assert validate_extraction(ex).hr_questions == []


def test_monthly_column_never_changes_the_numbers():
    assert corvexa().ctc.to_breakdown().computed_ctc == 1_500_000
    assert corvexa().ctc.to_breakdown().guaranteed_ctc == 1_500_000 - 177_040


# ---------- graph loop ----------

class ScriptedExtractor:
    """Returns pre-scripted extractions in order and records the prompts it saw."""

    def __init__(self, *outputs: OfferExtraction):
        self.outputs = list(outputs)
        self.calls: list[list] = []

    def __call__(self, messages):
        self.calls.append(messages)
        return self.outputs[min(len(self.calls), len(self.outputs)) - 1]


def test_passes_first_try():
    fake = ScriptedExtractor(tealbyte())
    res = run_extraction(DOC, extract_fn=fake)
    assert res.attempts == 1 and not res.needs_review
    assert res.ctc.computed_ctc == 1_200_000


def test_retries_with_feedback_then_succeeds():
    fake = ScriptedExtractor(tealbyte(period="annual"), tealbyte())
    res = run_extraction(DOC, extract_fn=fake)
    assert res.attempts == 2 and res.report.ok
    # the second prompt must contain the validator's feedback
    feedback = [m for m in fake.calls[1] if isinstance(m, HumanMessage)][-1].content
    assert "MONTHLY" in feedback
    assert res.log == [
        "Attempt 1: extracted",
        res.log[1],  # failure message
        "Attempt 2: extracted",
        "Validation passed",
    ]
    assert res.log[1].startswith("Validation failed")


class FakeToolUseError(Exception):
    """Mimics a provider rejecting a malformed tool call (Groq 400 tool_use_failed)."""

    status_code = 400

    def __init__(self):
        super().__init__("tool call validation failed: missing properties: 'terms'")


class FlakyExtractor(ScriptedExtractor):
    """Raises the given exceptions first, then returns the scripted outputs."""

    def __init__(self, errors: list[Exception], *outputs: OfferExtraction):
        super().__init__(*outputs)
        self.errors = list(errors)

    def __call__(self, messages):
        if self.errors:
            self.calls.append(messages)
            raise self.errors.pop(0)
        self.calls.append(messages)
        return self.outputs[0]


def test_malformed_output_is_retried_with_feedback():
    fake = FlakyExtractor([FakeToolUseError()], tealbyte())
    res = run_extraction(DOC, extract_fn=fake)
    assert res.attempts == 2 and res.report.ok
    feedback = [m for m in fake.calls[1] if isinstance(m, HumanMessage)][-1].content
    assert "'ctc'" in feedback and "'terms'" in feedback


def test_real_errors_are_not_swallowed():
    fake = FlakyExtractor([PermissionError("invalid API key")], tealbyte())
    with pytest.raises(PermissionError):
        run_extraction(DOC, extract_fn=fake)


def test_always_malformed_raises_clear_error():
    fake = FlakyExtractor([FakeToolUseError() for _ in range(3)], tealbyte())
    with pytest.raises(ExtractionFailed, match="malformed output on all 3 attempts"):
        run_extraction(DOC, max_attempts=3, extract_fn=fake)


def test_gives_up_after_max_attempts_and_flags_review():
    fake = ScriptedExtractor(tealbyte(special_allowance=99_999))
    res = run_extraction(DOC, max_attempts=3, extract_fn=fake)
    assert res.attempts == 3
    assert res.needs_review
    assert len(fake.calls) == 3
