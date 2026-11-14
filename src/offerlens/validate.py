"""Deterministic checks on an extraction. No LLM involved.

Errors are written as feedback the extractor can act on in its next attempt.
Warnings are shown to the user but don't trigger a retry.
"""

from pydantic import BaseModel, Field

from offerlens.schemas import OfferExtraction


class ValidationReport(BaseModel):
    ok: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _inr(x: float) -> str:
    return f"Rs {round(x):,}"


def tolerance(stated: float) -> float:
    """Allowed rounding gap between stated CTC and the sum of components."""
    return max(1_000.0, 0.002 * stated)


def validate_extraction(ex: OfferExtraction) -> ValidationReport:
    errors: list[str] = []
    warnings: list[str] = []
    c = ex.ctc

    if not c.basic:
        errors.append("Basic salary is missing or zero. Every Indian CTC breakup has a Basic.")

    ctc = c.to_breakdown()
    stated = c.stated_ctc_annual

    # Insurance premiums are small; a large amount is usually a bonus in the wrong field
    if ctc.insurance and ctc.insurance > max(60_000, 0.04 * (stated or ctc.computed_ctc)):
        errors.append(
            f"insurance_annual is {_inr(ctc.insurance)}, far larger than a typical employer "
            "insurance premium. Check its label: bonus / incentive / variable pay belongs in "
            "variable_pay_annual. Use insurance_annual only for a rupee PREMIUM listed as part "
            "of CTC (not the sum insured / coverage amount)."
        )

    if stated is None:
        # Without the letter's total there is nothing to check the breakup against, so this
        # can never count as "verified". It's an error: the extractor retries, and if the
        # total is still missing the user is asked to review instead of seeing a green tick.
        errors.append(
            "stated_ctc_annual is missing, so the breakup can't be cross-checked. Look again for "
            "the letter's total annual package: it may be called CTC, Cost to Company, Total "
            "Compensation, Annual Package or 'X LPA'. Use the grand total, not a subtotal."
        )
    elif c.basic:
        computed = ctc.computed_ctc
        diff = stated - computed

        # Test the other reading of the table: does flipping monthly<->annual make it add up?
        other = "annual" if c.amounts_period == "monthly" else "monthly"
        flipped = c.model_copy(update={"amounts_period": other}).to_breakdown().computed_ctc
        near = max(tolerance(stated), 0.02 * stated)

        # Letters often show subtotals ("Total Cash (A)", "Gross") before the grand-total CTC
        subtotals = {
            ctc.fixed_cash,
            ctc.fixed_cash - ctc.employee_pf_in_ctc,
            ctc.basic + ctc.hra + ctc.special_allowance,
        }

        # A subtotal ("Total Cash", "Gross") copied in as a component: dropping it fixes the sum
        parts = {
            "basic": ctc.basic,
            "hra": ctc.hra,
            "special_allowance": ctc.special_allowance,
            "other_allowances": ctc.other_allowances,
        }
        subtotal_field = next(
            (n for n, v in parts.items() if v and abs(stated - (computed - v)) <= tolerance(stated)),
            None,
        )

        if abs(diff) <= tolerance(stated):
            pass
        elif subtotal_field:
            errors.append(
                f"{subtotal_field} ({_inr(parts[subtotal_field])}) looks like a SUBTOTAL row "
                "(like 'Total Cash' or 'Gross Salary'), not a component: without it the "
                "components add up exactly to the stated CTC. Leave subtotals out and put each "
                "real component in its own field."
            )
        elif diff < 0 and any(abs(stated - s) <= tolerance(stated) for s in subtotals):
            errors.append(
                f"The stated CTC you used ({_inr(stated)}) equals the fixed-pay subtotal "
                "(basic + HRA + allowances), not the total CTC. Letters often show a subtotal "
                "like 'Total Cash (A)' or 'Gross Salary' and then a larger grand total labelled "
                "CTC that also includes PF, gratuity, bonus etc. Use that grand total."
            )
        elif abs(stated - flipped) <= near:
            errors.append(
                f"Components add up to {_inr(computed)} but stated CTC is {_inr(stated)}. "
                f"Reading the salary-breakup table as {other.upper()} gives {_inr(flipped)}, "
                f"which matches: set amounts_period to '{other}' and keep the numbers exactly "
                "as written."
            )
        elif any(abs(diff - x) <= tolerance(stated) for x in (ctc.joining_bonus, ctc.esop_annual_value) if x):
            warnings.append(
                f"The letter's CTC ({_inr(stated)}) seems to include a one-time bonus or ESOPs. "
                "Recurring pay is lower than the headline number."
            )
        else:
            direction = "less" if diff > 0 else "more"
            errors.append(
                f"Components add up to {_inr(computed)}, which is {_inr(abs(diff))} {direction} "
                f"than the stated CTC {_inr(stated)}. Re-read the letter: a component may be "
                "missing, double-counted, put in the wrong field, or have a wrong digit. "
                "Only use numbers that appear in the letter."
            )

    fixed = ctc.fixed_cash
    if fixed and ctc.basic and not 0.2 <= ctc.basic / fixed <= 0.7:
        warnings.append(
            f"Basic is {ctc.basic / fixed:.0%} of fixed pay - unusual (typically 30-50%). "
            "Double-check the Basic figure."
        )
    t = ex.terms
    if t.joining_bonus_clawback_months and not c.joining_bonus:
        warnings.append("A joining-bonus clawback was found but no joining bonus amount.")

    return ValidationReport(ok=not errors, errors=errors, warnings=warnings)
