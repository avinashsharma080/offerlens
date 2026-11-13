"""Expected values are hand-computed from the FY2025-26 slabs (see tax_rules.py)."""

import pytest

from offerlens.tools.tax import OldRegimeDeductions, compare_regimes, compute_tax


@pytest.mark.parametrize(
    "gross, expected",
    [
        (0, 0),
        (1_275_000, 0),  # taxable 12L -> fully covered by 87A rebate
        (1_285_000, 10_400),  # taxable 12.1L -> marginal relief caps tax at 10k (+4% cess)
        (1_375_000, 78_000),  # taxable 13L -> 75k slab tax, no relief, +cess
        (2_575_000, 343_200),  # taxable 25L -> 3.3L + cess
        (6_075_000, 1_578_720),  # taxable 60L -> 10% surcharge kicks in
    ],
)
def test_new_regime(gross, expected):
    assert compute_tax(gross, "new").total_tax == expected


@pytest.mark.parametrize(
    "gross, expected",
    [
        (550_000, 0),  # taxable 5L -> 87A rebate
        (1_050_000, 117_000),  # taxable 10L -> 1.125L + cess
    ],
)
def test_old_regime_no_deductions(gross, expected):
    assert compute_tax(gross, "old").total_tax == expected


def test_old_regime_80c_is_capped():
    d = OldRegimeDeductions(section_80c=200_000)  # only 1.5L counts
    r = compute_tax(1_500_000, "old", d)
    assert r.taxable_income == 1_300_000
    assert r.total_tax == 210_600


def test_new_regime_ignores_old_deductions():
    d = OldRegimeDeductions(section_80c=150_000, hra_exemption=200_000)
    assert compute_tax(2_000_000, "new", d) == compute_tax(2_000_000, "new")


def test_compare_regimes_picks_cheaper():
    big = OldRegimeDeductions(
        hra_exemption=300_000, section_80c=150_000, section_80d=25_000, other_deductions=250_000
    )
    cmp = compare_regimes(1_800_000, big)
    assert cmp.better_regime == "old"
    assert cmp.savings == cmp.new.total_tax - cmp.old.total_tax

    assert compare_regimes(1_800_000).better_regime == "new"


def test_negative_income_rejected():
    with pytest.raises(ValueError):
        compute_tax(-1)
