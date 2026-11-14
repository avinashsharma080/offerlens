from offerlens.tools.salary import CTCBreakdown, PersonalInputs, compute_in_hand, hra_exemption


def sample_ctc(**overrides) -> CTCBreakdown:
    base = {
        "basic": 600_000,
        "hra": 240_000,
        "special_allowance": 360_000,
        "employer_pf": 72_000,
        "gratuity": 28_860,
        "variable_pay_target": 100_000,
        "stated_ctc": 1_400_860,
    }
    base.update(overrides)
    return CTCBreakdown(**base)


def test_hra_exemption_rules():
    # metro: least of 2.4L received, 3L-60k rent excess, 50% basic -> 2.4L
    assert hra_exemption(240_000, 600_000, 300_000, metro_city=True) == 240_000
    # non-metro: rent excess (2.4L - 60k = 1.8L) is the smallest
    assert hra_exemption(240_000, 600_000, 240_000, metro_city=False) == 180_000
    assert hra_exemption(240_000, 600_000, 0, metro_city=True) == 0


def test_ctc_totals():
    c = sample_ctc()
    assert c.fixed_cash == 1_200_000
    assert c.computed_ctc == 1_400_860


def test_in_hand_new_regime_auto_selected():
    r = compute_in_hand(sample_ctc())
    assert r.regime == "new"
    assert r.annual_tax_on_fixed == 0  # 12L fixed -> taxable 11.25L -> rebate
    assert r.annual_tax_total == 26_000  # 13L incl. variable -> marginal relief
    # payroll-style: (12L - 72k PF - 2.4k PT - 26k tax) / 12
    assert r.monthly_in_hand == 91_633
    assert r.monthly_in_hand_year2 == 91_633  # no joining bonus in this offer
    assert r.monthly_in_hand_no_bonus == 93_800  # (12L - 72k - 2.4k) / 12, zero tax
    assert r.first_year_take_home == 1_199_600
    assert r.non_cash_ctc == 100_860
    assert r.ctc_mismatch == 0


def test_forcing_old_regime():
    r = compute_in_hand(sample_ctc(), regime="old")
    assert r.regime == "old"
    assert r.annual_tax_total == 171_787
    assert r.other_regime_tax_total == 26_000


def test_ctc_mismatch_detected():
    r = compute_in_hand(sample_ctc(stated_ctc=1_500_000))
    assert r.ctc_mismatch == 99_140  # letter claims ~1L more than the breakup adds up to


def test_variable_payout_assumption_lowers_take_home():
    full = compute_in_hand(sample_ctc())
    partial = compute_in_hand(sample_ctc(), PersonalInputs(variable_payout_pct=0.5))
    assert partial.first_year_take_home < full.first_year_take_home
    assert partial.monthly_in_hand_no_bonus == full.monthly_in_hand_no_bonus  # fixed unaffected
    # half the bonus keeps income under the 12L rebate: no tax, so a HIGHER monthly credit
    assert partial.monthly_in_hand > full.monthly_in_hand


# ---------- the 12L rebate cliff (fictional numbers) ----------

def test_bonus_crossing_rebate_limit_is_flagged():
    # fixed 12.1L (taxable 11.35L, zero tax) + 1.5L bonus + 1L joining bonus
    c = sample_ctc(special_allowance=370_000, variable_pay_target=150_000,
                   joining_bonus=100_000, stated_ctc=None)
    r = compute_in_hand(c)
    assert r.annual_tax_on_fixed == 0
    assert r.annual_tax_total > 0
    assert r.monthly_in_hand < r.monthly_in_hand_year2 < r.monthly_in_hand_no_bonus
    assert r.bonus_tax_note and "zero-tax limit" in r.bonus_tax_note
    # well over a third of the bonuses goes to tax - more than the 30% top slab
    assert (r.annual_tax_total - r.annual_tax_on_fixed) / 250_000 > 0.30


def test_no_cliff_note_when_fixed_pay_already_taxed():
    c = sample_ctc(special_allowance=1_000_000, stated_ctc=None)  # fixed 18.4L
    assert compute_in_hand(c).bonus_tax_note is None


def test_no_cliff_note_when_everything_stays_under_limit():
    c = sample_ctc(special_allowance=200_000, variable_pay_target=50_000, stated_ctc=None)
    r = compute_in_hand(c)
    assert r.annual_tax_total == 0 and r.bonus_tax_note is None
