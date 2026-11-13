"""Indian income-tax rules for salaried individuals (resident, below 60), per financial year.

Kept as plain data so a new budget only means adding a new entry here.
VERIFY each year's values against incometax.gov.in before relying on them.

Slabs are (upper_limit, rate) pairs; None = no upper limit.
"""

INF = None

TAX_RULES: dict[str, dict] = {
    "FY2025-26": {
        "new": {
            "standard_deduction": 75_000,
            "slabs": [
                (400_000, 0.00),
                (800_000, 0.05),
                (1_200_000, 0.10),
                (1_600_000, 0.15),
                (2_000_000, 0.20),
                (2_400_000, 0.25),
                (INF, 0.30),
            ],
            # Sec 87A: full rebate if taxable income <= limit (with marginal relief above it)
            "rebate_87a_limit": 1_200_000,
            "rebate_87a_max": 60_000,
            "rebate_marginal_relief": True,
            # (income above, surcharge rate) - new regime capped at 25%
            "surcharge": [(5_000_000, 0.10), (10_000_000, 0.15), (20_000_000, 0.25)],
        },
        "old": {
            "standard_deduction": 50_000,
            "slabs": [
                (250_000, 0.00),
                (500_000, 0.05),
                (1_000_000, 0.20),
                (INF, 0.30),
            ],
            "rebate_87a_limit": 500_000,
            "rebate_87a_max": 12_500,
            "rebate_marginal_relief": False,
            "surcharge": [
                (5_000_000, 0.10),
                (10_000_000, 0.15),
                (20_000_000, 0.25),
                (50_000_000, 0.37),
            ],
            "limit_80c": 150_000,
        },
        "cess": 0.04,
    },
}

DEFAULT_FY = "FY2025-26"
