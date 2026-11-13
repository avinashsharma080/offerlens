"""Deterministic calculators. Agents call these as tools; the LLM never does the math."""

from offerlens.tools.salary import (
    CTCBreakdown,
    InHandResult,
    PersonalInputs,
    compute_in_hand,
    hra_exemption,
)
from offerlens.tools.tax import OldRegimeDeductions, compare_regimes, compute_tax

__all__ = [
    "CTCBreakdown",
    "InHandResult",
    "OldRegimeDeductions",
    "PersonalInputs",
    "compare_regimes",
    "compute_in_hand",
    "compute_tax",
    "hra_exemption",
]
