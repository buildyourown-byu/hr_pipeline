"""
Platoon splits with Bayesian regression to league mean.

Problem: raw same-hand splits over ~150 PA are noisy. A hitter with 12 HRs
in 150 PA vs. LHP looks like an 8% HR/PA true talent, but is probably closer
to 5%. Regressing pulls the estimate toward league average using a
"regression amount" — how many PA of league-average performance we mix in.

Standard sabermetric practice for HR rates: regress by ~600 PA for splits
(HR rates need bigger samples than BA/OBP).
"""
from __future__ import annotations
from dataclasses import dataclass

LEAGUE_HR_PER_PA_VS_RHP = 0.031
LEAGUE_HR_PER_PA_VS_LHP = 0.029
REGRESSION_PA = 600  # split-rate regression amount


@dataclass
class RawSplits:
    pa_vs_rhp: int
    hr_vs_rhp: int
    pa_vs_lhp: int
    hr_vs_lhp: int


def regress_split(observed_hr: int, observed_pa: int,
                  league_rate: float,
                  regression_pa: int = REGRESSION_PA) -> float:
    """
    Weighted average of observed rate and league rate.
    Weight on observed = observed_pa / (observed_pa + regression_pa)
    """
    if observed_pa <= 0:
        return league_rate
    weight = observed_pa / (observed_pa + regression_pa)
    observed_rate = observed_hr / observed_pa
    return weight * observed_rate + (1 - weight) * league_rate


def true_talent_splits(raw: RawSplits) -> tuple[float, float]:
    """Returns (regressed_hr_per_pa_vs_rhp, regressed_hr_per_pa_vs_lhp)."""
    vs_rhp = regress_split(raw.hr_vs_rhp, raw.pa_vs_rhp, LEAGUE_HR_PER_PA_VS_RHP)
    vs_lhp = regress_split(raw.hr_vs_lhp, raw.pa_vs_lhp, LEAGUE_HR_PER_PA_VS_LHP)
    return vs_rhp, vs_lhp


def effective_side(bats: str, throws: str) -> str:
    """Switch hitters bat opposite the pitcher's throwing hand."""
    if bats == "S":
        return "L" if throws == "R" else "R"
    return bats


def platoon_advantage(bats: str, throws: str) -> bool:
    """True if the hitter has the opposite-hand (favorable) matchup."""
    side = effective_side(bats, throws)
    return side != throws
