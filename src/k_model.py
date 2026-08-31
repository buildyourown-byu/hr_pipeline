"""
Strikeout Projection Model
---------------------------
Predict starter Ks per game, then price O/U and alt-line props via Poisson.

Core idea:
  1. Combine pitcher K/BF with opposing lineup K/PA using log5.
  2. Multiply by expected batters faced to get λ (mean K count).
  3. Use Poisson to compute P(Ks >= N) for any line the book offers.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import exp, factorial, lgamma
from typing import Literal

LEAGUE_K_PER_PA = 0.225  # ~22.5% MLB baseline strikeout rate


@dataclass
class KPitcher:
    name: str
    k_per_bf_overall: float
    k_per_bf_vs_lhb: float
    k_per_bf_vs_rhb: float
    swstr_rate: float               # swinging-strike% — stabilizes faster than K%
    avg_batters_faced: float        # season avg BF per start (proxy for stamina/leash)
    throws: Literal["L", "R"]


@dataclass
class KBatter:
    name: str
    k_per_pa_vs_rhp: float
    k_per_pa_vs_lhp: float
    bats: Literal["L", "R", "S"]


@dataclass
class LineupContext:
    """Aggregate lineup features for a K projection."""
    weighted_k_rate: float          # PA-weighted opposing lineup K%
    n_hitters: int


@dataclass
class Umpire:
    name: str
    k_rate_delta: float             # +0.02 = adds 2 pp to K probability


# ------------------------------------------------------------------
# Log5 (same formula, different rates)
# ------------------------------------------------------------------

def log5_k(pitcher_rate: float, batter_rate: float,
           league_rate: float = LEAGUE_K_PER_PA) -> float:
    num = (pitcher_rate * batter_rate) / league_rate
    denom = num + (1 - pitcher_rate) * (1 - batter_rate) / (1 - league_rate)
    return num / denom


# ------------------------------------------------------------------
# Effective side & split selection (mirrors HR model)
# ------------------------------------------------------------------

def effective_side(batter: KBatter, pitcher: KPitcher) -> str:
    if batter.bats == "S":
        return "L" if pitcher.throws == "R" else "R"
    return batter.bats


def per_hitter_k_rate(pitcher: KPitcher, batter: KBatter) -> float:
    side = effective_side(batter, pitcher)
    p_rate = pitcher.k_per_bf_vs_lhb if side == "L" else pitcher.k_per_bf_vs_rhb
    b_rate = batter.k_per_pa_vs_rhp if pitcher.throws == "R" else batter.k_per_pa_vs_lhp
    return log5_k(p_rate, b_rate)


# ------------------------------------------------------------------
# Expected batters faced — small model of its own
# ------------------------------------------------------------------

def expected_batters_faced(pitcher: KPitcher, lineup: LineupContext,
                           park_run_factor: float = 1.0) -> float:
    """
    Start from the pitcher's season-average BF, then adjust:
      - tough lineup (low K% = more contact) shortens starts slightly
      - hitter-friendly park shortens starts slightly
    Very rough — real version would model pitch counts.
    """
    base = pitcher.avg_batters_faced
    # If lineup makes lots of contact (low K%), pitcher tends to face fewer batters
    contact_adj = 1 - 0.5 * (LEAGUE_K_PER_PA - lineup.weighted_k_rate)
    park_adj = 1 / (park_run_factor ** 0.3)  # hitter's park -> shorter outings
    return max(15.0, min(32.0, base * contact_adj * park_adj))


# ------------------------------------------------------------------
# Umpire adjustment
# ------------------------------------------------------------------

def apply_umpire(k_rate: float, umpire: Umpire | None) -> float:
    if umpire is None:
        return k_rate
    return max(0.05, min(0.55, k_rate + umpire.k_rate_delta))


# ------------------------------------------------------------------
# Poisson math (no scipy dependency)
# ------------------------------------------------------------------

def poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    # log-space for numerical stability at higher k
    log_p = -lam + k * (0.0 if lam == 0 else __import__("math").log(lam)) - lgamma(k + 1)
    return exp(log_p)


def poisson_cdf(k: int, lam: float) -> float:
    return sum(poisson_pmf(i, lam) for i in range(k + 1))


def prob_at_least(k: int, lam: float) -> float:
    """P(Ks >= k) given projected mean lam."""
    if k <= 0:
        return 1.0
    return 1 - poisson_cdf(k - 1, lam)


def prob_over_under(line: float, lam: float) -> tuple[float, float]:
    """
    For a line like 6.5 -> (P(over), P(under)).
    Half lines have no push. Whole lines split the push mass evenly.
    """
    if line != int(line):
        threshold = int(line) + 1        # 6.5 -> need >= 7 for over
        p_over = prob_at_least(threshold, lam)
        return p_over, 1 - p_over
    n = int(line)
    p_push = poisson_pmf(n, lam)
    p_over = prob_at_least(n + 1, lam)
    p_under = 1 - p_over - p_push
    # convention: treat push as a wash — return no-vig-adjusted split
    if p_push > 0:
        p_over = p_over + p_push / 2
        p_under = p_under + p_push / 2
    return p_over, p_under


# ------------------------------------------------------------------
# Main projection function
# ------------------------------------------------------------------

def project_strikeouts(pitcher: KPitcher, lineup: LineupContext,
                       park_run_factor: float = 1.0,
                       umpire: Umpire | None = None) -> dict:
    """Returns λ (mean expected Ks) plus intermediate diagnostics."""
    matchup_k_rate = log5_k(pitcher.k_per_bf_overall, lineup.weighted_k_rate)
    matchup_k_rate = apply_umpire(matchup_k_rate, umpire)
    bf = expected_batters_faced(pitcher, lineup, park_run_factor)
    lam = matchup_k_rate * bf
    return {
        "pitcher": pitcher.name,
        "matchup_k_rate": round(matchup_k_rate, 4),
        "expected_bf": round(bf, 2),
        "lambda": round(lam, 3),
        "p_over_5_5": round(prob_over_under(5.5, lam)[0], 4),
        "p_over_6_5": round(prob_over_under(6.5, lam)[0], 4),
        "p_over_7_5": round(prob_over_under(7.5, lam)[0], 4),
        "p_over_8_5": round(prob_over_under(8.5, lam)[0], 4),
        "p_at_least_9": round(prob_at_least(9, lam), 4),
        "p_at_least_10": round(prob_at_least(10, lam), 4),
    }


# ------------------------------------------------------------------
# Edge vs. market — handles O/U and alt lines
# ------------------------------------------------------------------

def american_to_prob(odds: int) -> float:
    if odds > 0:
        return 100 / (odds + 100)
    return -odds / (-odds + 100)


def edge_vs_ou(lam: float, line: float, over_odds: int, under_odds: int) -> dict:
    p_over, p_under = prob_over_under(line, lam)
    m_over = american_to_prob(over_odds)
    m_under = american_to_prob(under_odds)
    edge_over = p_over - m_over
    edge_under = p_under - m_under
    side = "OVER" if edge_over > edge_under else "UNDER"
    best_edge = max(edge_over, edge_under)
    return {
        "line": line,
        "over_odds": over_odds, "under_odds": under_odds,
        "model_p_over": round(p_over, 4), "model_p_under": round(p_under, 4),
        "market_p_over": round(m_over, 4), "market_p_under": round(m_under, 4),
        "edge_over_pp": round(edge_over * 100, 2),
        "edge_under_pp": round(edge_under * 100, 2),
        "best_side": side,
        "best_edge_pp": round(best_edge * 100, 2),
        "recommendation": "BET " + side if best_edge > 0.03 else "PASS",
    }


def edge_vs_alt(lam: float, threshold: int, odds: int) -> dict:
    """For alt lines like 'Cole 9+ Ks +180'."""
    p_model = prob_at_least(threshold, lam)
    p_market = american_to_prob(odds)
    edge = p_model - p_market
    return {
        "threshold": threshold, "odds": odds,
        "model_prob": round(p_model, 4),
        "market_prob": round(p_market, 4),
        "edge_pp": round(edge * 100, 2),
        "recommendation": "BET" if edge > 0.03 else "PASS",
    }
