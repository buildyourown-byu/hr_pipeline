import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from math import isclose

from k_model import (
    KPitcher, KBatter, LineupContext, Umpire,
    log5_k, effective_side, per_hitter_k_rate,
    expected_batters_faced, apply_umpire,
    poisson_pmf, poisson_cdf, prob_at_least, prob_over_under,
    project_strikeouts, edge_vs_ou, edge_vs_alt, american_to_prob,
    LEAGUE_K_PER_PA,
)


# ---- log5 sanity ----

def test_log5_k_at_league_average_returns_league():
    r = log5_k(LEAGUE_K_PER_PA, LEAGUE_K_PER_PA)
    assert isclose(r, LEAGUE_K_PER_PA, abs_tol=1e-9)


def test_log5_k_high_pitcher_boosts_rate():
    r = log5_k(0.35, LEAGUE_K_PER_PA)
    assert r > LEAGUE_K_PER_PA


def test_log5_k_low_batter_rate_lowers_matchup():
    r = log5_k(LEAGUE_K_PER_PA, 0.15)
    assert r < LEAGUE_K_PER_PA


# ---- Side / split logic ----

def test_switch_hitter_side_flips_with_pitcher():
    p_r = KPitcher("R", 0.25, 0.25, 0.25, 0.11, 25, "R")
    p_l = KPitcher("L", 0.25, 0.25, 0.25, 0.11, 25, "L")
    s = KBatter("S", 0.20, 0.20, "S")
    assert effective_side(s, p_r) == "L"
    assert effective_side(s, p_l) == "R"


def test_per_hitter_k_rate_uses_correct_splits():
    p = KPitcher("P", 0.28, 0.30, 0.26, 0.13, 26, "R")
    b = KBatter("B", 0.22, 0.28, "L")   # vs RHP=0.22, vs LHP=0.28, bats L
    r = per_hitter_k_rate(p, b)
    # Should combine 0.30 (pitcher vs LHB) with 0.22 (batter vs RHP)
    expected = log5_k(0.30, 0.22)
    assert isclose(r, expected, abs_tol=1e-9)


# ---- Expected BF ----

def test_expected_bf_within_reasonable_range():
    p = KPitcher("P", 0.28, 0.30, 0.26, 0.13, 26, "R")
    lu = LineupContext(0.225, 9)
    bf = expected_batters_faced(p, lu, park_run_factor=1.0)
    assert 20 <= bf <= 28


def test_expected_bf_shorter_in_hitters_park():
    p = KPitcher("P", 0.28, 0.30, 0.26, 0.13, 26, "R")
    lu = LineupContext(0.225, 9)
    neutral = expected_batters_faced(p, lu, park_run_factor=1.0)
    coors = expected_batters_faced(p, lu, park_run_factor=1.30)
    assert coors < neutral


def test_expected_bf_shorter_vs_low_k_lineup():
    p = KPitcher("P", 0.28, 0.30, 0.26, 0.13, 26, "R")
    contact_lu = LineupContext(0.180, 9)
    normal_lu = LineupContext(0.225, 9)
    assert expected_batters_faced(p, contact_lu) < expected_batters_faced(p, normal_lu)


# ---- Umpire ----

def test_umpire_adds_to_rate():
    ump = Umpire("Tight zone", +0.020)
    assert apply_umpire(0.25, ump) == 0.270


def test_umpire_none_no_op():
    assert apply_umpire(0.25, None) == 0.25


def test_umpire_capped():
    ump = Umpire("insane", +0.5)
    assert apply_umpire(0.25, ump) <= 0.55


# ---- Poisson ----

def test_poisson_pmf_sums_to_one():
    lam = 6.0
    total = sum(poisson_pmf(k, lam) for k in range(40))
    assert isclose(total, 1.0, abs_tol=1e-6)


def test_poisson_cdf_monotonic():
    lam = 7.0
    values = [poisson_cdf(k, lam) for k in range(15)]
    assert all(values[i] <= values[i+1] for i in range(len(values)-1))


def test_prob_at_least_zero_is_one():
    assert prob_at_least(0, 5.0) == 1.0


def test_prob_over_under_half_line_no_push():
    over, under = prob_over_under(6.5, 7.0)
    assert isclose(over + under, 1.0, abs_tol=1e-9)


def test_prob_over_under_whole_line_split_push():
    over, under = prob_over_under(7, 7.0)
    assert isclose(over + under, 1.0, abs_tol=1e-9)


# ---- Full projection ----

def test_project_strikeouts_returns_valid_lambda():
    p = KPitcher("Cole", 0.310, 0.290, 0.325, 0.135, 26.5, "R")
    lu = LineupContext(0.230, 9)
    r = project_strikeouts(p, lu)
    assert 3 <= r["lambda"] <= 12
    assert 0 <= r["p_over_7_5"] <= 1


def test_high_k_pitcher_higher_lambda_than_low():
    lu = LineupContext(0.225, 9)
    high = KPitcher("H", 0.34, 0.33, 0.35, 0.15, 26, "R")
    low  = KPitcher("L", 0.18, 0.20, 0.17, 0.08, 24, "L")
    assert project_strikeouts(high, lu)["lambda"] > project_strikeouts(low, lu)["lambda"]


def test_umpire_boost_increases_lambda():
    p = KPitcher("Cole", 0.310, 0.290, 0.325, 0.135, 26.5, "R")
    lu = LineupContext(0.230, 9)
    neutral = project_strikeouts(p, lu)
    boosted = project_strikeouts(p, lu, umpire=Umpire("tight", 0.02))
    assert boosted["lambda"] > neutral["lambda"]


# ---- Market edges ----

def test_american_to_prob_positive():
    assert isclose(american_to_prob(+150), 0.40, abs_tol=1e-4)


def test_american_to_prob_negative():
    assert isclose(american_to_prob(-200), 2/3, abs_tol=1e-4)


def test_edge_vs_ou_flags_over_when_model_higher():
    # λ=8 vs a line of 6.5, market pricing over at -110 (~52.4%)
    e = edge_vs_ou(8.0, 6.5, over_odds=-110, under_odds=-110)
    assert e["best_side"] == "OVER"
    assert e["edge_over_pp"] > 0
    assert e["recommendation"].startswith("BET")


def test_edge_vs_ou_pass_when_no_edge():
    # λ=6.5 vs line 6.5 at fair pricing → no edge
    e = edge_vs_ou(6.5, 6.5, over_odds=-110, under_odds=-110)
    assert e["recommendation"] == "PASS"


def test_edge_vs_alt_flags_bet_on_undervalued_alt():
    # λ=9.5, market says 9+ Ks at +200 (33% implied). Model way higher.
    e = edge_vs_alt(9.5, threshold=9, odds=+200)
    assert e["recommendation"] == "BET"
    assert e["edge_pp"] > 0
