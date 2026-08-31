import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from hr_model import (
    Hitter, Pitcher, Park, Weather,
    log5_combine, effective_hitter_side, matchup_rates,
    park_multiplier, weather_multiplier,
    project_hr, edge_vs_market, LEAGUE_HR_PER_PA,
)


def test_log5_league_average_players():
    # two league-average rates against league baseline -> league baseline
    r = log5_combine(LEAGUE_HR_PER_PA, LEAGUE_HR_PER_PA)
    assert abs(r - LEAGUE_HR_PER_PA) < 1e-9


def test_log5_stronger_hitter_pulls_rate_up():
    strong = log5_combine(0.08, LEAGUE_HR_PER_PA)
    assert strong > LEAGUE_HR_PER_PA


def test_log5_weaker_pitcher_pulls_rate_up():
    weak_p = log5_combine(LEAGUE_HR_PER_PA, 0.06)
    assert weak_p > LEAGUE_HR_PER_PA


def test_switch_hitter_side_flips_with_pitcher():
    switch = Hitter("X", 0.03, 0.03, 0.03, "S")
    vs_rhp = Pitcher("R", 0.03, 0.03, 0.03, "R")
    vs_lhp = Pitcher("L", 0.03, 0.03, 0.03, "L")
    assert effective_hitter_side(switch, vs_rhp) == "L"
    assert effective_hitter_side(switch, vs_lhp) == "R"


def test_matchup_rates_picks_correct_split():
    h = Hitter("H", 0.05, 0.06, 0.04, "L")
    p = Pitcher("P", 0.03, 0.035, 0.028, "R")
    hr, pr = matchup_rates(h, p)
    assert hr == 0.06        # vs RHP
    assert pr == 0.035       # vs LHB


def test_park_multiplier_uses_correct_side():
    park = Park("X", hr_factor_lhb=1.10, hr_factor_rhb=0.95)
    assert park_multiplier(park, "L") == 1.10
    assert park_multiplier(park, "R") == 0.95


def test_weather_wind_out_boosts():
    hot_wind = Weather(temp_f=90, wind_mph=15, wind_direction="out")
    cold_wind_in = Weather(temp_f=55, wind_mph=15, wind_direction="in")
    assert weather_multiplier(hot_wind) > 1.0
    assert weather_multiplier(cold_wind_in) < 1.0


def test_project_hr_returns_valid_probability():
    h = Hitter("H", 0.06, 0.065, 0.04, "L")
    p = Pitcher("P", 0.038, 0.041, 0.035, "R")
    park = Park("X", 1.10, 1.05)
    wx = Weather(temp_f=85, wind_mph=8, wind_direction="out")
    r = project_hr(h, p, park, wx, expected_pa=4.4)
    assert 0.0 <= r["p_home_run"] <= 1.0
    assert r["matchup_side"] == "L"
    assert r["adjusted_per_pa"] > r["base_per_pa"]  # helpful park + weather


def test_edge_vs_market_positive_edge():
    ev = edge_vs_market(0.40, +240)   # +240 implies 29.4%
    assert ev["edge_pct_points"] > 0
    assert ev["bet_recommendation"] == "BET"


def test_edge_vs_market_negative_edge():
    ev = edge_vs_market(0.20, +240)
    assert ev["edge_pct_points"] < 0
    assert ev["bet_recommendation"] == "PASS"


def test_probability_capped_on_extreme_inputs():
    # Nonsense inputs that would blow past 25%/PA are capped
    h = Hitter("H", 0.5, 0.5, 0.5, "L")
    p = Pitcher("P", 0.5, 0.5, 0.5, "R")
    park = Park("X", 2.0, 2.0)
    wx = Weather(temp_f=110, wind_mph=40, wind_direction="out")
    r = project_hr(h, p, park, wx)
    assert r["adjusted_per_pa"] <= 0.25


def test_weather_multiplier_clamped():
    from hr_model import weather_multiplier, Weather
    hot_gale = Weather(temp_f=104, wind_mph=25, wind_direction="out")
    cold_gale_in = Weather(temp_f=35, wind_mph=25, wind_direction="in")
    assert weather_multiplier(hot_gale) == 1.10
    assert weather_multiplier(cold_gale_in) == 0.90


def test_environment_product_capped():
    from hr_model import environment_multiplier
    assert environment_multiplier(1.30, 1.10) == 1.35   # capped
    assert abs(environment_multiplier(1.10, 1.05) - 1.155) < 1e-9  # untouched


def test_split_expected_pa_shares():
    from hr_model import split_expected_pa
    pa_s, pa_p = split_expected_pa(4.4, 5.5)
    assert abs((pa_s + pa_p) - 4.4) < 1e-9
    assert pa_s > pa_p                       # 5.5 IP starter covers >half
    pa_s2, _ = split_expected_pa(4.4, 9.0)   # complete game -> all starter
    assert abs(pa_s2 - 4.4) < 1e-9


def test_split_prob_lower_vs_homer_prone_starter():
    from hr_model import p_hr_game_split
    # Facing a homer-prone starter for ALL 4.4 PA vs realistic split
    all_starter = p_hr_game_split(0.050, 0.050, 4.4, 0.0)
    realistic = p_hr_game_split(0.050, 0.031, 2.7, 1.7)
    assert realistic < all_starter


def test_market_fair_prob_below_implied():
    from hr_model import market_fair_prob, edge_vs_market
    implied = 100 / (520 + 100)          # unrounded
    assert market_fair_prob(520) < implied
    assert abs(market_fair_prob(520) - implied * 0.96) < 1e-9


def test_bet_gate_unchanged_uses_vigged_implied():
    from hr_model import edge_vs_market
    r = edge_vs_market(0.20, 520)            # implied .1613, edge 3.87
    assert r["bet_recommendation"] == "BET"
    r2 = edge_vs_market(0.19, 520)           # edge 2.87 < 3.0
    assert r2["bet_recommendation"] == "PASS"
