import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from backtest import (
    run_backtest, score, brier, log_loss, calibration_buckets,
    american_to_profit,
)


# ------------------------------------------------------------------
# Metric unit tests
# ------------------------------------------------------------------

def test_brier_perfect_prediction():
    assert brier(1.0, 1) == 0.0
    assert brier(0.0, 0) == 0.0


def test_brier_worst_prediction():
    assert brier(0.0, 1) == 1.0
    assert brier(1.0, 0) == 1.0


def test_log_loss_confident_correct_is_small():
    assert log_loss(0.95, 1) < log_loss(0.55, 1)


def test_log_loss_confident_wrong_is_large():
    assert log_loss(0.05, 1) > log_loss(0.45, 1)


def test_calibration_buckets_group_correctly():
    preds = [0.02, 0.04, 0.06, 0.08, 0.12]
    actuals = [0, 0, 1, 0, 1]
    rows = calibration_buckets(preds, actuals, bucket_size=0.05)
    # Buckets: [0-0.05): 2 items, [0.05-0.10): 2 items, [0.10-0.15): 1 item
    assert rows[0]["n"] == 2
    assert rows[1]["n"] == 2
    assert rows[2]["n"] == 1


def test_american_to_profit_positive_odds():
    assert american_to_profit(100, +240) == 240.0


def test_american_to_profit_negative_odds():
    assert american_to_profit(100, -200) == 50.0


# ------------------------------------------------------------------
# End-to-end backtest with stubs
# ------------------------------------------------------------------

STUB_GAMES = {
    "2024-07-15": [{
        "game_pk": 1, "date": "2024-07-15",
        "home": "NYM", "away": "PHI",
        "park": "Citi Field",
        "pitcher_home": "Kodai Senga", "pitcher_away": "Zack Wheeler",
        "lineup_home": ["Pete Alonso", "Francisco Lindor"],
        "lineup_away": ["Kyle Schwarber", "Bryce Harper"],
    }],
    "2024-07-16": [{
        "game_pk": 2, "date": "2024-07-16",
        "home": "NYM", "away": "PHI",
        "park": "Citi Field",
        "pitcher_home": "Kodai Senga", "pitcher_away": "Zack Wheeler",
        "lineup_home": ["Pete Alonso", "Francisco Lindor"],
        "lineup_away": ["Kyle Schwarber", "Bryce Harper"],
    }],
}

STUB_ACTUAL_HRS = {
    "2024-07-15": {"Kyle Schwarber", "Pete Alonso"},
    "2024-07-16": {"Bryce Harper"},
}

STUB_HITTER_DATA = {
    "Pete Alonso":      dict(hr_per_pa_overall=0.055, hr_per_pa_vs_rhp=0.052,
                             hr_per_pa_vs_lhp=0.062, bats="R"),
    "Francisco Lindor": dict(hr_per_pa_overall=0.035, hr_per_pa_vs_rhp=0.033,
                             hr_per_pa_vs_lhp=0.040, bats="S"),
    "Kyle Schwarber":   dict(hr_per_pa_overall=0.060, hr_per_pa_vs_rhp=0.065,
                             hr_per_pa_vs_lhp=0.040, bats="L"),
    "Bryce Harper":     dict(hr_per_pa_overall=0.045, hr_per_pa_vs_rhp=0.048,
                             hr_per_pa_vs_lhp=0.035, bats="L"),
}

STUB_PITCHER_DATA = {
    "Kodai Senga":  dict(hr_per_pa_overall=0.032, hr_per_pa_vs_lhb=0.036,
                         hr_per_pa_vs_rhb=0.028, throws="R"),
    "Zack Wheeler": dict(hr_per_pa_overall=0.028, hr_per_pa_vs_lhb=0.030,
                         hr_per_pa_vs_rhb=0.026, throws="R"),
}

STUB_MARKET_ODDS = {
    ("2024-07-15", "Kyle Schwarber"): +240,
    ("2024-07-15", "Pete Alonso"):    +260,
    ("2024-07-15", "Bryce Harper"):   +320,
    ("2024-07-16", "Kyle Schwarber"): +250,
    ("2024-07-16", "Bryce Harper"):   +310,
}


def stub_games(date):        return STUB_GAMES.get(date, [])
def stub_hrs(date):          return STUB_ACTUAL_HRS.get(date, set())
def stub_hitter(n, s, d):    return STUB_HITTER_DATA[n]
def stub_pitcher(n, s, d):   return STUB_PITCHER_DATA[n]
def stub_odds(date, name):   return STUB_MARKET_ODDS.get((date, name))


def test_backtest_end_to_end_produces_summary():
    result = run_backtest(
        dates=["2024-07-15", "2024-07-16"],
        season=2024,
        hitter_fetcher=stub_hitter,
        pitcher_fetcher=stub_pitcher,
        games_fetcher=stub_games,
        hr_fetcher=stub_hrs,
        market_odds_lookup=stub_odds,
    )
    s = result["summary"]
    assert s["n_predictions"] == 8   # 4 hitters x 2 days
    assert s["dates_covered"] == 2
    assert 0 <= s["actual_hr_rate"] <= 1
    assert s["brier_score"] > 0
    assert s["log_loss"] > 0
    assert s["n_flagged_bets"] >= 0
    assert s["total_staked"] == 10.0 * s["n_flagged_bets"]


def test_backtest_records_actual_outcomes():
    result = run_backtest(
        dates=["2024-07-15"],
        season=2024,
        hitter_fetcher=stub_hitter,
        pitcher_fetcher=stub_pitcher,
        games_fetcher=stub_games,
        hr_fetcher=stub_hrs,
    )
    by_hitter = {r["hitter"]: r for r in result["rows"]}
    assert by_hitter["Kyle Schwarber"]["actual_hr"] == 1
    assert by_hitter["Pete Alonso"]["actual_hr"] == 1
    assert by_hitter["Bryce Harper"]["actual_hr"] == 0
    assert by_hitter["Francisco Lindor"]["actual_hr"] == 0


def test_backtest_calibration_buckets_present():
    result = run_backtest(
        dates=["2024-07-15", "2024-07-16"],
        season=2024,
        hitter_fetcher=stub_hitter,
        pitcher_fetcher=stub_pitcher,
        games_fetcher=stub_games,
        hr_fetcher=stub_hrs,
    )
    assert result["calibration"]
    for row in result["calibration"]:
        assert row["n"] > 0
        assert 0 <= row["actual_hr_rate"] <= 1
