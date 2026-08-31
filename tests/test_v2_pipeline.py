import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from math import isclose

from platoon import (
    RawSplits, regress_split, true_talent_splits,
    effective_side, platoon_advantage,
    LEAGUE_HR_PER_PA_VS_RHP, LEAGUE_HR_PER_PA_VS_LHP,
)
from expected_pa import expected_pa, StartContext, starter_length_adjustment
from live_weather import resolve_wind, get_live_weather, STADIUM_META
from news_screener import screen_player, bulk_screen, PlayerStatus
from pipeline_v2 import run_v2, DTP_TIER_MULTIPLIERS


# ---- Platoon regression ----

def test_regress_zero_pa_returns_league():
    assert regress_split(0, 0, 0.030) == 0.030


def test_regress_pulls_extreme_toward_league():
    # 20 HR in 150 PA = 13.3% observed; heavy regression should be much lower
    r = regress_split(20, 150, 0.030)
    assert 0.030 < r < 0.060


def test_large_sample_barely_moves():
    # 100 HR in 2000 PA = 5.0%; league = 3.0%; regression toward league is small
    r = regress_split(100, 2000, 0.030)
    observed = 100 / 2000
    # regressed value should be much closer to observed than the halfway point
    assert (observed - r) < (observed - 0.030) * 0.5


def test_true_talent_splits_uses_correct_baselines():
    raw = RawSplits(pa_vs_rhp=0, hr_vs_rhp=0, pa_vs_lhp=0, hr_vs_lhp=0)
    vs_rhp, vs_lhp = true_talent_splits(raw)
    assert vs_rhp == LEAGUE_HR_PER_PA_VS_RHP
    assert vs_lhp == LEAGUE_HR_PER_PA_VS_LHP


def test_effective_side_switch_flips():
    assert effective_side("S", "R") == "L"
    assert effective_side("S", "L") == "R"


def test_platoon_advantage_lefty_vs_righty():
    assert platoon_advantage("L", "R") is True
    assert platoon_advantage("L", "L") is False
    assert platoon_advantage("S", "R") is True  # switch always takes advantage


# ---- Expected PA ----

def test_pa_leadoff_more_than_bottom():
    ctx = StartContext(starter_avg_innings=5.5, park="Citi Field")
    assert expected_pa(1, ctx) > expected_pa(9, ctx)


def test_short_starter_boosts_pa():
    ctx_short = StartContext(starter_avg_innings=3.5, park="Citi Field")
    ctx_long  = StartContext(starter_avg_innings=7.5, park="Citi Field")
    assert expected_pa(1, ctx_short) > expected_pa(1, ctx_long)


def test_coors_boosts_pa():
    ctx_coors = StartContext(starter_avg_innings=5.5, park="Coors Field")
    ctx_oakl  = StartContext(starter_avg_innings=5.5, park="Oracle Park")
    assert expected_pa(3, ctx_coors) > expected_pa(3, ctx_oakl)


def test_pa_clamped_within_range():
    ctx = StartContext(starter_avg_innings=2.0, park="Coors Field")
    for slot in range(1, 10):
        pa = expected_pa(slot, ctx)
        assert 2.8 <= pa <= 5.8


def test_starter_length_monotonic():
    # Longer starter = fewer PAs for opposing hitters
    prev = None
    for ip in [3.0, 4.5, 5.5, 6.5, 7.5, 8.5]:
        adj = starter_length_adjustment(ip)
        if prev is not None:
            assert adj <= prev
        prev = adj


# ---- Weather / wind resolution ----

def test_wind_from_south_at_south_facing_park_is_out():
    # Park's CF is at bearing 0 (due north). Wind from 180 (south) blows north = out.
    direction, _ = resolve_wind(wind_compass_deg=180, wind_speed_mph=10, cf_bearing_deg=0)
    assert direction == "out"


def test_wind_from_north_at_south_facing_park_is_in():
    direction, _ = resolve_wind(wind_compass_deg=0, wind_speed_mph=10, cf_bearing_deg=0)
    assert direction == "in"


def test_wind_perpendicular_is_cross():
    direction, _ = resolve_wind(wind_compass_deg=90, wind_speed_mph=10, cf_bearing_deg=0)
    assert direction == "cross"


def test_domed_stadium_returns_neutral():
    wx = get_live_weather("Minute Maid Park")
    assert wx.wind_direction == "none"
    assert wx.wind_mph == 0


def test_unknown_park_falls_back():
    wx = get_live_weather("Nonexistent Field")
    assert wx.wind_direction == "none"


def test_no_api_key_falls_back_gracefully(monkeypatch):
    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)
    wx = get_live_weather("Citi Field")
    assert wx.temp_f == 75
    assert wx.wind_direction == "none"


# ---- News screening ----

def test_screen_player_no_fetchers_is_clean():
    s = screen_player("Aaron Judge")
    assert s.is_active is True
    assert s.should_exclude is False
    assert s.projection_multiplier == 1.0


def test_il_designation_excludes_player():
    def fake_injury(name):
        return {"status_code": "IL10"}
    s = screen_player("Injured Guy", injury_fetcher=fake_injury)
    assert s.should_exclude is True
    assert s.is_active is False


def test_day_to_day_downgrades_but_keeps_active():
    def fake_injury(name):
        return {"status_code": "DTD"}
    s = screen_player("Sore Guy", injury_fetcher=fake_injury)
    assert s.should_exclude is False
    assert s.projection_multiplier < 1.0
    assert "Day-to-day" in s.concern_flags


def test_news_high_severity_biggest_downgrade():
    def fake_news_high(name):
        return [{"severity": "high", "reason": "wrist issue"}]
    def fake_news_low(name):
        return [{"severity": "low", "reason": "day game after night game"}]
    high = screen_player("A", news_fetcher=fake_news_high)
    low = screen_player("B", news_fetcher=fake_news_low)
    assert high.projection_multiplier < low.projection_multiplier


def test_bulk_screen_returns_all():
    result = bulk_screen(["A", "B", "C"])
    assert set(result.keys()) == {"A", "B", "C"}


# ---- v2 pipeline end-to-end ----

SAMPLE_CANDIDATES = [
    {
        "name": "Kyle Schwarber", "dtp_tier": "INSANE", "bats": "L",
        "raw_pa_vs_rhp": 500, "raw_hr_vs_rhp": 32,
        "raw_pa_vs_lhp": 180, "raw_hr_vs_lhp": 7,
        "batting_order_slot": 2,
        "opposing_pitcher_name": "Generic RHP",
        "opposing_pitcher_throws": "R",
        "opposing_pitcher_hr_per_pa_vs_lhb": 0.038,
        "opposing_pitcher_hr_per_pa_vs_rhb": 0.032,
        "opposing_starter_avg_ip": 5.5,
        "park": "Citizens Bank Park", "team": "PHI", "market_odds": 240,
    },
    {
        "name": "Aaron Judge", "dtp_tier": "INSANE", "bats": "R",
        "raw_pa_vs_rhp": 480, "raw_hr_vs_rhp": 30,
        "raw_pa_vs_lhp": 200, "raw_hr_vs_lhp": 15,
        "batting_order_slot": 3,
        "opposing_pitcher_name": "Generic LHP",
        "opposing_pitcher_throws": "L",
        "opposing_pitcher_hr_per_pa_vs_lhb": 0.028,
        "opposing_pitcher_hr_per_pa_vs_rhb": 0.036,
        "opposing_starter_avg_ip": 6.0,
        "park": "Yankee Stadium", "team": "NYY", "market_odds": 200,
    },
    {
        "name": "Nick Castellanos", "dtp_tier": "LINE DRIVE", "bats": "R",
        "raw_pa_vs_rhp": 450, "raw_hr_vs_rhp": 14,
        "raw_pa_vs_lhp": 180, "raw_hr_vs_lhp": 6,
        "batting_order_slot": 6,
        "opposing_pitcher_name": "Generic RHP",
        "opposing_pitcher_throws": "R",
        "opposing_pitcher_hr_per_pa_vs_lhb": 0.030,
        "opposing_pitcher_hr_per_pa_vs_rhb": 0.028,
        "opposing_starter_avg_ip": 6.0,
        "park": "Citizens Bank Park", "team": "PHI", "market_odds": 550,
    },
]


def test_v2_pipeline_end_to_end():
    result = run_v2(SAMPLE_CANDIDATES)
    assert result["projections"]
    assert len(result["projections"]) == 3
    for p in result["projections"]:
        assert 0 <= p["p_home_run_final"] <= 1
        assert p["expected_pa"] > 0


def test_v2_pipeline_ranked_descending():
    result = run_v2(SAMPLE_CANDIDATES)
    probs = [p["p_home_run_final"] for p in result["projections"]]
    assert probs == sorted(probs, reverse=True)


def test_v2_excludes_injured_player():
    def fake_injury(name):
        return {"status_code": "IL10"} if name == "Aaron Judge" else None
    result = run_v2(SAMPLE_CANDIDATES, injury_fetcher=fake_injury)
    names = [p["hitter"] for p in result["projections"]]
    assert "Aaron Judge" not in names


def test_v2_dtp_tier_boost_applied():
    result = run_v2(SAMPLE_CANDIDATES)
    for p in result["projections"]:
        assert p["dtp_tier_multiplier"] == DTP_TIER_MULTIPLIERS[p["dtp_tier"]]


def test_v2_computes_edges_when_market_provided():
    result = run_v2(SAMPLE_CANDIDATES)
    for p in result["projections"]:
        assert p["edge_pct_points"] is not None
        assert p["recommendation"] in ("BET", "PASS", "NO LINE")


def test_v2_news_multiplier_applied():
    def fake_news(name):
        if name == "Kyle Schwarber":
            return [{"severity": "high", "reason": "wrist tightness"}]
        return []
    baseline = run_v2(SAMPLE_CANDIDATES)
    with_news = run_v2(SAMPLE_CANDIDATES, news_fetcher=fake_news)
    baseline_schwarb = next(p for p in baseline["projections"] if p["hitter"] == "Kyle Schwarber")
    news_schwarb = next(p for p in with_news["projections"] if p["hitter"] == "Kyle Schwarber")
    assert news_schwarb["p_home_run_final"] < baseline_schwarb["p_home_run_final"]
