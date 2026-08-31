import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pathlib import Path
import pytest

from propfinder_csv import (
    parse_file, pitcher_hr_rates, classify_tier, build_candidates,
    _num, _odds, _split_name_hand, resolve_pitcher_hand,
)

FIXTURE = Path(__file__).parent / "fixtures_propfinder.csv"


# ---- value parsing ----

def test_num_variants():
    assert _num("93.4") == 93.4
    assert _num("13.1%") == 13.1
    assert _num("-") is None
    assert _num("") is None
    assert _num("N/A") is None


def test_odds_variants():
    assert _odds("+610") == 610
    assert _odds("-115") == -115
    assert _odds("N/A") is None
    assert _odds("—") is None


def test_name_hand_split():
    assert _split_name_hand("Heriberto Hernandez RHB") == ("Heriberto Hernandez", "R", None)
    assert _split_name_hand("Griffin Conine LHB") == ("Griffin Conine", "L", None)
    assert _split_name_hand("2 Ben Rice LHB") == ("Ben Rice", "L", 2)
    assert _split_name_hand("10 Someone RHB") == ("Someone", "R", 10)


# ---- real-file parsing ----

def test_parse_real_export():
    parsed = parse_file(FIXTURE)
    assert parsed["matchup"] == "BOS @ MIA"
    assert parsed["pitcher_name"] == "Ranger Suarez"
    assert parsed["opposing_team"] == "MIA"
    assert set(parsed["pitcher_splits"]) >= {"Season", "vsLHB", "vsRHB"}
    names = [b["_name"] for b in parsed["batters"]]
    assert "Heriberto Hernandez" in names
    assert "Griffin Conine" in names
    assert len(parsed["batters"]) >= 12


def test_pitcher_rates_from_splits():
    parsed = parse_file(FIXTURE)
    rates = pitcher_hr_rates(parsed["pitcher_splits"])
    # Rates are now REGRESSED (k=1300 BF): raw 3/125 and 4/342 pull toward .030
    from propfinder_csv import regress_pitcher_rate
    assert abs(rates["hr_per_pa_vs_lhb"] - regress_pitcher_rate(3, 125)) < 1e-9
    assert abs(rates["hr_per_pa_vs_rhb"] - regress_pitcher_rate(4, 342)) < 1e-9


# ---- tier classifier (user's exact profiles) ----

def _metrics(**kw):
    base = {"EV": "0", "BARREL%": "0", "PULLBRL%": "0", "HH%": "0",
            "BLAST%": "0", "BAT SPD": "0", "FB%": "0", "LA SS%": "0",
            "AIR%": "0", "PULLAIR%": "0", "GB%": "100", "LD%": "0"}
    base.update({k: str(v) for k, v in kw.items()})
    return base


def test_insane_all_thresholds():
    row = _metrics(**{"EV": 92, "BARREL%": 20, "PULLBRL%": 10, "HH%": 50,
                      "BLAST%": 20, "BAT SPD": 75, "FB%": 40})
    assert classify_tier(row) == "INSANE"


def test_insane_fails_one_threshold_falls_through():
    row = _metrics(**{"EV": 92, "BARREL%": 19.9, "PULLBRL%": 10, "HH%": 50,
                      "BLAST%": 20, "BAT SPD": 75, "FB%": 40,
                      "LA SS%": 36})
    # Barrel 19.9 fails INSANE (20) but passes ELITE (15) with the rest
    assert classify_tier(row) == "ELITE"


def test_fly_ball_gb_ceiling():
    ok = _metrics(**{"EV": 90, "BARREL%": 12, "HH%": 45, "AIR%": 45,
                     "FB%": 35, "PULLAIR%": 20, "GB%": 40})
    too_grounder = _metrics(**{"EV": 90, "BARREL%": 12, "HH%": 45, "AIR%": 45,
                               "FB%": 35, "PULLAIR%": 20, "GB%": 41})
    assert classify_tier(ok) == "FLY BALL"
    assert classify_tier(too_grounder) is None


def test_line_drive_profile():
    row = _metrics(**{"EV": 91, "BARREL%": 12, "HH%": 50, "LD%": 28,
                      "LA SS%": 35, "BLAST%": 15, "GB%": 35})
    assert classify_tier(row) == "LINE DRIVE"


def test_missing_metric_fails_tier():
    row = _metrics(**{"EV": 92, "BARREL%": 20, "PULLBRL%": "-", "HH%": 50,
                      "BLAST%": 20, "BAT SPD": 75, "FB%": 40})
    assert classify_tier(row) != "INSANE"


def test_priority_order_highest_wins():
    # Qualifies for both ELITE and LINE DRIVE -> ELITE (higher priority)
    row = _metrics(**{"EV": 91, "BARREL%": 15, "PULLBRL%": 7, "HH%": 50,
                      "BLAST%": 15, "BAT SPD": 72, "LA SS%": 35,
                      "LD%": 28, "GB%": 35})
    assert classify_tier(row) == "ELITE"


# ---- candidate building against the real file ----

def test_build_candidates_skips_na_odds():
    parsed = parse_file(FIXTURE)
    cands, skipped = build_candidates(parsed, "L", park="loanDepot park")
    skipped_text = " | ".join(skipped)
    # Marsee / Mack / Caissie / De Los Santos have N/A odds in the fixture
    assert "Jakob Marsee (no odds posted" in skipped_text
    assert all(c["market_odds"] is not None for c in cands)


def test_build_candidates_shape():
    parsed = parse_file(FIXTURE)
    cands, _ = build_candidates(parsed, "L", park="loanDepot park")
    for c in cands:
        assert c["opposing_pitcher_name"] == "Ranger Suarez"
        assert c["opposing_pitcher_throws"] == "L"
        assert c["park"] == "loanDepot park"
        assert c["dtp_tier"] in ("INSANE", "ELITE", "FLY BALL", "LINE DRIVE")
        assert isinstance(c["market_odds"], int)


def test_resolve_pitcher_hand_stubbed():
    def fake(url):
        return {"people": [{"pitchHand": {"code": "L"}}]}
    assert resolve_pitcher_hand("Ranger Suarez", http_getter=fake) == "L"


def test_resolve_pitcher_hand_fallback():
    def broken(url):
        raise RuntimeError("network down")
    assert resolve_pitcher_hand("Whoever", http_getter=broken) == "R"


# ---- improvement round: regression, split, clamps, fair prob ----

def test_pitcher_regression_pulls_small_samples():
    from propfinder_csv import regress_pitcher_rate, LEAGUE_HR_PER_BF
    raw = 3 / 125
    reg = regress_pitcher_rate(3, 125)
    assert abs(reg - LEAGUE_HR_PER_BF) < abs(raw - LEAGUE_HR_PER_BF)
    # ~1300 BF keeps half its own signal
    half = regress_pitcher_rate(13, 1300)
    assert abs(half - (0.5 * (13/1300) + 0.5 * LEAGUE_HR_PER_BF)) < 1e-9


def test_pitcher_rates_now_regressed_in_parse():
    from propfinder_csv import parse_file, pitcher_hr_rates
    rates = pitcher_hr_rates(parse_file(FIXTURE)["pitcher_splits"])
    assert 0.028 < rates["hr_per_pa_vs_lhb"] < 0.030   # 2.4% raw -> ~2.95%
    assert 0.024 < rates["hr_per_pa_vs_rhb"] < 0.028   # 1.17% raw -> ~2.6%
