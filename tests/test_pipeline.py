import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import data_layer
import pipeline
from pipeline import run, should_fetch_odds


def fake_slate(date_str):
    return [{
        "game_id": "PHI@NYM",
        "home": "NYM", "away": "PHI",
        "park": "Citi Field",
        "pitcher_home": "Kodai Senga",
        "pitcher_away": "Zack Wheeler",
        "lineup_home": ["Pete Alonso", "Francisco Lindor"],
        "lineup_away": ["Kyle Schwarber", "Bryce Harper"],
    }]


HITTER_STUBS = {
    "Pete Alonso":      dict(hr_per_pa_overall=0.055, hr_per_pa_vs_rhp=0.052,
                             hr_per_pa_vs_lhp=0.062, bats="R"),
    "Francisco Lindor": dict(hr_per_pa_overall=0.035, hr_per_pa_vs_rhp=0.033,
                             hr_per_pa_vs_lhp=0.040, bats="S"),
    "Kyle Schwarber":   dict(hr_per_pa_overall=0.060, hr_per_pa_vs_rhp=0.065,
                             hr_per_pa_vs_lhp=0.040, bats="L"),
    "Bryce Harper":     dict(hr_per_pa_overall=0.045, hr_per_pa_vs_rhp=0.048,
                             hr_per_pa_vs_lhp=0.035, bats="L"),
}
PITCHER_STUBS = {
    "Kodai Senga":  dict(hr_per_pa_overall=0.032, hr_per_pa_vs_lhb=0.036,
                         hr_per_pa_vs_rhb=0.028, throws="R"),
    "Zack Wheeler": dict(hr_per_pa_overall=0.028, hr_per_pa_vs_lhb=0.030,
                         hr_per_pa_vs_rhb=0.026, throws="R"),
}


def _patch_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(data_layer, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(data_layer, "_fetch_hitter_stats_live",
                        lambda name, season: HITTER_STUBS[name])
    monkeypatch.setattr(data_layer, "_fetch_pitcher_stats_live",
                        lambda name, season: PITCHER_STUBS[name])


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    _patch_cache(tmp_path, monkeypatch)
    final = run("2026-07-23", 2025, slate_fetcher=fake_slate)
    assert final["games"], "should have fetched slate"
    assert len(final["projections"]) == 4
    assert final["edges"], "should have edges"
    assert final["report"], "should have a report"
    assert not final.get("skipped_odds"), "strong hitters shouldn't skip odds"


def test_pipeline_ranks_projections_descending(tmp_path, monkeypatch):
    _patch_cache(tmp_path, monkeypatch)
    final = run("2026-07-23", 2025, slate_fetcher=fake_slate)
    probs = [p["p_home_run"] for p in final["projections"]]
    assert probs == sorted(probs, reverse=True)


def test_conditional_router_fetches_when_strong():
    state = {"projections": [{"adjusted_per_pa": 0.09}]}
    assert should_fetch_odds(state) == "fetch_market_odds"


def test_conditional_router_skips_when_weak():
    state = {"projections": [{"adjusted_per_pa": 0.02}]}
    assert should_fetch_odds(state) == "skip_odds"


def test_conditional_router_skips_when_empty():
    assert should_fetch_odds({"projections": []}) == "skip_odds"


def test_pipeline_skips_odds_on_weak_slate(tmp_path, monkeypatch):
    _patch_cache(tmp_path, monkeypatch)
    weak_hitters = {n: dict(hr_per_pa_overall=0.005, hr_per_pa_vs_rhp=0.005,
                            hr_per_pa_vs_lhp=0.005, bats="R")
                    for n in HITTER_STUBS}
    monkeypatch.setattr(data_layer, "_fetch_hitter_stats_live",
                        lambda name, season: weak_hitters[name])
    final = run("2026-07-23", 2025, slate_fetcher=fake_slate)
    assert final.get("skipped_odds") is True
