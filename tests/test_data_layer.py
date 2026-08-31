import sys, os, json, time
from datetime import datetime, timedelta
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import data_layer
from data_layer import get_hitter, get_pitcher, cache_get, cache_set, _cache_path


def fake_hitter_fetch(name, season):
    return {
        "hr_per_pa_overall": 0.055,
        "hr_per_pa_vs_rhp": 0.060,
        "hr_per_pa_vs_lhp": 0.040,
        "bats": "L",
    }


def fake_pitcher_fetch(name, season):
    return {
        "hr_per_pa_overall": 0.033,
        "hr_per_pa_vs_lhb": 0.037,
        "hr_per_pa_vs_rhb": 0.030,
        "throws": "R",
    }


def test_cache_write_and_read(tmp_path, monkeypatch):
    monkeypatch.setattr(data_layer, "CACHE_DIR", tmp_path)
    cache_set("k1", {"foo": "bar"})
    assert cache_get("k1") == {"foo": "bar"}


def test_cache_expiry(tmp_path, monkeypatch):
    monkeypatch.setattr(data_layer, "CACHE_DIR", tmp_path)
    p = tmp_path / "old.json"
    p.write_text(json.dumps({
        "cached_at": (datetime.now() - timedelta(days=30)).isoformat(),
        "data": {"stale": True},
    }))
    # cache_get uses _cache_path; simulate a matching key
    monkeypatch.setattr(data_layer, "_cache_path", lambda k: p)
    assert cache_get("old") is None


def test_get_hitter_uses_stub_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(data_layer, "CACHE_DIR", tmp_path)
    calls = []
    def counting(name, season):
        calls.append(name)
        return fake_hitter_fetch(name, season)
    h1 = get_hitter("Test Player", 2025, live_fetcher=counting)
    h2 = get_hitter("Test Player", 2025, live_fetcher=counting)
    assert h1.bats == "L"
    assert h2.hr_per_pa_vs_rhp == 0.060
    assert len(calls) == 1  # second call served from cache


def test_get_pitcher_stub(tmp_path, monkeypatch):
    monkeypatch.setattr(data_layer, "CACHE_DIR", tmp_path)
    p = get_pitcher("Test Pitcher", 2025, live_fetcher=fake_pitcher_fetch)
    assert p.throws == "R"
    assert p.hr_per_pa_vs_lhb == 0.037
