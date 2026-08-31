import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from k_pipeline import run_k, should_fetch_market


def test_k_pipeline_end_to_end():
    result = run_k("2026-07-23", 2025)
    assert result["games"], "should fetch slate"
    assert result["pitchers"], "should load pitchers"
    assert result["projections"], "should produce projections"
    for p in result["projections"]:
        assert p["lambda"] > 0
        assert 0 <= p["p_over_7_5"] <= 1
    assert result["report"], "should produce a report"


def test_k_projections_sorted_descending():
    result = run_k("2026-07-23", 2025)
    lambdas = [p["lambda"] for p in result["projections"]]
    assert lambdas == sorted(lambdas, reverse=True)


def test_k_router_fetches_when_strong():
    assert should_fetch_market({"projections": [{"lambda": 8.0}]}) == "fetch_k_props"


def test_k_router_skips_when_weak():
    assert should_fetch_market({"projections": [{"lambda": 3.0}]}) == "skip_market"


def test_k_router_skips_when_empty():
    assert should_fetch_market({"projections": []}) == "skip_market"


def test_k_edges_include_recommendations():
    result = run_k("2026-07-23", 2025)
    if not result["edges"]:
        return
    for e in result["edges"]:
        if "ou" in e:
            assert e["ou"]["recommendation"] in ("BET OVER", "BET UNDER", "PASS")
        for alt in e.get("alts", []):
            assert alt["recommendation"] in ("BET", "PASS")
