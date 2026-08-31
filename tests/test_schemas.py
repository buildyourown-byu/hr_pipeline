import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest
from pydantic import ValidationError
from schemas import Candidate, Projection, RunReport

def _cand(**over):
    base = dict(name="Ben Rice", dtp_tier="ELITE", bats="L", market_odds=360,
                opposing_pitcher_name="Peter Lambert", opposing_pitcher_throws="R",
                opposing_pitcher_hr_per_pa_vs_lhb=0.03,
                opposing_pitcher_hr_per_pa_vs_rhb=0.028,
                park="Yankee Stadium", batting_order_slot=2)
    base.update(over); return base

def test_valid_candidate_passes():
    assert Candidate(**_cand()).name == "Ben Rice"

def test_zero_odds_rejected():
    with pytest.raises(ValidationError): Candidate(**_cand(market_odds=0))

def test_implausible_probability_rejected():
    with pytest.raises(ValidationError):
        Projection(hitter="X", dtp_tier="ELITE", p_home_run_final=0.84,
                   market_odds=360, edge_pct_points=5, recommendation="BET")

def test_bets_count_cross_validated():
    p = Projection(hitter="X", dtp_tier="ELITE", p_home_run_final=0.19,
                   market_odds=360, edge_pct_points=-2.8, recommendation="PASS")
    with pytest.raises(ValidationError):
        RunReport(date="2026-08-26", candidates=1, projections=[p],
                  skipped=[], bets=3)