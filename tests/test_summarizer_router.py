import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from summarizer import summarize_with_claude
from token_budget import BudgetExceeded

EDGES = [{"hitter": "Ben Rice", "model_prob": 0.19, "market_odds": 360,
          "edge_pct_points": -3.5, "bet_recommendation": "PASS"}]


def test_injected_llm_text_is_returned():
    out = summarize_with_claude(EDGES, llm_call=lambda *a: {"text": "Narrated.", "model": "m",
                                                            "in_tokens": 1, "out_tokens": 1})
    assert out == "Narrated."


def test_budget_exhaustion_degrades_to_fallback():
    def broke(*a): raise BudgetExceeded("daily cap")
    out = summarize_with_claude(EDGES, llm_call=broke)
    assert "Fallback Summary" in out and "budget cap reached" in out


def test_api_failure_degrades_to_fallback():
    def boom(*a): raise RuntimeError("503")
    out = summarize_with_claude(EDGES, llm_call=boom)
    assert "Fallback Summary" in out and "Claude call failed" in out
