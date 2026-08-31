"""
Claude-powered summarization.
Falls back to a plain-text summary if no API key is set, so the pipeline
still runs in local/CI environments.
"""
import json
import os


SYSTEM_PROMPT = """You are a sharp baseball betting analyst. You receive a JSON
list of home-run projections, each with model probability, market odds, and
edge. Produce a concise briefing:

1. TOP PLAYS (up to 3): the best +EV bets, with a one-line rationale per pick
   citing park, weather, or matchup.
2. AVOID: bets the market has priced correctly or is ahead on.
3. SLEEPERS: interesting names with edge but lower model probability.

Be direct. No hedging. No disclaimers. Under 250 words."""


def summarize_with_claude(edges: list[dict], llm_call=None) -> str:
    """Narrate an already-computed report. The LLM never produces a number here;
    it only summarizes. Routed through llm_router (Haiku, temp 0, budget-gated).
    Any failure — no key, budget exhausted, API error — degrades to the
    deterministic fallback, loudly labeled."""
    if not os.environ.get("ANTHROPIC_API_KEY") and llm_call is None:
        return _fallback_summary(edges)
    try:
        from llm_router import call as _router_call, BudgetExceeded
        _call = llm_call or _router_call
        r = _call("summarize", SYSTEM_PROMPT, json.dumps(edges, default=str))
        try:
            from metrics import record_llm
            record_llm(r)
        except Exception:
            pass
        return r["text"]
    except Exception as e:                    # includes BudgetExceeded
        tag = "budget cap reached" if "Budget" in type(e).__name__ else f"Claude call failed: {e}"
        return _fallback_summary(edges) + f"\n\n({tag} — deterministic summary used)"


def _fallback_summary(edges: list[dict]) -> str:
    bets = [e for e in edges if e.get("bet_recommendation") == "BET"]
    lines = ["=== Fallback Summary (no ANTHROPIC_API_KEY) ==="]
    if not bets:
        lines.append("No +EV plays flagged.")
    else:
        lines.append(f"{len(bets)} +EV play(s):")
        for e in bets[:5]:
            lines.append(
                f"  • {e['hitter']:<20} model {e['model_prob']*100:.1f}%  "
                f"market {e['market_odds']:+d}  edge {e['edge_pct_points']:+.1f}"
            )
    return "\n".join(lines)
