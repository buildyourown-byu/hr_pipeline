"""
Pipeline v2: DTP-fed HR projection.

Workflow:
  1. INPUT: list of DTP-tier hitter candidates (INSANE / ELITE / FLY BALL / LINE DRIVE)
     + game context (opposing pitcher, park, batting order, starter length)
  2. Regress raw platoon splits to true-talent rates
  3. Screen for injuries and news
  4. Fetch live weather with park-orientation-aware wind resolution
  5. Compute expected PAs per hitter (order slot + starter length + park)
  6. Run log5 + park + weather adjustments
  7. Apply news multiplier
  8. Convert per-PA to per-game via true expected PAs
  9. Compare to market and produce ranked +EV picks

Nodes are pure functions + LangGraph state, same pattern as v1.
"""
from __future__ import annotations
from typing import TypedDict, Annotated, Optional, Callable
import operator

from hr_model import Hitter, Pitcher, project_hr, edge_vs_market
from platoon import RawSplits, true_talent_splits, effective_side
from live_weather import get_live_weather
from park_weather import get_park
from expected_pa import expected_pa, StartContext
from news_screener import bulk_screen
from summarizer import summarize_with_claude


# ------------------------------------------------------------------
# Input shape: what you'd get from DTP export + lineup data
# ------------------------------------------------------------------

class DTPCandidate(TypedDict, total=False):
    name: str
    dtp_tier: str                    # "INSANE" | "ELITE" | "FLY BALL" | "LINE DRIVE"
    bats: str                        # "L" | "R" | "S"
    raw_pa_vs_rhp: int
    raw_hr_vs_rhp: int
    raw_pa_vs_lhp: int
    raw_hr_vs_lhp: int
    batting_order_slot: int
    # game context
    opposing_pitcher_name: str
    opposing_pitcher_throws: str
    opposing_pitcher_hr_per_pa_vs_lhb: float
    opposing_pitcher_hr_per_pa_vs_rhb: float
    opposing_starter_avg_ip: float
    park: str
    team: str
    market_odds: Optional[int]       # HR prop from the book


DTP_TIER_MULTIPLIERS = {
    "INSANE":     1.15,
    "ELITE":      1.08,
    "FLY BALL":   1.05,
    "LINE DRIVE": 1.03,
}


class V2State(TypedDict, total=False):
    candidates: list                 # list of DTPCandidate
    weather: dict                    # park -> Weather
    statuses: dict                   # name -> PlayerStatus
    projections: list                # per-hitter final dict
    report: str
    logs: Annotated[list, operator.add]


# ------------------------------------------------------------------
# Nodes
# ------------------------------------------------------------------

def prepare_candidates(state: V2State) -> dict:
    n = len(state["candidates"])
    tiers = {}
    for c in state["candidates"]:
        tiers[c["dtp_tier"]] = tiers.get(c["dtp_tier"], 0) + 1
    return {"logs": [f"{n} DTP candidates: {tiers}"]}


def screen_news(state: V2State,
                injury_fetcher: Optional[Callable] = None,
                news_fetcher: Optional[Callable] = None) -> dict:
    names = [c["name"] for c in state["candidates"]]
    statuses = bulk_screen(names, injury_fetcher, news_fetcher)
    excluded = [n for n, s in statuses.items() if s.should_exclude]
    concerns = [n for n, s in statuses.items() if s.concern_flags]
    return {"statuses": statuses,
            "logs": [f"News: {len(excluded)} excluded, {len(concerns)} flagged"]}


def fetch_weather(state: V2State, weather_fetcher: Optional[Callable] = None) -> dict:
    fetcher = weather_fetcher or get_live_weather
    parks = {c["park"] for c in state["candidates"]}
    wx = {p: fetcher(p) for p in parks}
    return {"weather": wx, "logs": [f"Weather: {len(wx)} parks"]}


def project_all(state: V2State) -> dict:
    projections = []
    for c in state["candidates"]:
        status = state["statuses"].get(c["name"])
        if status and status.should_exclude:
            continue

        # Step 1: regress raw splits
        raw = RawSplits(
            pa_vs_rhp=c.get("raw_pa_vs_rhp", 0),
            hr_vs_rhp=c.get("raw_hr_vs_rhp", 0),
            pa_vs_lhp=c.get("raw_pa_vs_lhp", 0),
            hr_vs_lhp=c.get("raw_hr_vs_lhp", 0),
        )
        vs_rhp, vs_lhp = true_talent_splits(raw)
        hitter = Hitter(
            name=c["name"],
            hr_per_pa_overall=(vs_rhp + vs_lhp) / 2,
            hr_per_pa_vs_rhp=vs_rhp,
            hr_per_pa_vs_lhp=vs_lhp,
            bats=c["bats"],
        )

        # Step 2: build pitcher from provided rates
        pitcher = Pitcher(
            name=c["opposing_pitcher_name"],
            hr_per_pa_overall=(c["opposing_pitcher_hr_per_pa_vs_lhb"] +
                               c["opposing_pitcher_hr_per_pa_vs_rhb"]) / 2,
            hr_per_pa_vs_lhb=c["opposing_pitcher_hr_per_pa_vs_lhb"],
            hr_per_pa_vs_rhb=c["opposing_pitcher_hr_per_pa_vs_rhb"],
            throws=c["opposing_pitcher_throws"],
        )

        # Step 3: expected PAs (batting order + starter length + park)
        ctx = StartContext(
            starter_avg_innings=c.get("opposing_starter_avg_ip", 5.5),
            park=c["park"],
        )
        pa = expected_pa(c.get("batting_order_slot", 5), ctx)

        # Step 4: get park + weather objects
        park = get_park(c["park"])
        wx = state["weather"][c["park"]]

        # Step 5: run projection
        proj = project_hr(hitter, pitcher, park, wx, expected_pa=pa)

        # Step 6: DTP tier multiplier (contact-quality boost)
        tier_mult = DTP_TIER_MULTIPLIERS.get(c["dtp_tier"], 1.0)

        # Step 7: news multiplier
        news_mult = status.projection_multiplier if status else 1.0

        # Compose final probability
        base_p = proj["p_home_run"]
        # Boost per-PA rate by tier, recompute per-game
        boosted_per_pa = min(proj["adjusted_per_pa"] * tier_mult, 0.30)
        p_game_boosted = 1 - (1 - boosted_per_pa) ** pa
        p_final = min(p_game_boosted * news_mult, 0.99)

        # Compute edge vs. market
        market = c.get("market_odds")
        edge = None
        if market is not None:
            edge = edge_vs_market(p_final, market)

        projections.append({
            "hitter": c["name"],
            "team": c.get("team"),
            "park": c["park"],
            "dtp_tier": c["dtp_tier"],
            "batting_slot": c.get("batting_order_slot"),
            "expected_pa": round(pa, 2),
            "matchup_side": effective_side(c["bats"], c["opposing_pitcher_throws"]),
            "platoon_edge": effective_side(c["bats"], c["opposing_pitcher_throws"]) != c["opposing_pitcher_throws"],
            "regressed_hr_vs_rhp": round(vs_rhp, 4),
            "regressed_hr_vs_lhp": round(vs_lhp, 4),
            "base_per_pa": proj["base_per_pa"],
            "adjusted_per_pa": proj["adjusted_per_pa"],
            "park_multiplier": proj["park_multiplier"],
            "weather_multiplier": proj["weather_multiplier"],
            "dtp_tier_multiplier": tier_mult,
            "news_multiplier": round(news_mult, 3),
            "p_home_run_pre_boost": base_p,
            "p_home_run_final": round(p_final, 4),
            "market_odds": market,
            "market_implied_prob": edge["market_implied_prob"] if edge else None,
            "edge_pct_points": edge["edge_pct_points"] if edge else None,
            "recommendation": edge["bet_recommendation"] if edge else "NO LINE",
            "concerns": (status.concern_flags if status else []),
        })

    projections.sort(key=lambda r: r["p_home_run_final"], reverse=True)
    return {"projections": projections,
            "logs": [f"Projected {len(projections)} hitters"]}


def summarize(state: V2State) -> dict:
    projs = state.get("projections", [])
    lines = [f"{'Hitter':<20} {'Tier':<10} {'PA':>4} {'HR%':>6}  {'Market':>7} {'Edge':>6}  {'Rec':<10}"]
    lines.append("-" * 80)
    for p in projs:
        market = f"{p['market_odds']:+d}" if p["market_odds"] is not None else "—"
        edge = f"{p['edge_pct_points']:+.1f}" if p["edge_pct_points"] is not None else "—"
        lines.append(
            f"{p['hitter']:<20} {p['dtp_tier']:<10} {p['expected_pa']:>4.1f} "
            f"{p['p_home_run_final']*100:5.1f}% {market:>7} {edge:>6}  {p['recommendation']:<10}"
        )
    table = "\n".join(lines)
    ai = summarize_with_claude(projs)
    return {"report": table + "\n\n" + ai, "logs": ["Report ready"]}


# ------------------------------------------------------------------
# Graph
# ------------------------------------------------------------------

def build_v2_graph(injury_fetcher=None, news_fetcher=None, weather_fetcher=None):
    from langgraph.graph import StateGraph, START, END
    g = StateGraph(V2State)
    g.add_node("prepare_candidates", prepare_candidates)
    g.add_node("screen_news",
               lambda s: screen_news(s, injury_fetcher, news_fetcher))
    g.add_node("fetch_weather",
               lambda s: fetch_weather(s, weather_fetcher))
    g.add_node("project_all", project_all)
    g.add_node("summarize", summarize)
    g.add_edge(START, "prepare_candidates")
    g.add_edge("prepare_candidates", "screen_news")
    g.add_edge("screen_news", "fetch_weather")
    g.add_edge("fetch_weather", "project_all")
    g.add_edge("project_all", "summarize")
    g.add_edge("summarize", END)
    return g.compile()


def run_v2(candidates: list, injury_fetcher=None, news_fetcher=None,
           weather_fetcher=None) -> dict:
    app = build_v2_graph(injury_fetcher, news_fetcher, weather_fetcher)
    initial: V2State = {"candidates": candidates, "weather": {},
                        "statuses": {}, "projections": [], "report": "", "logs": []}
    return app.invoke(initial)
