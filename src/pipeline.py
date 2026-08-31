"""
Full HR projection pipeline (LangGraph).

Graph:
  START
    -> fetch_slate
    -> fetch_player_stats
    -> fetch_park_weather
    -> run_projections
    -> [conditional] should_fetch_odds?
         yes -> fetch_market_odds -> find_edges -> summarize -> END
         no  -> skip_odds -> summarize -> END
"""
from __future__ import annotations
from typing import TypedDict, Annotated, Callable, Optional
import operator
from datetime import datetime

from hr_model import project_hr, edge_vs_market
from data_layer import get_hitter, get_pitcher, fetch_slate_from_mlb_api
from park_weather import get_park, get_weather
from summarizer import summarize_with_claude


PER_PA_THRESHOLD = 0.04  # only bother fetching odds if any hitter clears this


class AgentState(TypedDict, total=False):
    date: str
    season: int
    games: list
    hitters: dict
    pitchers: dict
    parks: dict
    weather: dict
    projections: list
    market_odds: dict
    edges: list
    report: str
    skipped_odds: bool
    logs: Annotated[list, operator.add]


# ------------------------------------------------------------------
# Nodes
# ------------------------------------------------------------------

def make_fetch_slate(slate_fetcher: Optional[Callable] = None):
    def fetch_slate(state: AgentState) -> dict:
        fetcher = slate_fetcher or fetch_slate_from_mlb_api
        games = fetcher(state["date"])
        return {"games": games, "logs": [f"Slate: {len(games)} games"]}
    return fetch_slate


def fetch_player_stats(state: AgentState) -> dict:
    hitters, pitchers = {}, {}
    errors = []
    for g in state["games"]:
        for hname in g["lineup_home"] + g["lineup_away"]:
            if hname in hitters:
                continue
            try:
                hitters[hname] = get_hitter(hname, state["season"])
            except Exception as e:
                errors.append(f"hitter:{hname}:{e}")
        for pname in [g["pitcher_home"], g["pitcher_away"]]:
            if pname in pitchers or pname == "TBD":
                continue
            try:
                pitchers[pname] = get_pitcher(pname, state["season"])
            except Exception as e:
                errors.append(f"pitcher:{pname}:{e}")
    logs = [f"Loaded {len(hitters)} hitters, {len(pitchers)} pitchers"]
    if errors:
        logs.append(f"Errors: {len(errors)} (first: {errors[0]})")
    return {"hitters": hitters, "pitchers": pitchers, "logs": logs}


def fetch_park_weather(state: AgentState) -> dict:
    parks, weather = {}, {}
    for g in state["games"]:
        pname = g["park"]
        if pname not in parks:
            parks[pname] = get_park(pname)
            weather[pname] = get_weather(pname)
    return {"parks": parks, "weather": weather,
            "logs": [f"Parks/weather: {len(parks)} venues"]}


def run_projections(state: AgentState) -> dict:
    projections = []
    for g in state["games"]:
        park = state["parks"].get(g["park"])
        wx = state["weather"].get(g["park"])
        if not park or not wx:
            continue
        for lineup, opp_sp, team in [
            (g["lineup_home"], g["pitcher_away"], g["home"]),
            (g["lineup_away"], g["pitcher_home"], g["away"]),
        ]:
            p = state["pitchers"].get(opp_sp)
            if not p:
                continue
            for hname in lineup:
                h = state["hitters"].get(hname)
                if not h:
                    continue
                pr = project_hr(h, p, park, wx, expected_pa=4.3)
                pr["team"] = team
                pr["game_id"] = g["game_id"]
                projections.append(pr)
    projections.sort(key=lambda r: r["p_home_run"], reverse=True)
    return {"projections": projections,
            "logs": [f"Projected {len(projections)} hitters"]}


def should_fetch_odds(state: AgentState) -> str:
    """Conditional edge — return the name of the next node."""
    if not state["projections"]:
        return "skip_odds"
    top = max(p["adjusted_per_pa"] for p in state["projections"])
    return "fetch_market_odds" if top >= PER_PA_THRESHOLD else "skip_odds"


def fetch_market_odds(state: AgentState) -> dict:
    """Stub. Real: OddsAPI / OddsJam. Only priced players show up."""
    priced = [p["hitter"] for p in state["projections"][:12]]
    market = {name: 180 + i * 40 for i, name in enumerate(priced)}
    return {"market_odds": market, "skipped_odds": False,
            "logs": [f"Fetched {len(market)} market lines"]}


def skip_odds(state: AgentState) -> dict:
    return {"market_odds": {}, "skipped_odds": True,
            "logs": ["Skipped odds fetch (no strong-enough projections)"]}


def find_edges(state: AgentState) -> dict:
    rows = []
    for pr in state["projections"]:
        odds = state["market_odds"].get(pr["hitter"])
        if odds is None:
            rows.append({**pr, "market_odds": None,
                         "market_implied_prob": None,
                         "edge_pct_points": None,
                         "bet_recommendation": "NO LINE",
                         "model_prob": pr["p_home_run"]})
        else:
            rows.append({**pr, **edge_vs_market(pr["p_home_run"], odds)})
    return {"edges": rows, "logs": [f"Edges computed for {len(rows)} rows"]}


def summarize(state: AgentState) -> dict:
    if state.get("skipped_odds"):
        report = "No strong projections today; skipped market fetch and analysis."
    else:
        report = summarize_with_claude(state.get("edges", []))
    return {"report": report, "logs": ["Report ready"]}


# ------------------------------------------------------------------
# Graph builder
# ------------------------------------------------------------------

def build_graph(slate_fetcher: Optional[Callable] = None):
    from langgraph.graph import StateGraph, START, END
    g = StateGraph(AgentState)
    g.add_node("fetch_slate", make_fetch_slate(slate_fetcher))
    g.add_node("fetch_player_stats", fetch_player_stats)
    g.add_node("fetch_park_weather", fetch_park_weather)
    g.add_node("run_projections", run_projections)
    g.add_node("fetch_market_odds", fetch_market_odds)
    g.add_node("skip_odds", skip_odds)
    g.add_node("find_edges", find_edges)
    g.add_node("summarize", summarize)

    g.add_edge(START, "fetch_slate")
    g.add_edge("fetch_slate", "fetch_player_stats")
    g.add_edge("fetch_player_stats", "fetch_park_weather")
    g.add_edge("fetch_park_weather", "run_projections")
    g.add_conditional_edges("run_projections", should_fetch_odds,
                            {"fetch_market_odds": "fetch_market_odds",
                             "skip_odds": "skip_odds"})
    g.add_edge("fetch_market_odds", "find_edges")
    g.add_edge("skip_odds", "find_edges")
    g.add_edge("find_edges", "summarize")
    g.add_edge("summarize", END)
    return g.compile()


def run(date: str, season: int, slate_fetcher: Optional[Callable] = None) -> dict:
    app = build_graph(slate_fetcher=slate_fetcher)
    initial: AgentState = {
        "date": date, "season": season,
        "games": [], "hitters": {}, "pitchers": {},
        "parks": {}, "weather": {}, "projections": [],
        "market_odds": {}, "edges": [], "report": "", "logs": [],
    }
    return app.invoke(initial)


if __name__ == "__main__":
    import sys
    date = sys.argv[1] if len(sys.argv) > 1 else datetime.now().strftime("%Y-%m-%d")
    season = int(sys.argv[2]) if len(sys.argv) > 2 else datetime.now().year
    final = run(date, season)
    print(final["report"])
    print("\n--- logs ---")
    for l in final["logs"]:
        print(" •", l)
