"""
Strikeout Pipeline (LangGraph).

Reuses fetch_slate and disk-cached data layer from the HR project.
Adds:
  - fetch_k_stats: pitcher K rates + lineup K rates
  - fetch_umpires: home-plate umpire assignment + K delta
  - project_ks: run the Poisson model for each starter
  - fetch_k_props: O/U and alt lines from the book
  - find_k_edges: compare model to market
  - summarize: Claude briefing

Graph is structurally identical to the HR one — same conditional routing.
"""
from __future__ import annotations
from typing import TypedDict, Annotated, Optional, Callable
import operator

from k_model import (
    KPitcher, KBatter, LineupContext, Umpire,
    project_strikeouts, edge_vs_ou, edge_vs_alt,
)
from data_layer import fetch_slate_from_mlb_api
from park_weather import PARK_FACTORS
from summarizer import summarize_with_claude

LAMBDA_THRESHOLD = 5.5   # skip market fetch if no starter projects for >5.5 Ks


class KState(TypedDict, total=False):
    date: str
    season: int
    games: list
    pitchers: dict           # name -> KPitcher
    batters: dict            # name -> KBatter
    lineups: dict            # game_id -> {home: LineupContext, away: LineupContext}
    umpires: dict            # game_id -> Umpire
    projections: list        # per-starter dict
    market_props: dict       # pitcher_name -> {ou: {...}, alts: [...]}
    edges: list
    report: str
    skipped_market: bool
    logs: Annotated[list, operator.add]


# ------------------------------------------------------------------
# Stub fetchers — swap for real Statcast/API calls in production
# ------------------------------------------------------------------

def _stub_pitcher_stats(name):
    profiles = {
        "Gerrit Cole":    dict(k_per_bf_overall=0.310, k_per_bf_vs_lhb=0.290,
                               k_per_bf_vs_rhb=0.325, swstr_rate=0.135,
                               avg_batters_faced=26.5, throws="R"),
        "Tarik Skubal":   dict(k_per_bf_overall=0.335, k_per_bf_vs_lhb=0.360,
                               k_per_bf_vs_rhb=0.320, swstr_rate=0.150,
                               avg_batters_faced=27.0, throws="L"),
        "Paul Skenes":    dict(k_per_bf_overall=0.340, k_per_bf_vs_lhb=0.315,
                               k_per_bf_vs_rhb=0.355, swstr_rate=0.155,
                               avg_batters_faced=25.5, throws="R"),
        "Kyle Freeland":  dict(k_per_bf_overall=0.180, k_per_bf_vs_lhb=0.200,
                               k_per_bf_vs_rhb=0.170, swstr_rate=0.085,
                               avg_batters_faced=24.0, throws="L"),
        "Zack Wheeler":   dict(k_per_bf_overall=0.275, k_per_bf_vs_lhb=0.260,
                               k_per_bf_vs_rhb=0.285, swstr_rate=0.125,
                               avg_batters_faced=26.0, throws="R"),
    }
    return profiles.get(name)


def _stub_lineup_k_rate(team):
    # season-average K% for the whole lineup
    profiles = {
        "New York Yankees": 0.230, "Boston Red Sox": 0.235,
        "New York Mets": 0.225, "Philadelphia Phillies": 0.240,
        "Los Angeles Dodgers": 0.210, "Colorado Rockies": 0.245,
        "Cleveland Guardians": 0.190, "Houston Astros": 0.195,
    }
    return profiles.get(team, 0.225)


def _stub_umpires(game_id):
    profiles = {
        "PHI@NYM": Umpire("Angel Hernandez", -0.010),
        "LAD@COL": Umpire("Doug Eddings",     +0.005),
        "NYY@BOS": Umpire("Pat Hoberg",       +0.015),
    }
    return profiles.get(game_id)


def _stub_market_ou(name):
    """(line, over_odds, under_odds)"""
    profiles = {
        "Gerrit Cole":    (7.5, -105, -115),
        "Tarik Skubal":   (8.5, -110, -110),
        "Paul Skenes":    (8.5, +100, -120),
        "Kyle Freeland":  (4.5, -105, -115),
        "Zack Wheeler":   (6.5, -120, +100),
    }
    return profiles.get(name)


def _stub_market_alts(name):
    """List of (threshold, odds)."""
    profiles = {
        "Gerrit Cole":  [(8, +150), (9, +260), (10, +450)],
        "Tarik Skubal": [(9, +140), (10, +240), (11, +425)],
        "Paul Skenes":  [(9, +130), (10, +230), (11, +400)],
    }
    return profiles.get(name, [])


# ------------------------------------------------------------------
# Nodes
# ------------------------------------------------------------------

def fetch_slate(slate_fetcher: Optional[Callable] = None):
    def node(state: KState) -> dict:
        fetcher = slate_fetcher or (lambda d: [
            {"game_id": "PHI@NYM", "home": "New York Mets", "away": "Philadelphia Phillies",
             "park": "Citi Field", "pitcher_home": "Zack Wheeler", "pitcher_away": "Gerrit Cole",
             "lineup_home": [], "lineup_away": []},
            {"game_id": "LAD@COL", "home": "Colorado Rockies", "away": "Los Angeles Dodgers",
             "park": "Coors Field", "pitcher_home": "Kyle Freeland", "pitcher_away": "Paul Skenes",
             "lineup_home": [], "lineup_away": []},
            {"game_id": "NYY@BOS", "home": "Boston Red Sox", "away": "New York Yankees",
             "park": "Fenway Park", "pitcher_home": "Tarik Skubal", "pitcher_away": "Gerrit Cole",
             "lineup_home": [], "lineup_away": []},
        ])
        games = fetcher(state["date"])
        return {"games": games, "logs": [f"Slate: {len(games)} games"]}
    return node


def fetch_k_stats(state: KState) -> dict:
    pitchers, lineups = {}, {}
    for g in state["games"]:
        for sp in (g["pitcher_home"], g["pitcher_away"]):
            if sp in pitchers or sp == "TBD":
                continue
            data = _stub_pitcher_stats(sp)
            if data:
                pitchers[sp] = KPitcher(sp, **data)
        lineups[g["game_id"]] = {
            "home": LineupContext(_stub_lineup_k_rate(g["home"]), 9),
            "away": LineupContext(_stub_lineup_k_rate(g["away"]), 9),
        }
    return {"pitchers": pitchers, "lineups": lineups,
            "logs": [f"Loaded {len(pitchers)} pitchers, {len(lineups)} lineups"]}


def fetch_umpires(state: KState) -> dict:
    umps = {g["game_id"]: _stub_umpires(g["game_id"]) for g in state["games"]}
    return {"umpires": umps, "logs": [f"Umpires: {sum(1 for u in umps.values() if u)}/{len(umps)} assigned"]}


def project_ks(state: KState) -> dict:
    projections = []
    for g in state["games"]:
        park_factor = 1.0
        # Coors is a huge run park -> shortens outings
        if g["park"] == "Coors Field":
            park_factor = 1.15
        elif g["park"] == "Oracle Park":
            park_factor = 0.90
        ump = state["umpires"].get(g["game_id"])
        game_lineups = state["lineups"].get(g["game_id"], {})

        for role, sp_name, opp_side in [
            ("home", g["pitcher_home"], "away"),
            ("away", g["pitcher_away"], "home"),
        ]:
            sp = state["pitchers"].get(sp_name)
            if not sp:
                continue
            lineup = game_lineups.get(opp_side)
            if not lineup:
                continue
            proj = project_strikeouts(sp, lineup, park_run_factor=park_factor, umpire=ump)
            proj["game_id"] = g["game_id"]
            proj["park"] = g["park"]
            proj["opponent"] = g[opp_side]
            proj["umpire"] = ump.name if ump else None
            projections.append(proj)
    projections.sort(key=lambda p: p["lambda"], reverse=True)
    return {"projections": projections,
            "logs": [f"Projected {len(projections)} starters"]}


def should_fetch_market(state: KState) -> str:
    if not state["projections"]:
        return "skip_market"
    top_lam = max(p["lambda"] for p in state["projections"])
    return "fetch_k_props" if top_lam >= LAMBDA_THRESHOLD else "skip_market"


def fetch_k_props(state: KState) -> dict:
    props = {}
    for p in state["projections"]:
        ou = _stub_market_ou(p["pitcher"])
        alts = _stub_market_alts(p["pitcher"])
        if ou or alts:
            props[p["pitcher"]] = {"ou": ou, "alts": alts}
    return {"market_props": props, "skipped_market": False,
            "logs": [f"Fetched props for {len(props)} pitchers"]}


def skip_market(state: KState) -> dict:
    return {"market_props": {}, "skipped_market": True,
            "logs": ["Skipped market (no strong projections)"]}


def find_k_edges(state: KState) -> dict:
    edges = []
    for p in state["projections"]:
        market = state["market_props"].get(p["pitcher"])
        if not market:
            continue
        row = {"pitcher": p["pitcher"], "game_id": p["game_id"],
               "lambda": p["lambda"], "expected_bf": p["expected_bf"],
               "umpire": p["umpire"]}
        if market["ou"]:
            line, o_odds, u_odds = market["ou"]
            row["ou"] = edge_vs_ou(p["lambda"], line, o_odds, u_odds)
        row["alts"] = [edge_vs_alt(p["lambda"], t, o) for t, o in market["alts"]]
        edges.append(row)
    return {"edges": edges,
            "logs": [f"Computed edges for {len(edges)} pitchers"]}


def summarize(state: KState) -> dict:
    if state.get("skipped_market"):
        return {"report": "No strong-enough K projections today; skipped market analysis.",
                "logs": ["Report ready (skipped)"]}
    report = summarize_with_claude(state.get("edges", []))
    return {"report": report, "logs": ["Report ready"]}


# ------------------------------------------------------------------
# Graph
# ------------------------------------------------------------------

def build_k_graph(slate_fetcher: Optional[Callable] = None):
    from langgraph.graph import StateGraph, START, END
    g = StateGraph(KState)
    g.add_node("fetch_slate",   fetch_slate(slate_fetcher))
    g.add_node("fetch_k_stats", fetch_k_stats)
    g.add_node("fetch_umpires", fetch_umpires)
    g.add_node("project_ks",    project_ks)
    g.add_node("fetch_k_props", fetch_k_props)
    g.add_node("skip_market",   skip_market)
    g.add_node("find_k_edges",  find_k_edges)
    g.add_node("summarize",     summarize)
    g.add_edge(START, "fetch_slate")
    g.add_edge("fetch_slate", "fetch_k_stats")
    g.add_edge("fetch_k_stats", "fetch_umpires")
    g.add_edge("fetch_umpires", "project_ks")
    g.add_conditional_edges("project_ks", should_fetch_market,
                            {"fetch_k_props": "fetch_k_props",
                             "skip_market": "skip_market"})
    g.add_edge("fetch_k_props", "find_k_edges")
    g.add_edge("skip_market", "find_k_edges")
    g.add_edge("find_k_edges", "summarize")
    g.add_edge("summarize", END)
    return g.compile()


def run_k(date: str, season: int) -> dict:
    app = build_k_graph()
    initial: KState = {"date": date, "season": season, "games": [],
                       "pitchers": {}, "batters": {}, "lineups": {}, "umpires": {},
                       "projections": [], "market_props": {}, "edges": [],
                       "report": "", "logs": []}
    return app.invoke(initial)


if __name__ == "__main__":
    import sys
    from datetime import datetime
    date = sys.argv[1] if len(sys.argv) > 1 else datetime.now().strftime("%Y-%m-%d")
    season = int(sys.argv[2]) if len(sys.argv) > 2 else datetime.now().year
    final = run_k(date, season)

    print("=" * 78)
    print(f"STRIKEOUT PROJECTIONS — {date}")
    print("=" * 78)
    for p in final["projections"]:
        print(f"\n{p['pitcher']} vs {p['opponent']} @ {p['park']}")
        print(f"  λ = {p['lambda']:.2f} Ks  |  BF = {p['expected_bf']:.1f}  |  ump: {p['umpire']}")
        print(f"  P(6+): {p['p_over_5_5']:.1%}  P(7+): {p['p_over_6_5']:.1%}  "
              f"P(8+): {p['p_over_7_5']:.1%}  P(9+): {p['p_at_least_9']:.1%}")

    print("\n" + "=" * 78)
    print("MARKET EDGES")
    print("=" * 78)
    for e in final["edges"]:
        print(f"\n{e['pitcher']} (λ={e['lambda']:.2f})")
        if "ou" in e:
            ou = e["ou"]
            print(f"  O/U {ou['line']}: model over {ou['model_p_over']:.1%} vs "
                  f"market {ou['market_p_over']:.1%}  →  {ou['recommendation']} "
                  f"(edge {ou['best_edge_pp']:+.1f} pp)")
        for alt in e["alts"]:
            print(f"  {alt['threshold']}+ @ {alt['odds']:+d}: model {alt['model_prob']:.1%} "
                  f"vs market {alt['market_prob']:.1%}  →  {alt['recommendation']} "
                  f"(edge {alt['edge_pp']:+.1f} pp)")

    print("\n" + "=" * 78)
    print("BRIEFING")
    print("=" * 78)
    print(final["report"])
