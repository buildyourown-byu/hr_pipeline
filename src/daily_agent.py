"""
Daily Autonomous Agent
----------------------
Runs the entire HR prop workflow with zero human intervention.

Workflow (each node is an autonomous step):
  1. wake_up:              set today's date + season
  2. fetch_dtp_candidates: pull DTP tier list (PropFinder API or CSV)
  3. fetch_slate:          MLB Stats API - games + probable pitchers + lineups
  4. fetch_pitcher_arsenal: Baseball Savant pitch mix + HR/PA splits
  5. fetch_starter_length: FanGraphs IP/GS per pitcher
  6. fetch_platoon_splits: FanGraphs splits per hitter (regressed)
  7. fetch_news:           MLB Stats API IL + RotoWire beat notes
  8. fetch_weather:        OpenWeatherMap per stadium
  9. fetch_multi_book_odds: DraftKings + FanDuel + Caesars (line shopping)
 10. run_projections:      call pipeline_v2 with all gathered data
 11. rank_and_filter:      keep only BET edges
 12. notify:               Discord/Slack/email the final picks
 13. log_to_db:            persist picks + outcomes for calibration

Every fetcher takes an optional stub for offline testing.
"""
from __future__ import annotations
from typing import TypedDict, Annotated, Callable, Optional
from datetime import datetime
import operator
import json

from pipeline_v2 import run_v2


class DailyAgentState(TypedDict, total=False):
    date: str
    season: int
    dtp_candidates: list        # from PropFinder
    slate: list                 # games + lineups
    pitcher_arsenals: dict      # pitcher -> pitch mix
    starter_lengths: dict       # pitcher -> avg IP/GS
    platoon_splits: dict        # hitter -> RawSplits
    news_flags: dict            # player -> status
    weather: dict               # park -> Weather
    multi_book_odds: dict       # hitter -> {book: odds}
    best_odds: dict             # hitter -> (best_book, best_odds)
    v2_input: list              # assembled DTPCandidate list
    v2_result: dict             # output of run_v2
    filtered_picks: list        # only BET recs
    notification_sent: bool
    logs: Annotated[list, operator.add]


# ------------------------------------------------------------------
# Fetcher stubs — swap for real integrations in production
# ------------------------------------------------------------------

def stub_fetch_dtp(date: str) -> list:
    return [
        {"name": "Kyle Schwarber", "dtp_tier": "INSANE", "bats": "L"},
        {"name": "Aaron Judge", "dtp_tier": "INSANE", "bats": "R"},
        {"name": "Gunnar Henderson", "dtp_tier": "ELITE", "bats": "L"},
        {"name": "Ryan O'Hearn", "dtp_tier": "FLY BALL", "bats": "L"},
    ]


def stub_fetch_slate(date: str) -> list:
    return [
        {"game_id": "NYY@PHI", "away": "NYY", "home": "PHI",
         "park": "Citizens Bank Park",
         "pitcher_home": "RHP Phillies", "pitcher_away": "RHP Yankees",
         "lineup_home": ["Kyle Schwarber", "Trea Turner", "Bryce Harper"],
         "lineup_away": ["Aaron Judge", "Juan Soto"]},
        {"game_id": "ATL@BAL", "away": "ATL", "home": "BAL",
         "park": "Camden Yards",
         "pitcher_home": "Brandon Young", "pitcher_away": "Bryce Elder",
         "lineup_home": ["Gunnar Henderson", "Ryan O'Hearn"],
         "lineup_away": []},
    ]


def stub_fetch_arsenals(pitcher_names: list) -> dict:
    return {p: {"hr_per_pa_vs_lhb": 0.035, "hr_per_pa_vs_rhb": 0.030,
                "throws": "R", "top_pitches": ["fastball", "slider"]}
            for p in pitcher_names}


def stub_fetch_starter_lengths(pitcher_names: list) -> dict:
    return {p: 5.8 for p in pitcher_names}


def stub_fetch_platoon(hitter_names: list) -> dict:
    return {n: {"raw_pa_vs_rhp": 450, "raw_hr_vs_rhp": 25,
                "raw_pa_vs_lhp": 180, "raw_hr_vs_lhp": 8}
            for n in hitter_names}


def stub_fetch_news(hitter_names: list) -> dict:
    return {n: {"is_active": True, "concern_flags": []} for n in hitter_names}


def stub_fetch_weather(parks: list) -> dict:
    from hr_model import Weather
    return {p: Weather(temp_f=82, wind_mph=6, wind_direction="cross") for p in parks}


def stub_fetch_multi_book(hitter_names: list) -> dict:
    """Realistic: same hitter priced differently across books."""
    base_odds = {"Kyle Schwarber": 240, "Aaron Judge": 210,
                 "Gunnar Henderson": 280, "Ryan O'Hearn": 550}
    result = {}
    for n in hitter_names:
        base = base_odds.get(n, 400)
        result[n] = {
            "DraftKings": base,
            "FanDuel": base + 20,
            "Caesars": base - 15,
            "BetMGM": base + 10,
        }
    return result


# ------------------------------------------------------------------
# Nodes
# ------------------------------------------------------------------

def wake_up(state: DailyAgentState) -> dict:
    today = datetime.now().strftime("%Y-%m-%d")
    return {"date": today, "season": datetime.now().year,
            "logs": [f"Agent started for {today}"]}


def fetch_dtp_candidates(state: DailyAgentState,
                         fetcher: Optional[Callable] = None) -> dict:
    f = fetcher or stub_fetch_dtp
    cands = f(state["date"])
    return {"dtp_candidates": cands,
            "logs": [f"DTP: {len(cands)} candidates from PropFinder"]}


def fetch_slate(state: DailyAgentState,
                fetcher: Optional[Callable] = None) -> dict:
    f = fetcher or stub_fetch_slate
    slate = f(state["date"])
    return {"slate": slate, "logs": [f"Slate: {len(slate)} games"]}


def fetch_pitcher_arsenals(state: DailyAgentState,
                           fetcher: Optional[Callable] = None) -> dict:
    f = fetcher or stub_fetch_arsenals
    pitchers = []
    for g in state["slate"]:
        pitchers.extend([g["pitcher_home"], g["pitcher_away"]])
    arsenals = f(list(set(pitchers)))
    return {"pitcher_arsenals": arsenals,
            "logs": [f"Arsenals: {len(arsenals)} pitchers from Baseball Savant"]}


def fetch_starter_lengths(state: DailyAgentState,
                          fetcher: Optional[Callable] = None) -> dict:
    f = fetcher or stub_fetch_starter_lengths
    pitchers = list(state["pitcher_arsenals"].keys())
    lengths = f(pitchers)
    return {"starter_lengths": lengths,
            "logs": [f"IP/GS: {len(lengths)} pitchers from FanGraphs"]}


def fetch_platoon(state: DailyAgentState,
                  fetcher: Optional[Callable] = None) -> dict:
    f = fetcher or stub_fetch_platoon
    names = [c["name"] for c in state["dtp_candidates"]]
    splits = f(names)
    return {"platoon_splits": splits,
            "logs": [f"Platoon splits: {len(splits)} hitters"]}


def fetch_news(state: DailyAgentState,
               fetcher: Optional[Callable] = None) -> dict:
    f = fetcher or stub_fetch_news
    names = [c["name"] for c in state["dtp_candidates"]]
    news = f(names)
    return {"news_flags": news,
            "logs": [f"News check: {len(news)} players"]}


def fetch_weather(state: DailyAgentState,
                  fetcher: Optional[Callable] = None) -> dict:
    f = fetcher or stub_fetch_weather
    parks = list(set(g["park"] for g in state["slate"]))
    wx = f(parks)
    return {"weather": wx, "logs": [f"Weather: {len(wx)} parks"]}


def fetch_multi_book_odds(state: DailyAgentState,
                          fetcher: Optional[Callable] = None) -> dict:
    """The KEY line-shopping step. Fetches HR prop odds from every book."""
    f = fetcher or stub_fetch_multi_book
    names = [c["name"] for c in state["dtp_candidates"]]
    odds = f(names)
    # For each hitter, pick the BEST (highest positive) line
    best = {}
    for name, book_odds in odds.items():
        best_book = max(book_odds, key=lambda b: book_odds[b])
        best[name] = (best_book, book_odds[best_book])
    return {"multi_book_odds": odds, "best_odds": best,
            "logs": [f"Line-shopped {len(odds)} hitters across "
                     f"{len(next(iter(odds.values())))} books"]}


def assemble_v2_input(state: DailyAgentState) -> dict:
    """Combine everything into the DTPCandidate shape run_v2 expects."""
    hitter_to_game = {}
    for g in state["slate"]:
        for h in g["lineup_home"]:
            hitter_to_game[h] = ("home", g)
        for h in g["lineup_away"]:
            hitter_to_game[h] = ("away", g)

    v2_input = []
    skipped = []
    for c in state["dtp_candidates"]:
        side_game = hitter_to_game.get(c["name"])
        if not side_game:
            skipped.append(c["name"])
            continue
        side, g = side_game
        opp_sp = g["pitcher_away"] if side == "home" else g["pitcher_home"]
        arsenal = state["pitcher_arsenals"].get(opp_sp, {})
        splits = state["platoon_splits"].get(c["name"], {})
        best = state["best_odds"].get(c["name"])
        # Determine batting order slot from lineup
        lineup = g["lineup_home"] if side == "home" else g["lineup_away"]
        slot = lineup.index(c["name"]) + 1 if c["name"] in lineup else 5

        v2_input.append({
            "name": c["name"], "dtp_tier": c["dtp_tier"], "bats": c["bats"],
            "raw_pa_vs_rhp": splits.get("raw_pa_vs_rhp", 0),
            "raw_hr_vs_rhp": splits.get("raw_hr_vs_rhp", 0),
            "raw_pa_vs_lhp": splits.get("raw_pa_vs_lhp", 0),
            "raw_hr_vs_lhp": splits.get("raw_hr_vs_lhp", 0),
            "batting_order_slot": slot,
            "opposing_pitcher_name": opp_sp,
            "opposing_pitcher_throws": arsenal.get("throws", "R"),
            "opposing_pitcher_hr_per_pa_vs_lhb": arsenal.get("hr_per_pa_vs_lhb", 0.030),
            "opposing_pitcher_hr_per_pa_vs_rhb": arsenal.get("hr_per_pa_vs_rhb", 0.030),
            "opposing_starter_avg_ip": state["starter_lengths"].get(opp_sp, 5.5),
            "park": g["park"],
            "team": g["home"] if side == "home" else g["away"],
            "market_odds": best[1] if best else None,
            "best_book": best[0] if best else None,
        })
    return {"v2_input": v2_input,
            "logs": [f"Assembled {len(v2_input)} candidates; skipped {len(skipped)} (not in lineups)"]}


def run_projections(state: DailyAgentState) -> dict:
    """Feed the assembled candidates into the v2 pipeline."""
    result = run_v2(state["v2_input"])
    return {"v2_result": result,
            "logs": [f"Projections done: {len(result.get('projections', []))} hitters ranked"]}


def rank_and_filter(state: DailyAgentState) -> dict:
    """Keep only picks with edge > 3 pp."""
    picks = [p for p in state["v2_result"].get("projections", [])
             if p.get("edge_pct_points") is not None and p["edge_pct_points"] > 3.0]
    # Attach best-book info for the notification
    for pick in picks:
        best = state["best_odds"].get(pick["hitter"])
        if best:
            pick["best_book"] = best[0]
    return {"filtered_picks": picks,
            "logs": [f"Filtered to {len(picks)} +EV picks (edge > 3 pp)"]}


def notify(state: DailyAgentState,
           sender: Optional[Callable] = None) -> dict:
    """Send picks to Discord/Slack/email. Stub prints to stdout."""
    picks = state["filtered_picks"]
    if not picks:
        msg = f"[{state['date']}] No +EV picks today."
    else:
        lines = [f"🎯 HR Picks for {state['date']}"]
        for p in picks:
            lines.append(
                f"  {p['hitter']:<20} {p['dtp_tier']:<10} "
                f"{p['p_home_run_final']*100:.1f}% model  "
                f"vs {p.get('best_book','?')} @ {p['market_odds']:+d}  "
                f"edge {p['edge_pct_points']:+.1f} pp"
            )
        msg = "\n".join(lines)
    if sender:
        sender(msg)
    else:
        print(msg)
    return {"notification_sent": True, "logs": ["Notification sent"]}


def log_outcomes(state: DailyAgentState,
                 db_writer: Optional[Callable] = None) -> dict:
    """Persist picks for later calibration analysis."""
    payload = {"date": state["date"], "picks": state["filtered_picks"]}
    if db_writer:
        db_writer(payload)
    return {"logs": [f"Logged {len(state['filtered_picks'])} picks for tracking"]}


# ------------------------------------------------------------------
# Graph
# ------------------------------------------------------------------

def build_daily_agent(
    dtp_fetcher=None, slate_fetcher=None, arsenal_fetcher=None,
    length_fetcher=None, platoon_fetcher=None, news_fetcher=None,
    weather_fetcher=None, odds_fetcher=None,
    notifier=None, db_writer=None,
):
    from langgraph.graph import StateGraph, START, END
    g = StateGraph(DailyAgentState)
    g.add_node("wake_up", wake_up)
    g.add_node("fetch_dtp",     lambda s: fetch_dtp_candidates(s, dtp_fetcher))
    g.add_node("fetch_slate",   lambda s: fetch_slate(s, slate_fetcher))
    g.add_node("fetch_arsenals",lambda s: fetch_pitcher_arsenals(s, arsenal_fetcher))
    g.add_node("fetch_lengths", lambda s: fetch_starter_lengths(s, length_fetcher))
    g.add_node("fetch_platoon", lambda s: fetch_platoon(s, platoon_fetcher))
    g.add_node("fetch_news",    lambda s: fetch_news(s, news_fetcher))
    g.add_node("fetch_weather", lambda s: fetch_weather(s, weather_fetcher))
    g.add_node("fetch_odds",    lambda s: fetch_multi_book_odds(s, odds_fetcher))
    g.add_node("assemble",      assemble_v2_input)
    g.add_node("project",       run_projections)
    g.add_node("filter",        rank_and_filter)
    g.add_node("notify",        lambda s: notify(s, notifier))
    g.add_node("log_outcomes",  lambda s: log_outcomes(s, db_writer))

    g.add_edge(START, "wake_up")
    g.add_edge("wake_up", "fetch_dtp")
    g.add_edge("fetch_dtp", "fetch_slate")
    g.add_edge("fetch_slate", "fetch_arsenals")
    g.add_edge("fetch_arsenals", "fetch_lengths")
    g.add_edge("fetch_lengths", "fetch_platoon")
    g.add_edge("fetch_platoon", "fetch_news")
    g.add_edge("fetch_news", "fetch_weather")
    g.add_edge("fetch_weather", "fetch_odds")
    g.add_edge("fetch_odds", "assemble")
    g.add_edge("assemble", "project")
    g.add_edge("project", "filter")
    g.add_edge("filter", "notify")
    g.add_edge("notify", "log_outcomes")
    g.add_edge("log_outcomes", END)
    return g.compile()


def run_daily_agent(**fetchers) -> dict:
    app = build_daily_agent(**fetchers)
    return app.invoke({"date": "", "season": 0, "dtp_candidates": [],
                       "slate": [], "pitcher_arsenals": {}, "starter_lengths": {},
                       "platoon_splits": {}, "news_flags": {}, "weather": {},
                       "multi_book_odds": {}, "best_odds": {}, "v2_input": [],
                       "v2_result": {}, "filtered_picks": [],
                       "notification_sent": False, "logs": []})


if __name__ == "__main__":
    result = run_daily_agent()
    print("\n--- Agent Logs ---")
    for l in result["logs"]:
        print(" •", l)
