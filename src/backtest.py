"""
Backtester for the HR projection pipeline.

For each past date in a range:
  1. Fetch that day's actual games and lineups (MLB Stats API is historical too).
  2. Compute each hitter's talent using ONLY data before that date (no lookahead).
  3. Run the projection model.
  4. Look up who actually homered that day.
  5. Score predictions vs. outcomes.

Outputs:
  - per-prediction CSV
  - calibration curve data
  - summary metrics: Brier, log loss, ROI on flagged bets, top-N hit rate
"""
from __future__ import annotations
import csv
import json
import math
import sys, os
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Callable

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hr_model import Hitter, Pitcher, project_hr, edge_vs_market
from park_weather import get_park, get_weather

BACKTEST_CACHE = Path(__file__).resolve().parent.parent / "cache" / "backtest"
BACKTEST_CACHE.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------
# Historical data fetchers (isolated so tests can stub)
# ------------------------------------------------------------------

def fetch_historical_games(date_str: str, http_getter=None) -> list[dict]:
    """Same MLB Stats API works for past dates."""
    import urllib.request
    def default(url):
        with urllib.request.urlopen(url, timeout=15) as r:
            return json.loads(r.read().decode())
    getter = http_getter or default
    url = (f"https://statsapi.mlb.com/api/v1/schedule"
           f"?sportId=1&date={date_str}&hydrate=probablePitcher,lineups")
    data = getter(url)
    games = []
    for g in data.get("dates", [{}])[0].get("games", []):
        games.append({
            "game_pk": g["gamePk"],
            "date": date_str,
            "home": g["teams"]["home"]["team"]["name"],
            "away": g["teams"]["away"]["team"]["name"],
            "park": g["venue"]["name"],
            "pitcher_home": g["teams"]["home"].get("probablePitcher", {}).get("fullName", "TBD"),
            "pitcher_away": g["teams"]["away"].get("probablePitcher", {}).get("fullName", "TBD"),
            "lineup_home": [p["fullName"] for p in g.get("lineups", {}).get("homePlayers", [])],
            "lineup_away": [p["fullName"] for p in g.get("lineups", {}).get("awayPlayers", [])],
        })
    return games


def fetch_hitter_stats_as_of(name: str, season: int, cutoff_date: str,
                             live_fetcher=None) -> dict:
    """
    THE CRITICAL FUNCTION: only use data before cutoff_date.
    """
    if live_fetcher:
        return live_fetcher(name, season, cutoff_date)
    from pybaseball import playerid_lookup, statcast_batter
    last, first = [p.strip() for p in name.split(" ", 1)][::-1]
    lookup = playerid_lookup(last, first)
    if lookup.empty:
        raise ValueError(f"No id for {name}")
    pid = int(lookup.iloc[0]["key_mlbam"])
    # Season-to-date up to (but not including) cutoff
    end = (datetime.fromisoformat(cutoff_date) - timedelta(days=1)).strftime("%Y-%m-%d")
    df = statcast_batter(f"{season}-03-01", end, pid)
    total = df["events"].notna().sum()
    if total < 50:   # not enough data — regress heavily to league average
        return {"hr_per_pa_overall": 0.030,
                "hr_per_pa_vs_rhp": 0.030,
                "hr_per_pa_vs_lhp": 0.030,
                "bats": df["stand"].mode().iloc[0] if not df["stand"].mode().empty else "R"}
    hrs = (df["events"] == "home_run").sum()
    def rate(sub):
        n = sub["events"].notna().sum()
        return (sub["events"] == "home_run").sum() / n if n else 0.030
    return {
        "hr_per_pa_overall": hrs / total,
        "hr_per_pa_vs_rhp": rate(df[df["p_throws"] == "R"]),
        "hr_per_pa_vs_lhp": rate(df[df["p_throws"] == "L"]),
        "bats": df["stand"].mode().iloc[0] if not df["stand"].mode().empty else "R",
    }


def fetch_pitcher_stats_as_of(name: str, season: int, cutoff_date: str,
                              live_fetcher=None) -> dict:
    if live_fetcher:
        return live_fetcher(name, season, cutoff_date)
    from pybaseball import playerid_lookup, statcast_pitcher
    last, first = [p.strip() for p in name.split(" ", 1)][::-1]
    lookup = playerid_lookup(last, first)
    if lookup.empty:
        raise ValueError(f"No id for {name}")
    pid = int(lookup.iloc[0]["key_mlbam"])
    end = (datetime.fromisoformat(cutoff_date) - timedelta(days=1)).strftime("%Y-%m-%d")
    df = statcast_pitcher(f"{season}-03-01", end, pid)
    total = df["events"].notna().sum()
    if total < 50:
        return {"hr_per_pa_overall": 0.030,
                "hr_per_pa_vs_lhb": 0.030,
                "hr_per_pa_vs_rhb": 0.030,
                "throws": df["p_throws"].mode().iloc[0] if not df["p_throws"].mode().empty else "R"}
    hrs = (df["events"] == "home_run").sum()
    def rate(sub):
        n = sub["events"].notna().sum()
        return (sub["events"] == "home_run").sum() / n if n else 0.030
    return {
        "hr_per_pa_overall": hrs / total,
        "hr_per_pa_vs_lhb": rate(df[df["stand"] == "L"]),
        "hr_per_pa_vs_rhb": rate(df[df["stand"] == "R"]),
        "throws": df["p_throws"].mode().iloc[0] if not df["p_throws"].mode().empty else "R",
    }


def fetch_hr_hitters_for_date(date_str: str, http_getter=None) -> set[str]:
    """Return the set of player names who hit at least one HR on this date."""
    import urllib.request
    def default(url):
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read().decode())
    getter = http_getter or default
    # Get all gamePks for the date, then loop each boxscore
    sched = getter(f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&date={date_str}")
    hr_hitters: set[str] = set()
    for g in sched.get("dates", [{}])[0].get("games", []):
        pk = g["gamePk"]
        box = getter(f"https://statsapi.mlb.com/api/v1/game/{pk}/boxscore")
        for side in ("home", "away"):
            players = box["teams"][side]["players"]
            for pdata in players.values():
                stats = pdata.get("stats", {}).get("batting", {})
                if stats.get("homeRuns", 0) > 0:
                    hr_hitters.add(pdata["person"]["fullName"])
    return hr_hitters


# ------------------------------------------------------------------
# Scoring
# ------------------------------------------------------------------

def brier(pred: float, actual: int) -> float:
    return (pred - actual) ** 2


def log_loss(pred: float, actual: int, eps: float = 1e-9) -> float:
    p = max(min(pred, 1 - eps), eps)
    return -(actual * math.log(p) + (1 - actual) * math.log(1 - p))


def calibration_buckets(preds: list[float], actuals: list[int],
                        bucket_size: float = 0.05) -> list[dict]:
    buckets: dict[int, list] = {}
    for p, a in zip(preds, actuals):
        b = int(p / bucket_size)
        buckets.setdefault(b, []).append((p, a))
    rows = []
    for b in sorted(buckets):
        rows.append({
            "bucket_lo": round(b * bucket_size, 3),
            "bucket_hi": round((b + 1) * bucket_size, 3),
            "n": len(buckets[b]),
            "avg_predicted": round(sum(p for p, _ in buckets[b]) / len(buckets[b]), 3),
            "actual_hr_rate": round(sum(a for _, a in buckets[b]) / len(buckets[b]), 3),
        })
    return rows


def american_to_profit(stake: float, odds: int) -> float:
    """If bet wins, how much profit on this stake?"""
    if odds > 0:
        return stake * odds / 100
    return stake * 100 / abs(odds)


# ------------------------------------------------------------------
# Backtest runner
# ------------------------------------------------------------------

def run_backtest(dates: list[str], season: int,
                 hitter_fetcher: Optional[Callable] = None,
                 pitcher_fetcher: Optional[Callable] = None,
                 games_fetcher: Optional[Callable] = None,
                 hr_fetcher: Optional[Callable] = None,
                 market_odds_lookup: Optional[Callable] = None,
                 stake_per_bet: float = 10.0,
                 verbose: bool = False) -> dict:
    """
    Replays each date and returns per-prediction rows + summary metrics.
    """
    games_fn = games_fetcher or fetch_historical_games
    hr_fn = hr_fetcher or fetch_hr_hitters_for_date

    all_rows = []
    for date_str in dates:
        if verbose:
            print(f"[backtest] {date_str}")
        games = games_fn(date_str)
        if not games:
            continue
        actual_hitters = hr_fn(date_str)

        for g in games:
            park = get_park(g["park"])
            wx = get_weather(g["park"])
            for lineup, opp_sp, team in [
                (g["lineup_home"], g["pitcher_away"], g["home"]),
                (g["lineup_away"], g["pitcher_home"], g["away"]),
            ]:
                if opp_sp == "TBD":
                    continue
                try:
                    p_data = fetch_pitcher_stats_as_of(opp_sp, season, date_str,
                                                      live_fetcher=pitcher_fetcher)
                    pitcher = Pitcher(opp_sp, **p_data)
                except Exception:
                    continue

                for hname in lineup:
                    try:
                        h_data = fetch_hitter_stats_as_of(hname, season, date_str,
                                                         live_fetcher=hitter_fetcher)
                        hitter = Hitter(hname, **h_data)
                    except Exception:
                        continue
                    proj = project_hr(hitter, pitcher, park, wx, expected_pa=4.3)
                    row = {
                        "date": date_str,
                        "hitter": hname,
                        "team": team,
                        "pitcher": opp_sp,
                        "park": g["park"],
                        "model_prob": proj["p_home_run"],
                        "adjusted_per_pa": proj["adjusted_per_pa"],
                        "actual_hr": 1 if hname in actual_hitters else 0,
                    }
                    if market_odds_lookup:
                        odds = market_odds_lookup(date_str, hname)
                        if odds is not None:
                            row["market_odds"] = odds
                            ev = edge_vs_market(proj["p_home_run"], odds)
                            row["edge_pct_points"] = ev["edge_pct_points"]
                            row["bet_flag"] = ev["bet_recommendation"]
                    all_rows.append(row)

    return score(all_rows, stake_per_bet=stake_per_bet)


def score(rows: list[dict], stake_per_bet: float = 10.0) -> dict:
    if not rows:
        return {"rows": [], "summary": {"n": 0}}
    preds = [r["model_prob"] for r in rows]
    actuals = [r["actual_hr"] for r in rows]

    brier_score = sum(brier(p, a) for p, a in zip(preds, actuals)) / len(rows)
    ll = sum(log_loss(p, a) for p, a in zip(preds, actuals)) / len(rows)
    baseline_rate = sum(actuals) / len(actuals)
    baseline_brier = sum(brier(baseline_rate, a) for a in actuals) / len(actuals)

    # Top-N daily picks hit rate
    by_date: dict[str, list] = {}
    for r in rows:
        by_date.setdefault(r["date"], []).append(r)
    top5_hits, top5_total = 0, 0
    for day_rows in by_date.values():
        top5 = sorted(day_rows, key=lambda r: r["model_prob"], reverse=True)[:5]
        top5_hits += sum(r["actual_hr"] for r in top5)
        top5_total += len(top5)

    # ROI on flagged bets
    bets = [r for r in rows if r.get("bet_flag") == "BET"]
    total_staked = stake_per_bet * len(bets)
    total_profit = 0.0
    for b in bets:
        if b["actual_hr"] == 1:
            total_profit += american_to_profit(stake_per_bet, b["market_odds"])
        else:
            total_profit -= stake_per_bet
    roi = (total_profit / total_staked) if total_staked else None

    return {
        "rows": rows,
        "calibration": calibration_buckets(preds, actuals),
        "summary": {
            "n_predictions": len(rows),
            "dates_covered": len(by_date),
            "actual_hr_rate": round(baseline_rate, 4),
            "avg_model_prob": round(sum(preds) / len(preds), 4),
            "brier_score": round(brier_score, 5),
            "brier_baseline": round(baseline_brier, 5),
            "brier_skill_score": round(1 - brier_score / baseline_brier, 4) if baseline_brier else None,
            "log_loss": round(ll, 5),
            "top5_daily_hit_rate": round(top5_hits / top5_total, 4) if top5_total else None,
            "n_flagged_bets": len(bets),
            "total_staked": round(total_staked, 2),
            "total_profit": round(total_profit, 2),
            "roi_pct": round(roi * 100, 2) if roi is not None else None,
        },
    }


def save_results(result: dict, out_dir: str = "backtest_results") -> None:
    p = Path(out_dir)
    p.mkdir(exist_ok=True)
    with open(p / "predictions.csv", "w", newline="") as f:
        if result["rows"]:
            w = csv.DictWriter(f, fieldnames=list(result["rows"][0].keys()))
            w.writeheader()
            w.writerows(result["rows"])
    with open(p / "calibration.csv", "w", newline="") as f:
        if result["calibration"]:
            w = csv.DictWriter(f, fieldnames=list(result["calibration"][0].keys()))
            w.writeheader()
            w.writerows(result["calibration"])
    with open(p / "summary.json", "w") as f:
        json.dump(result["summary"], f, indent=2)
