"""
Data layer: real Statcast data via pybaseball, cached weekly on disk.

The cache is a simple JSON file keyed by (player_id, season). If the
cached entry is < CACHE_TTL_DAYS old, we use it; otherwise we refetch.

Also provides projected lineup fetching from the free MLB Stats API.
"""
from __future__ import annotations
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from hr_model import Hitter, Pitcher

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)
CACHE_TTL_DAYS = 7

LEAGUE_HR_PER_PA = 0.030


# ------------------------------------------------------------------
# Generic disk-cache helper
# ------------------------------------------------------------------

def _cache_path(key: str) -> Path:
    safe = key.replace("/", "_").replace(" ", "_")
    return CACHE_DIR / f"{safe}.json"


def cache_get(key: str) -> Optional[dict]:
    p = _cache_path(key)
    if not p.exists():
        return None
    payload = json.loads(p.read_text())
    ts = datetime.fromisoformat(payload["cached_at"])
    if datetime.now() - ts > timedelta(days=CACHE_TTL_DAYS):
        return None
    return payload["data"]


def cache_set(key: str, data: dict) -> None:
    p = _cache_path(key)
    p.write_text(json.dumps({
        "cached_at": datetime.now().isoformat(),
        "data": data,
    }, default=str))


# ------------------------------------------------------------------
# Hitter/pitcher stats via pybaseball
# ------------------------------------------------------------------

def _fetch_hitter_stats_live(player_name: str, season: int) -> dict:
    """Real pybaseball fetch. Isolated so tests can monkeypatch it."""
    from pybaseball import playerid_lookup, statcast_batter
    last, first = [p.strip() for p in player_name.split(" ", 1)][::-1]
    lookup = playerid_lookup(last, first)
    if lookup.empty:
        raise ValueError(f"No player id for {player_name}")
    pid = int(lookup.iloc[0]["key_mlbam"])
    df = statcast_batter(f"{season}-03-01", f"{season}-11-01", pid)
    total_pa = df["events"].notna().sum()
    if total_pa == 0:
        raise ValueError(f"No PA data for {player_name}")
    hrs = (df["events"] == "home_run").sum()
    vs_rhp = df[df["p_throws"] == "R"]
    vs_lhp = df[df["p_throws"] == "L"]
    def rate(sub):
        n = sub["events"].notna().sum()
        return (sub["events"] == "home_run").sum() / n if n else LEAGUE_HR_PER_PA
    bats = df["stand"].mode().iloc[0] if not df["stand"].mode().empty else "R"
    return {
        "hr_per_pa_overall": hrs / total_pa,
        "hr_per_pa_vs_rhp": rate(vs_rhp),
        "hr_per_pa_vs_lhp": rate(vs_lhp),
        "bats": bats,
    }


def get_hitter(player_name: str, season: int, live_fetcher=None) -> Hitter:
    """Return a Hitter, using cache when fresh."""
    key = f"hitter__{player_name}__{season}"
    cached = cache_get(key)
    if cached is None:
        fetcher = live_fetcher or _fetch_hitter_stats_live
        cached = fetcher(player_name, season)
        cache_set(key, cached)
    return Hitter(
        name=player_name,
        hr_per_pa_overall=cached["hr_per_pa_overall"],
        hr_per_pa_vs_rhp=cached["hr_per_pa_vs_rhp"],
        hr_per_pa_vs_lhp=cached["hr_per_pa_vs_lhp"],
        bats=cached["bats"],
    )


def _fetch_pitcher_stats_live(player_name: str, season: int) -> dict:
    from pybaseball import playerid_lookup, statcast_pitcher
    last, first = [p.strip() for p in player_name.split(" ", 1)][::-1]
    lookup = playerid_lookup(last, first)
    if lookup.empty:
        raise ValueError(f"No player id for {player_name}")
    pid = int(lookup.iloc[0]["key_mlbam"])
    df = statcast_pitcher(f"{season}-03-01", f"{season}-11-01", pid)
    total = df["events"].notna().sum()
    if total == 0:
        raise ValueError(f"No PA data for {player_name}")
    hrs = (df["events"] == "home_run").sum()
    vs_l = df[df["stand"] == "L"]
    vs_r = df[df["stand"] == "R"]
    def rate(sub):
        n = sub["events"].notna().sum()
        return (sub["events"] == "home_run").sum() / n if n else LEAGUE_HR_PER_PA
    throws = df["p_throws"].mode().iloc[0] if not df["p_throws"].mode().empty else "R"
    return {
        "hr_per_pa_overall": hrs / total,
        "hr_per_pa_vs_lhb": rate(vs_l),
        "hr_per_pa_vs_rhb": rate(vs_r),
        "throws": throws,
    }


def get_pitcher(player_name: str, season: int, live_fetcher=None) -> Pitcher:
    key = f"pitcher__{player_name}__{season}"
    cached = cache_get(key)
    if cached is None:
        fetcher = live_fetcher or _fetch_pitcher_stats_live
        cached = fetcher(player_name, season)
        cache_set(key, cached)
    return Pitcher(
        name=player_name,
        hr_per_pa_overall=cached["hr_per_pa_overall"],
        hr_per_pa_vs_lhb=cached["hr_per_pa_vs_lhb"],
        hr_per_pa_vs_rhb=cached["hr_per_pa_vs_rhb"],
        throws=cached["throws"],
    )


# ------------------------------------------------------------------
# Projected lineups via the free MLB Stats API
# ------------------------------------------------------------------

def fetch_slate_from_mlb_api(date_str: str, http_getter=None) -> list[dict]:
    """
    date_str: 'YYYY-MM-DD'. Returns list of game dicts compatible with the
    pipeline. Uses statsapi.mlb.com (no key needed).
    """
    import urllib.request
    def default_getter(url):
        with urllib.request.urlopen(url, timeout=15) as r:
            return json.loads(r.read().decode())
    getter = http_getter or default_getter

    schedule_url = (
        f"https://statsapi.mlb.com/api/v1/schedule"
        f"?sportId=1&date={date_str}&hydrate=probablePitcher,lineups"
    )
    data = getter(schedule_url)
    games = []
    for game in data.get("dates", [{}])[0].get("games", []):
        home_team = game["teams"]["home"]["team"]["name"]
        away_team = game["teams"]["away"]["team"]["name"]
        venue = game["venue"]["name"]
        home_sp = game["teams"]["home"].get("probablePitcher", {}).get("fullName", "TBD")
        away_sp = game["teams"]["away"].get("probablePitcher", {}).get("fullName", "TBD")
        lineups = game.get("lineups", {})
        home_lu = [p["fullName"] for p in lineups.get("homePlayers", [])]
        away_lu = [p["fullName"] for p in lineups.get("awayPlayers", [])]
        games.append({
            "game_id": f"{away_team}@{home_team}",
            "home": home_team, "away": away_team,
            "park": venue,
            "pitcher_home": home_sp, "pitcher_away": away_sp,
            "lineup_home": home_lu, "lineup_away": away_lu,
        })
    return games
