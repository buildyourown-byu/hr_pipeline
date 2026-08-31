"""
Injury / news screener.

Pulls beat-writer alerts, injury designations, and lineup surprises for a
given player. Returns structured flags the pipeline can use to downgrade
projections or filter picks entirely.

Data sources (in production):
  - MLB Stats API /people/{id}/status  → IL status
  - RotoWire/RotoGrinders scrapes for daily notes
  - Twitter/X beat writer lists (via Nitter or paid API)
  - MLB Stats API game feed for late scratches

Everything here is designed with the same stub-fetcher pattern so tests run
offline and real fetchers can be swapped in later.
"""
from __future__ import annotations
import json
import urllib.request
from dataclasses import dataclass, field
from typing import Optional, Callable


@dataclass
class PlayerStatus:
    name: str
    is_active: bool = True             # in lineup / not on IL
    injury_note: Optional[str] = None  # "day-to-day wrist", etc.
    concern_flags: list[str] = field(default_factory=list)  # ["returning from IL", "hit by pitch yesterday"]
    projection_multiplier: float = 1.0 # apply to model probability
    should_exclude: bool = False       # skip the pick entirely


def fetch_injury_status_mlb(player_name: str, http_getter: Optional[Callable] = None) -> Optional[dict]:
    """Try MLB Stats API for injury/IL status."""
    def default(url):
        with urllib.request.urlopen(url, timeout=15) as r:
            return json.loads(r.read().decode())
    getter = http_getter or default
    try:
        search = getter(f"https://statsapi.mlb.com/api/v1/people/search?names={urllib.parse.quote(player_name)}")
        people = search.get("people", [])
        if not people:
            return None
        pid = people[0]["id"]
        detail = getter(f"https://statsapi.mlb.com/api/v1/people/{pid}?hydrate=currentTeam")
        return detail.get("people", [{}])[0]
    except Exception:
        return None


def screen_player(name: str,
                  injury_fetcher: Optional[Callable] = None,
                  news_fetcher: Optional[Callable] = None) -> PlayerStatus:
    """
    Aggregate all news sources into a single PlayerStatus.
    In stub mode returns clean status; real deployment wires in scrapers.
    """
    status = PlayerStatus(name=name)

    if injury_fetcher:
        info = injury_fetcher(name)
        if info:
            status_code = info.get("status_code", "A")
            if status_code in ("D10", "D15", "D60", "IL10", "IL15", "IL60"):
                status.is_active = False
                status.should_exclude = True
                status.injury_note = f"On IL ({status_code})"
                return status
            if status_code == "DTD":
                status.concern_flags.append("Day-to-day")
                status.projection_multiplier *= 0.85

    if news_fetcher:
        notes = news_fetcher(name) or []
        for note in notes:
            severity = note.get("severity", "low")
            reason = note.get("reason", "")
            status.concern_flags.append(reason)
            if severity == "high":
                status.projection_multiplier *= 0.70
            elif severity == "medium":
                status.projection_multiplier *= 0.85
            elif severity == "low":
                status.projection_multiplier *= 0.95

    return status


def bulk_screen(names: list[str],
                injury_fetcher: Optional[Callable] = None,
                news_fetcher: Optional[Callable] = None) -> dict[str, PlayerStatus]:
    return {n: screen_player(n, injury_fetcher, news_fetcher) for n in names}
