"""
Weather with real API + stadium orientation logic.

Every ballpark has a specific outfield orientation (compass bearing from home
plate to CF). A "wind out to CF" means the wind is blowing FROM home plate
TOWARD center field. We resolve raw meteorological wind (compass direction
+ speed) against each park's orientation to classify it as out/in/cross for
HR carry calculations.
"""
from __future__ import annotations
import math
import os
import json
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Optional

from hr_model import Weather

CACHE = Path(__file__).resolve().parent.parent / "cache" / "weather"
CACHE.mkdir(parents=True, exist_ok=True)


# Stadium coordinates + CF bearing (degrees from home plate, 0=N, 90=E, 180=S, 270=W)
STADIUM_META = {
    "Citizens Bank Park":       {"lat": 39.9061, "lon": -75.1665, "cf_bearing":  20, "roof": False},
    "Citi Field":               {"lat": 40.7571, "lon": -73.8458, "cf_bearing":  25, "roof": False},
    "Yankee Stadium":           {"lat": 40.8296, "lon": -73.9262, "cf_bearing":  20, "roof": False},
    "Fenway Park":              {"lat": 42.3467, "lon": -71.0972, "cf_bearing":  45, "roof": False},
    "Coors Field":              {"lat": 39.7559, "lon": -104.9942,"cf_bearing":   0, "roof": False},
    "Oracle Park":              {"lat": 37.7786, "lon": -122.3893,"cf_bearing":  95, "roof": False},
    "Dodger Stadium":           {"lat": 34.0739, "lon": -118.2400,"cf_bearing":  25, "roof": False},
    "Great American Ball Park": {"lat": 39.0975, "lon":  -84.5074,"cf_bearing":   5, "roof": False},
    "Wrigley Field":            {"lat": 41.9484, "lon":  -87.6553,"cf_bearing":  35, "roof": False},
    "Minute Maid Park":         {"lat": 29.7570, "lon":  -95.3555,"cf_bearing":   0, "roof": True},
    "Camden Yards":             {"lat": 39.2839, "lon":  -76.6216,"cf_bearing":  30, "roof": False},
    "Oriole Park at Camden Yards": {"lat": 39.2839, "lon": -76.6216,"cf_bearing":  30, "roof": False},
    "PNC Park":                 {"lat": 40.4469, "lon":  -80.0057,"cf_bearing":  60, "roof": False},
    "Truist Park":              {"lat": 33.8908, "lon":  -84.4678,"cf_bearing":  25, "roof": False},
    "Tropicana Field":          {"lat": 27.7683, "lon":  -82.6534,"cf_bearing":  60, "roof": True},
    "T-Mobile Park":             {"lat": 47.5914, "lon": -122.3325,"cf_bearing":  10, "roof": True},
}


def resolve_wind(wind_compass_deg: float, wind_speed_mph: float,
                 cf_bearing_deg: float) -> tuple[str, float]:
    """
    Convert meteorological wind (direction wind is coming FROM) into
    outfield-relative wind.

    Meteorologically: "wind 270" means wind FROM the west, blowing east.
    For HR carry, we want the wind vector pointing home plate -> outfield.
    """
    wind_toward = (wind_compass_deg + 180) % 360      # direction it's blowing TO
    delta = abs(((wind_toward - cf_bearing_deg + 180) % 360) - 180)
    # delta = angular separation from "straight out to CF"
    if delta <= 45:
        return "out", wind_speed_mph
    if delta >= 135:
        return "in", wind_speed_mph
    return "cross", wind_speed_mph


def _cache_key(park: str, date: str) -> Path:
    safe = park.replace(" ", "_").replace("'", "")
    return CACHE / f"{safe}_{date}.json"


def fetch_openweather(lat: float, lon: float, api_key: str) -> dict:
    url = (f"https://api.openweathermap.org/data/2.5/weather"
           f"?lat={lat}&lon={lon}&units=imperial&appid={api_key}")
    with urllib.request.urlopen(url, timeout=15) as r:
        return json.loads(r.read().decode())


def get_live_weather(park_name: str, http_fetcher=None) -> Weather:
    """
    Real weather with cache. Falls back to neutral defaults if:
      - park not in STADIUM_META
      - OPENWEATHER_API_KEY not set
      - retractable roof (weather doesn't matter)
      - API call fails
    """
    meta = STADIUM_META.get(park_name)
    if not meta:
        return Weather(temp_f=75, wind_mph=5, wind_direction="none")
    if meta.get("roof"):
        return Weather(temp_f=72, wind_mph=0, wind_direction="none")

    today = datetime.now().strftime("%Y-%m-%d")
    cache_file = _cache_key(park_name, today)
    if cache_file.exists():
        data = json.loads(cache_file.read_text())
        return Weather(**data)

    api_key = os.environ.get("OPENWEATHER_API_KEY")
    if not api_key:
        return Weather(temp_f=75, wind_mph=5, wind_direction="none")

    try:
        fetcher = http_fetcher or fetch_openweather
        raw = fetcher(meta["lat"], meta["lon"], api_key)
        temp = raw["main"]["temp"]
        wind_speed = raw["wind"]["speed"]
        wind_deg = raw["wind"].get("deg", 0)
        direction, speed = resolve_wind(wind_deg, wind_speed, meta["cf_bearing"])
        wx = Weather(temp_f=temp, wind_mph=speed, wind_direction=direction)
        cache_file.write_text(json.dumps({
            "temp_f": wx.temp_f, "wind_mph": wx.wind_mph,
            "wind_direction": wx.wind_direction,
        }))
        return wx
    except Exception:
        return Weather(temp_f=75, wind_mph=5, wind_direction="none")
