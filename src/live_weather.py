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
    # lat/lon of home plate area; cf_bearing = compass direction plate -> center field.
    # roof=True: dome or retractable (treated as neutral; retractables ARE often open,
    # but we can't know from the API, so neutral is the honest default).
    "Chase Field":              {"lat": 33.4455, "lon": -112.0667, "cf_bearing":  20, "roof": True},
    "Sutter Health Park":       {"lat": 38.5802, "lon": -121.5136, "cf_bearing":  50, "roof": False},
    "Truist Park":              {"lat": 33.8908, "lon":  -84.4678, "cf_bearing":  30, "roof": False},
    "Camden Yards":             {"lat": 39.2839, "lon":  -76.6217, "cf_bearing":  30, "roof": False},
    "Fenway Park":              {"lat": 42.3467, "lon":  -71.0972, "cf_bearing":  45, "roof": False},
    "Wrigley Field":            {"lat": 41.9484, "lon":  -87.6553, "cf_bearing":  35, "roof": False},
    "Rate Field":               {"lat": 41.8299, "lon":  -87.6338, "cf_bearing":  35, "roof": False},
    "Great American Ball Park": {"lat": 39.0974, "lon":  -84.5082, "cf_bearing": 120, "roof": False},
    "Progressive Field":        {"lat": 41.4962, "lon":  -81.6852, "cf_bearing":  20, "roof": False},
    "Coors Field":              {"lat": 39.7559, "lon": -104.9942, "cf_bearing":   5, "roof": False},
    "Comerica Park":            {"lat": 42.3390, "lon":  -83.0485, "cf_bearing": 150, "roof": False},
    "Daikin Park":              {"lat": 29.7573, "lon":  -95.3555, "cf_bearing":  30, "roof": True},
    "Kauffman Stadium":         {"lat": 39.0517, "lon":  -94.4803, "cf_bearing":  50, "roof": False},
    "Angel Stadium":            {"lat": 33.8003, "lon": -117.8827, "cf_bearing":  45, "roof": False},
    "Dodger Stadium":           {"lat": 34.0739, "lon": -118.2400, "cf_bearing":  25, "roof": False},
    "loanDepot park":           {"lat": 25.7781, "lon":  -80.2197, "cf_bearing":  45, "roof": True},
    "American Family Field":    {"lat": 43.0280, "lon":  -87.9712, "cf_bearing":  60, "roof": True},
    "Target Field":             {"lat": 44.9817, "lon":  -93.2776, "cf_bearing": 100, "roof": False},
    "Citi Field":               {"lat": 40.7571, "lon":  -73.8458, "cf_bearing":  25, "roof": False},
    "Yankee Stadium":           {"lat": 40.8296, "lon":  -73.9262, "cf_bearing":  20, "roof": False},
    "Citizens Bank Park":       {"lat": 39.9061, "lon":  -75.1665, "cf_bearing":  20, "roof": False},
    "PNC Park":                 {"lat": 40.4469, "lon":  -80.0057, "cf_bearing": 110, "roof": False},
    "Petco Park":               {"lat": 32.7076, "lon": -117.1570, "cf_bearing":  10, "roof": False},
    "T-Mobile Park":            {"lat": 47.5914, "lon": -122.3325, "cf_bearing":  40, "roof": True},
    "Oracle Park":              {"lat": 37.7786, "lon": -122.3893, "cf_bearing":  80, "roof": False},
    "Busch Stadium":            {"lat": 38.6226, "lon":  -90.1928, "cf_bearing":  60, "roof": False},
    "Steinbrenner Field":       {"lat": 27.9803, "lon":  -82.5068, "cf_bearing":  20, "roof": False},
    "Globe Life Field":         {"lat": 32.7473, "lon":  -97.0845, "cf_bearing":  20, "roof": True},
    "Rogers Centre":            {"lat": 43.6414, "lon":  -79.3894, "cf_bearing":  10, "roof": True},
    "Nationals Park":           {"lat": 38.8730, "lon":  -77.0074, "cf_bearing":  25, "roof": False},
}
# Former / alternate names PropFinder or MLB feeds may still use -> same entry.
_ALIASES = {
    "Minute Maid Park": "Daikin Park",
    "Guaranteed Rate Field": "Rate Field",
    "Tropicana Field": "Steinbrenner Field",   # verify which park TB uses this season
    "Oakland Coliseum": "Sutter Health Park",
}
for _old, _new in _ALIASES.items():
    STADIUM_META.setdefault(_old, dict(STADIUM_META[_new]))
STADIUM_META["Tropicana Field"]["roof"] = True    # the Trop itself is a dome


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
