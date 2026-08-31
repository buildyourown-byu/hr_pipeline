"""
Park factors (static) and weather (stub — swap for a real API).
"""
from hr_model import Park, Weather

# HR park factors, LHB / RHB. Real values from FanGraphs/Statcast park-factor tables.
PARK_FACTORS = {
    "Citizens Bank Park":     (1.10, 1.05),
    "Citi Field":             (0.95, 0.97),
    "Coors Field":            (1.28, 1.32),
    "Fenway Park":            (0.98, 1.08),
    "Yankee Stadium":         (1.20, 1.02),
    "Oracle Park":            (0.82, 0.88),
    "Great American Ball Park": (1.15, 1.18),
    "Dodger Stadium":         (1.05, 1.05),
    "Wrigley Field":          (1.00, 1.00),
    "Minute Maid Park":       (1.05, 1.08),
}


def get_park(name: str) -> Park:
    lhb, rhb = PARK_FACTORS.get(name, (1.0, 1.0))
    return Park(name=name, hr_factor_lhb=lhb, hr_factor_rhb=rhb)


def get_weather(park_name: str, live_fetcher=None) -> Weather:
    """Stub. Real version: OpenWeatherMap with stadium coords."""
    if live_fetcher:
        return live_fetcher(park_name)
    # neutral default
    return Weather(temp_f=75, wind_mph=5, wind_direction="none")
