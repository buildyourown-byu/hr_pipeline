"""
Park factors (static) and weather (stub — swap for a real API).
"""
from hr_model import Park, Weather

# HR park factors, LHB / RHB. Real values from FanGraphs/Statcast park-factor tables.
PARK_FACTORS = {
    # (LHB, RHB) HR park factors, approximate multi-year. 1.00 = neutral.
    # Refine from a published park-factor table when you have an evening;
    # the eval set should include any park you change.
    "Chase Field":              (1.02, 1.03),
    "Sutter Health Park":       (1.04, 1.04),
    "Truist Park":              (1.05, 1.06),
    "Camden Yards":             (1.06, 1.00),
    "Fenway Park":              (0.98, 1.08),
    "Wrigley Field":            (1.05, 1.04),
    "Rate Field":               (1.12, 1.15),
    "Great American Ball Park": (1.22, 1.20),
    "Progressive Field":        (0.94, 0.96),
    "Coors Field":              (1.28, 1.32),
    "Comerica Park":            (0.92, 0.88),
    "Daikin Park":              (1.02, 1.04),
    "Kauffman Stadium":         (0.85, 0.88),
    "Angel Stadium":            (1.03, 1.05),
    "Dodger Stadium":           (1.06, 1.10),
    "loanDepot park":           (0.88, 0.90),
    "American Family Field":    (1.08, 1.10),
    "Target Field":             (0.96, 0.98),
    "Citi Field":               (0.95, 0.97),
    "Yankee Stadium":           (1.20, 1.02),
    "Citizens Bank Park":       (1.10, 1.05),
    "PNC Park":                 (0.90, 0.88),
    "Petco Park":               (0.92, 0.94),
    "T-Mobile Park":            (0.90, 0.92),
    "Oracle Park":              (0.82, 0.85),
    "Busch Stadium":            (0.92, 0.94),
    "Steinbrenner Field":       (1.06, 1.04),
    "Globe Life Field":         (0.98, 1.00),
    "Rogers Centre":            (1.04, 1.06),
    "Nationals Park":           (1.02, 1.03),
}
for _old, _new in {"Minute Maid Park": "Daikin Park", "Guaranteed Rate Field": "Rate Field",
                   "Tropicana Field": "Steinbrenner Field", "Oakland Coliseum": "Sutter Health Park"}.items():
    PARK_FACTORS.setdefault(_old, PARK_FACTORS[_new])


def get_park(name: str) -> Park:
    lhb, rhb = PARK_FACTORS.get(name, (1.0, 1.0))
    return Park(name=name, hr_factor_lhb=lhb, hr_factor_rhb=rhb)


def get_weather(park_name: str, live_fetcher=None) -> Weather:
    """Stub. Real version: OpenWeatherMap with stadium coords."""
    if live_fetcher:
        return live_fetcher(park_name)
    # neutral default
    return Weather(temp_f=75, wind_mph=5, wind_direction="none")
