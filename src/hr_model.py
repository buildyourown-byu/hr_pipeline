"""
Home Run Projection Model
--------------------------
Log5 combination + park + weather adjustments.
"""
from dataclasses import dataclass
from typing import Literal

LEAGUE_HR_PER_PA = 0.030


@dataclass
class Hitter:
    name: str
    hr_per_pa_overall: float
    hr_per_pa_vs_rhp: float
    hr_per_pa_vs_lhp: float
    bats: Literal["L", "R", "S"]


@dataclass
class Pitcher:
    name: str
    hr_per_pa_overall: float
    hr_per_pa_vs_lhb: float
    hr_per_pa_vs_rhb: float
    throws: Literal["L", "R"]


@dataclass
class Park:
    name: str
    hr_factor_lhb: float
    hr_factor_rhb: float


@dataclass
class Weather:
    temp_f: float
    wind_mph: float
    wind_direction: Literal["out", "in", "cross", "none"]


def effective_hitter_side(hitter: Hitter, pitcher: Pitcher) -> str:
    if hitter.bats == "S":
        return "L" if pitcher.throws == "R" else "R"
    return hitter.bats


def matchup_rates(hitter: Hitter, pitcher: Pitcher) -> tuple[float, float]:
    side = effective_hitter_side(hitter, pitcher)
    hitter_rate = hitter.hr_per_pa_vs_rhp if pitcher.throws == "R" else hitter.hr_per_pa_vs_lhp
    pitcher_rate = pitcher.hr_per_pa_vs_lhb if side == "L" else pitcher.hr_per_pa_vs_rhb
    return hitter_rate, pitcher_rate


def log5_combine(hitter_rate: float, pitcher_rate: float,
                 league_rate: float = LEAGUE_HR_PER_PA) -> float:
    num = (hitter_rate * pitcher_rate) / league_rate
    denom = num + (1 - hitter_rate) * (1 - pitcher_rate) / (1 - league_rate)
    return num / denom


def park_multiplier(park: Park, hitter_side: str) -> float:
    return park.hr_factor_lhb if hitter_side == "L" else park.hr_factor_rhb


def weather_multiplier(weather: Weather) -> float:
    temp_adj = 1 + 0.0025 * (weather.temp_f - 70)
    if weather.wind_direction == "out":
        wind_adj = 1 + 0.010 * weather.wind_mph
    elif weather.wind_direction == "in":
        wind_adj = 1 - 0.010 * weather.wind_mph
    elif weather.wind_direction == "cross":
        wind_adj = 1 + 0.005 * weather.wind_mph
    else:
        wind_adj = 1.0
    raw = temp_adj * wind_adj
    return max(0.90, min(raw, 1.10))


WEATHER_CLAMP = (0.90, 1.10)
ENV_PRODUCT_CAP = 1.35


def environment_multiplier(park_adj: float, weather_adj: float) -> float:
    """Park x weather with a sanity cap. Weather is heuristic (clamped
    0.90-1.10 in weather_multiplier); park factors are empirical and left
    alone, but the combined product is capped at 1.35 so stacked
    conditions (e.g. Coors + heat + gale) can't produce fantasy rates."""
    return min(park_adj * weather_adj, ENV_PRODUCT_CAP)


def project_hr(hitter: Hitter, pitcher: Pitcher, park: Park,
               weather: Weather, expected_pa: float = 4.2) -> dict:
    h_rate, p_rate = matchup_rates(hitter, pitcher)
    base = log5_combine(h_rate, p_rate)
    side = effective_hitter_side(hitter, pitcher)
    park_adj = park_multiplier(park, side)
    weather_adj = weather_multiplier(weather)
    env = environment_multiplier(park_adj, weather_adj)
    adjusted_per_pa = min(base * env, 0.25)
    p = 1 - (1 - adjusted_per_pa) ** expected_pa
    fair_odds = -100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p
    return {
        "hitter": hitter.name,
        "pitcher": pitcher.name,
        "park": park.name,
        "matchup_side": side,
        "base_per_pa": round(base, 4),
        "park_multiplier": round(park_adj, 3),
        "weather_multiplier": round(weather_adj, 3),
        "adjusted_per_pa": round(adjusted_per_pa, 4),
        "expected_pa": expected_pa,
        "p_home_run": round(p, 4),
        "fair_american_odds": round(fair_odds),
    }


def edge_vs_market(model_prob: float, market_american_odds: int) -> dict:
    if market_american_odds > 0:
        implied = 100 / (market_american_odds + 100)
    else:
        implied = -market_american_odds / (-market_american_odds + 100)
    edge = model_prob - implied
    return {
        "market_odds": market_american_odds,
        "market_implied_prob": round(implied, 4),
        "model_prob": round(model_prob, 4),
        "edge_pct_points": round(edge * 100, 2),
        "bet_recommendation": "BET" if edge > 0.03 else "PASS",
    }


LEAGUE_BULLPEN_HR_PER_PA = 0.031
PITCHER_REGRESSION_BF = 1300


def split_expected_pa(expected_pa: float, starter_avg_ip: float) -> tuple[float, float]:
    """Allocate a hitter's expected PAs between starter and bullpen.

    Starter share = fraction of the game's 9 innings he typically covers.
    E.g. 4.4 PA vs a 5.5-IP starter -> ~2.7 vs starter, ~1.7 vs pen.
    """
    share = max(0.0, min(starter_avg_ip / 9.0, 1.0))
    pa_starter = expected_pa * share
    return pa_starter, expected_pa - pa_starter


def p_hr_game_split(rate_vs_starter: float, rate_vs_bullpen: float,
                    pa_starter: float, pa_bullpen: float) -> float:
    """P(>=1 HR) when PAs are split between starter and bullpen rates."""
    p_none = ((1 - min(rate_vs_starter, 0.30)) ** pa_starter
              * (1 - min(rate_vs_bullpen, 0.30)) ** pa_bullpen)
    return min(1 - p_none, 0.99)


def market_fair_prob(market_american_odds: int, vig_haircut: float = 0.04) -> float:
    """Approximate the market's vig-free opinion from one side of the line.

    The vigged implied probability is the BREAKEVEN (the bet gate compares
    against it, unchanged). This devigged figure is informational: whether
    the model disagrees with consensus or merely with the bookmaker margin.
    Proper devigging needs both sides of the market; single-sided we apply
    a flat proportional haircut (default 4%).
    """
    if market_american_odds > 0:
        implied = 100 / (market_american_odds + 100)
    else:
        implied = -market_american_odds / (-market_american_odds + 100)
    return implied * (1 - vig_haircut)
