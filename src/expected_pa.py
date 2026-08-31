"""
Expected plate appearances per hitter, per game.

A team averages ~38 PA/game. Distribution across the batting order looks
roughly like:
  slot 1: 4.65 PA    slot 5: 4.20
  slot 2: 4.55       slot 6: 4.10
  slot 3: 4.45       slot 7: 4.00
  slot 4: 4.30       slot 8: 3.90
                     slot 9: 3.75

Adjustments:
  - Starter length: if opposing starter goes 4 innings (bullpen game), lineup
    turns over ~1 more time on average → +0.3-0.5 PA per hitter.
  - Park run environment: hitter-friendly parks (Coors, Cincinnati) push team
    PA up. Coors averages 40+ PA/team; Oracle ~36.
  - Blowouts and pinch hits: minor effects, ignored here.
"""
from __future__ import annotations
from dataclasses import dataclass

BASE_PA_BY_SLOT = {
    1: 4.65, 2: 4.55, 3: 4.45, 4: 4.30,
    5: 4.20, 6: 4.10, 7: 4.00, 8: 3.90, 9: 3.75,
}

PARK_PA_MULT = {
    "Coors Field": 1.06,
    "Great American Ball Park": 1.03,
    "Fenway Park": 1.02,
    "Citizens Bank Park": 1.02,
    "Yankee Stadium": 1.02,
    "Oracle Park": 0.96,
    "Petco Park": 0.97,
    "T-Mobile Park": 0.97,
    "Tropicana Field": 0.98,
}


@dataclass
class StartContext:
    starter_avg_innings: float   # opposing SP's typical outing length
    park: str
    team_pace: str = "normal"    # "fast", "normal", "slow" (affects total PAs)


def starter_length_adjustment(starter_ip: float) -> float:
    """
    If the opposing starter goes 6 IP, that's normal.
    If they go 4 IP, hitters see more PAs (extra bullpen exposure = lineup turns over).
    If they go 7+ IP, hitters see fewer PAs.
    """
    if starter_ip <= 4.0:
        return 0.45
    if starter_ip <= 5.0:
        return 0.20
    if starter_ip <= 6.0:
        return 0.00
    if starter_ip <= 7.0:
        return -0.15
    return -0.30


def expected_pa(batting_order_slot: int, ctx: StartContext) -> float:
    """
    Combine base PA/slot + starter length + park adjustments.
    Clamped to a reasonable [2.8, 5.8] range.
    """
    slot = max(1, min(9, batting_order_slot))
    base = BASE_PA_BY_SLOT[slot]
    length_adj = starter_length_adjustment(ctx.starter_avg_innings)
    park_mult = PARK_PA_MULT.get(ctx.park, 1.0)
    pa = (base + length_adj) * park_mult
    return max(2.8, min(5.8, pa))
