"""
Coverage check: does every park on today's slate have entries in the three
lookup tables? Runs inside every pipeline run; gaps are logged to
logs/coverage_DATE.txt and surfaced in the Discord ping. The run still
proceeds — an unknown park degrades to neutral (factor 1.0, no weather) —
but you find out, with instructions, instead of discovering it weeks later.

All 30 current parks are filled, so gaps appear only when PropFinder uses a
new abbreviation, a park is renamed, or a team relocates.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class CoverageReport:
    unknown_teams: list[str] = field(default_factory=list)      # abbrev not in TEAM_PARK
    no_weather_meta: list[str] = field(default_factory=list)    # park not in STADIUM_META
    no_park_factor: list[str] = field(default_factory=list)     # park not in PARK_FACTORS

    @property
    def clean(self) -> bool:
        return not (self.unknown_teams or self.no_weather_meta or self.no_park_factor)

    def lines(self) -> list[str]:
        out = []
        for t in self.unknown_teams:
            out.append(f"UNKNOWN TEAM '{t}': add to TEAM_PARK in src/run_propfinder.py "
                       f"(\"{t}\": \"<Park Name>\"). Run used neutral park + no weather.")
        for p in self.no_weather_meta:
            out.append(f"NO STADIUM_META for '{p}': add lat/lon/cf_bearing/roof in "
                       f"src/live_weather.py. Run used no weather for this park.")
        for p in self.no_park_factor:
            out.append(f"NO PARK_FACTORS for '{p}': add (LHB, RHB) in src/park_weather.py. "
                       f"Run used factor 1.0.")
        return out or ["coverage OK — every park on the slate is in all three tables"]


def check(matchups: list[str], team_park: dict, stadium_meta: dict, park_factors: dict) -> CoverageReport:
    rep = CoverageReport()
    seen = set()
    for m in matchups:
        home = m.split("@")[-1].strip() if "@" in m else m.strip()
        if home in seen:
            continue
        seen.add(home)
        park = team_park.get(home)
        if park is None:
            rep.unknown_teams.append(home); continue
        if park not in stadium_meta:
            rep.no_weather_meta.append(park)
        if park not in park_factors:
            rep.no_park_factor.append(park)
    return rep
