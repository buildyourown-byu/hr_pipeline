"""
PropFinder matchup-CSV parser + DTP tier classifier.

Replaces three former pipeline inputs in one file:
  - market odds (ODDS column; 'N/A' -> batter is SKIPPED per policy)
  - hitter Statcast profile (EV, Barrel%, PullBrl%, HH%, Blast%, Bat Spd,
    FB%, LA SS%, Air%, PullAir%, LD%, GB%) -> tier classification
  - pitcher HR-allowed splits (vsLHB / vsRHB HR and BF -> HR per BF)

File layout (as exported by PropFinder):
  Matchup,BOS @ MIA
  Pitcher,Ranger Suarez
  Pitcher Team,BOS
  Opposing Team,MIA
  <blank>
  ,STATS,STRIKES,STATCAST
  SPLIT,IP,BF,...,HR,HR/9,...
  Season,...
  vsLHB,...
  vsRHB,...
  <blank>
  ,,,STATS,STRIKES,STATCAST
  BATTER,SAVE,ODDS,ZONE,PA,L5 PA/G,HR,NEAR HR,...
  <one row per batter, name suffixed with RHB/LHB/SHB>

Notes:
  - Pitcher throwing hand is NOT in the file; resolve via MLB Stats API
    (see resolve_pitcher_hand) or pass explicitly.
  - '-' and '' mean missing -> treated as None; a missing metric FAILS
    any tier threshold that needs it.
"""
from __future__ import annotations
import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

from schemas import Candidate
from tracing import traceable


# ------------------------------------------------------------------
# Value parsing
# ------------------------------------------------------------------

def _num(s: str) -> Optional[float]:
    """Parse PropFinder cell: '93.4', '13.1%', '+610', '-', '', 'N/A'."""
    if s is None:
        return None
    s = s.strip()
    if s in ("", "-", "—", "N/A", "NA"):
        return None
    s = s.replace("%", "").replace("+", "").replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def _odds(s: str) -> Optional[int]:
    """Parse ODDS cell keeping sign. 'N/A'/'-'/'' -> None (skip batter)."""
    if s is None:
        return None
    s = s.strip()
    if s in ("", "-", "—", "N/A", "NA"):
        return None
    neg = s.startswith("-")
    v = _num(s.lstrip("+-"))
    if v is None:
        return None
    return int(-v) if neg else int(v)


_HAND_SUFFIX = {"RHB": "R", "LHB": "L", "SHB": "S", "BHB": "S"}


def _split_name_hand(raw: str) -> tuple[str, str, Optional[int]]:
    """'2 Ben Rice LHB' -> ('Ben Rice', 'L', 2). Leading integer = confirmed
    lineup slot (present once lineups post); hand suffix RHB/LHB/SHB."""
    parts = raw.strip().split(" ")
    slot = None
    if parts and parts[0].isdigit():
        slot = int(parts[0]); parts = parts[1:]
    hand = "R"
    if parts and parts[-1].upper() in _HAND_SUFFIX:
        hand = _HAND_SUFFIX[parts[-1].upper()]; parts = parts[:-1]
    return " ".join(parts), hand, slot


# ------------------------------------------------------------------
# File parsing
# ------------------------------------------------------------------

@traceable(name="propfinder_parse")
def parse_file(path: str | Path) -> dict:
    rows = list(csv.reader(open(path, newline="", encoding="utf-8-sig")))

    meta: dict = {}
    pitcher_header: list[str] = []
    pitcher_splits: dict = {}
    batter_header: list[str] = []
    batters: list[dict] = []
    mode = "meta"

    for row in rows:
        cells = [c.strip() for c in row]
        if not any(cells):
            continue
        first = cells[0]

        if mode == "meta":
            if first in ("Matchup", "Pitcher", "Pitcher Team", "Opposing Team"):
                meta[first] = cells[1] if len(cells) > 1 else ""
                continue
            if first == "SPLIT":
                pitcher_header = cells
                mode = "pitcher"
                continue
            continue  # section banner rows like ',STATS,STRIKES,STATCAST'

        if mode == "pitcher":
            if first == "BATTER":
                batter_header = cells
                mode = "batters"
                continue
            if first in ("Season", "vsLHB", "vsRHB"):
                pitcher_splits[first] = dict(zip(pitcher_header, cells))
                continue
            continue

        if mode == "batters":
            if first == "BATTER":       # tolerate repeated header
                continue
            d = dict(zip(batter_header, cells))
            name, hand, slot = _split_name_hand(d.get("BATTER", ""))
            d["_name"], d["_bats"], d["_slot"] = name, hand, slot
            batters.append(d)

    if not meta.get("Pitcher") or not batter_header:
        raise ValueError(f"Unrecognized PropFinder layout: {path}")

    return {
        "matchup": meta.get("Matchup", ""),
        "pitcher_name": meta.get("Pitcher", ""),
        "pitcher_team": meta.get("Pitcher Team", ""),
        "opposing_team": meta.get("Opposing Team", ""),
        "pitcher_splits": pitcher_splits,
        "batters": batters,
    }


LEAGUE_HR_PER_BF = 0.030
PITCHER_REGRESSION_BF = 1300   # HR-allowed stabilizes very slowly


def regress_pitcher_rate(hr: float, bf: float,
                         league: float = LEAGUE_HR_PER_BF,
                         k: float = PITCHER_REGRESSION_BF) -> float:
    """Bayesian shrink of a pitcher HR/BF split toward league average.

    Weight = bf / (bf + k). A 125-BF split keeps only ~9% of its own
    signal; ~1300 BF earns half. Mirrors the batter-side regression in
    platoon.py but with the (much larger) pitcher stabilization constant.
    """
    if not bf:
        return league
    w = bf / (bf + k)
    return w * (hr / bf) + (1 - w) * league


def pitcher_hr_rates(pitcher_splits: dict) -> dict:
    """Regressed HR per batter faced, by batter side, from vsLHB/vsRHB rows."""
    out = {}
    for split, key in (("vsLHB", "hr_per_pa_vs_lhb"), ("vsRHB", "hr_per_pa_vs_rhb")):
        row = pitcher_splits.get(split, {})
        hr, bf = _num(row.get("HR", "")), _num(row.get("BF", ""))
        if hr is None or not bf:
            out[key] = LEAGUE_HR_PER_BF
        else:
            out[key] = regress_pitcher_rate(hr, bf)
    return out


# ------------------------------------------------------------------
# DTP tier classifier (user's exact profiles, priority order)
# ------------------------------------------------------------------

# (csv_column, op, threshold); op: 'ge' or 'le'
TIER_RULES: list[tuple[str, list[tuple[str, str, float]]]] = [
    ("INSANE", [
        ("EV", "ge", 92), ("BARREL%", "ge", 20), ("PULLBRL%", "ge", 10),
        ("HH%", "ge", 50), ("BLAST%", "ge", 20), ("BAT SPD", "ge", 75),
        ("FB%", "ge", 40),
    ]),
    ("ELITE", [
        ("EV", "ge", 91), ("BARREL%", "ge", 15), ("PULLBRL%", "ge", 7),
        ("HH%", "ge", 45), ("BLAST%", "ge", 15), ("BAT SPD", "ge", 72),
        ("LA SS%", "ge", 35),
    ]),
    ("FLY BALL", [
        ("EV", "ge", 90), ("BARREL%", "ge", 12), ("HH%", "ge", 45),
        ("AIR%", "ge", 45), ("FB%", "ge", 35), ("PULLAIR%", "ge", 20),
        ("GB%", "le", 40),
    ]),
    ("LINE DRIVE", [
        ("EV", "ge", 91), ("BARREL%", "ge", 12), ("HH%", "ge", 50),
        ("LD%", "ge", 28), ("LA SS%", "ge", 35), ("BLAST%", "ge", 15),
        ("GB%", "le", 35),
    ]),
]


def classify_tier(batter_row: dict) -> Optional[str]:
    """First tier (priority order) whose thresholds ALL pass; missing fails."""
    for tier, rules in TIER_RULES:
        ok = True
        for col, op, thresh in rules:
            v = _num(batter_row.get(col, ""))
            if v is None or (op == "ge" and v < thresh) or (op == "le" and v > thresh):
                ok = False
                break
        if ok:
            return tier
    return None


# ------------------------------------------------------------------
# Pitcher handedness (not in the CSV) — free MLB Stats API lookup
# ------------------------------------------------------------------

def resolve_pitcher_hand(name: str, http_getter=None) -> str:
    def default(url):
        with urllib.request.urlopen(url, timeout=15) as r:
            return json.loads(r.read().decode())
    getter = http_getter or default
    try:
        q = urllib.parse.quote(name)
        data = getter(f"https://statsapi.mlb.com/api/v1/people/search?names={q}")
        people = data.get("people", [])
        if people:
            return people[0].get("pitchHand", {}).get("code", "R")
    except Exception:
        pass
    return "R"   # safe default; logged upstream


# ------------------------------------------------------------------
# Candidate builder — output shape matches pipeline_v2.DTPCandidate
# ------------------------------------------------------------------

def build_candidates(parsed: dict, pitcher_throws: str,
                     park: str, default_starter_ip: float = 5.5
                     ) -> tuple[list[dict], list[str]]:
    """
    Returns (candidates, skipped_reasons).
    Skips: batters with N/A odds (per policy) and batters matching no tier.
    Uses the CSV's own L5 PA/G as expected-PA override, and the batter's
    overall season HR/PA as both split inputs (regressed downstream) —
    per-side batter splits aren't in this export; noted as a limitation.
    """
    rates = pitcher_hr_rates(parsed["pitcher_splits"])
    candidates, skipped = [], []
    for b in parsed["batters"]:
        name = b["_name"]
        odds = _odds(b.get("ODDS", ""))
        if odds is None:
            skipped.append(f"{name} (no odds posted — N/A)")
            continue
        tier = classify_tier(b)
        if tier is None:
            skipped.append(f"{name} (matches no tier profile)")
            continue
        pa = _num(b.get("PA", "")) or 0
        hr = _num(b.get("HR", "")) or 0
        l5 = _num(b.get("L5 PA/G", ""))
        cand = {
            "name": name,
            "dtp_tier": tier,
            "bats": b["_bats"],
            "raw_pa_vs_rhp": int(pa), "raw_hr_vs_rhp": int(hr),
            "raw_pa_vs_lhp": int(pa), "raw_hr_vs_lhp": int(hr),
            "batting_order_slot": b.get("_slot") or 5,
            "expected_pa_override": l5,        # honored by run script when present
            "opposing_pitcher_name": parsed["pitcher_name"],
            "opposing_pitcher_throws": pitcher_throws,
            "opposing_pitcher_hr_per_pa_vs_lhb": round(rates["hr_per_pa_vs_lhb"], 4),
            "opposing_pitcher_hr_per_pa_vs_rhb": round(rates["hr_per_pa_vs_rhb"], 4),
            "opposing_starter_avg_ip": default_starter_ip,
            "park": park,
            "team": parsed["opposing_team"],
            "market_odds": odds,
        }
        Candidate.model_validate(cand)      # boundary check; raises on implausible values
        candidates.append(cand)
    return candidates, skipped
