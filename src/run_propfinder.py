"""
Run the HR pipeline from PropFinder matchup CSV exports.

Usage:
    python src/run_propfinder.py data/propfinder/*.csv
    python src/run_propfinder.py                # today's folder: data/propfinder/YYYY-MM-DD/

Per-file: parse -> resolve pitcher hand (MLB API, cached-in-memory) ->
tier-classify batters -> build candidates (skip N/A odds, skip no-tier) ->
map matchup to park -> run_v2 with live weather -> combined ranked report.
"""
from __future__ import annotations
import glob
import sys, os
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))

from propfinder_csv import parse_file, build_candidates, resolve_pitcher_hand
from pipeline_v2 import run_v2
from live_weather import get_live_weather

# Home-team abbreviation/name fragment -> park (extend as you meet new teams)
TEAM_PARK = {
    "ARI": "Chase Field", "ATH": "Sutter Health Park", "ATL": "Truist Park",
    "BAL": "Camden Yards", "BOS": "Fenway Park", "CHC": "Wrigley Field",
    "CIN": "Great American Ball Park", "CLE": "Progressive Field",
    "COL": "Coors Field", "CWS": "Rate Field", "DET": "Comerica Park",
    "HOU": "Daikin Park", "KC": "Kauffman Stadium", "LAA": "Angel Stadium",
    "LAD": "Dodger Stadium", "MIA": "loanDepot park", "MIL": "American Family Field",
    "MIN": "Target Field", "NYM": "Citi Field", "NYY": "Yankee Stadium",
    "PHI": "Citizens Bank Park", "PIT": "PNC Park", "SD": "Petco Park",
    "SEA": "T-Mobile Park", "SF": "Oracle Park", "STL": "Busch Stadium",
    "TB": "Steinbrenner Field", "TEX": "Globe Life Field",
    "TOR": "Rogers Centre", "WSH": "Nationals Park",
}


def park_for_matchup(matchup: str) -> str:
    """'BOS @ MIA' -> home is MIA -> its park. Unknown -> 'Unknown' (neutral)."""
    if "@" in matchup:
        home = matchup.split("@")[-1].strip()
        return TEAM_PARK.get(home, home)
    return "Unknown"


def main(paths: list[str]) -> None:
    import time as _time
    t0 = _time.time()
    success = False
    stats = {"candidates": 0, "projections": 0, "bets": 0, "skips": {},
             "projection_rows": [], "n_games": 0}
    try:
        _main(paths, stats)
        success = True
    finally:
        try:
            from metrics import record_run, record_budget, push
            from llm_router import get_budget
            record_run(stats["candidates"], stats["projections"], stats["bets"],
                       stats["skips"], _time.time() - t0, success)
            record_budget(get_budget().snapshot())
            push()                       # best-effort; no gateway configured = no-op
        except Exception as e:           # metrics must never mask the real outcome
            print(f"[metrics] skipped: {e}")
        try:
            from notify import build_message, send
            msg = build_message(datetime.now().strftime("%Y-%m-%d"), stats["projection_rows"],
                                stats["skips"], _time.time() - t0, success, stats["n_games"],
                                stats.get("coverage_gaps"))
            if send(msg):
                print("[notify] Discord ping sent")
        except Exception as e:
            print(f"[notify] skipped: {e}")


def _main(paths: list[str], stats: dict) -> None:
    if not paths:
        folder = os.path.join("data", "propfinder", datetime.now().strftime("%Y-%m-%d"))
        paths = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not paths:
        print("No PropFinder CSVs found. Pass paths or fill data/propfinder/YYYY-MM-DD/")
        return

    all_candidates, all_skips = [], []
    matchups_seen: list[str] = []
    hand_cache: dict[str, str] = {}
    for p in paths:
        parsed = parse_file(p)
        sp = parsed["pitcher_name"]
        if sp not in hand_cache:
            hand_cache[sp] = resolve_pitcher_hand(sp)
        park = park_for_matchup(parsed["matchup"])
        matchups_seen.append(parsed["matchup"])
        cands, skips = build_candidates(parsed, hand_cache[sp], park)
        all_candidates.extend(cands)
        all_skips.extend(f"[{parsed['matchup']}] {s}" for s in skips)
        print(f"{parsed['matchup']}: {len(cands)} candidates, {len(skips)} skipped "
              f"({sp}, throws {hand_cache[sp]})")

    stats["candidates"] = len(all_candidates)
    stats["n_games"] = len(paths)

    # --- coverage check: every park on the slate in all three tables? ---
    from coverage import check as _cov_check
    from live_weather import STADIUM_META
    from park_weather import PARK_FACTORS
    cov = _cov_check(matchups_seen, TEAM_PARK, STADIUM_META, PARK_FACTORS)
    os.makedirs("logs", exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d")
    with open(os.path.join("logs", f"coverage_{stamp}.txt"), "w") as f:
        f.write("\n".join(cov.lines()) + "\n")
    stats["coverage_gaps"] = [] if cov.clean else cov.lines()
    if not cov.clean:
        print("\nCOVERAGE GAPS (run continued with neutral values):")
        for l in cov.lines():
            print("  !", l)
    for s in all_skips:
        key = "no_odds" if "no odds" in s else "no_tier" if "no tier" in s else "other"
        stats["skips"][key] = stats["skips"].get(key, 0) + 1
    if all_skips:
        print("\nSkipped:")
        for s in all_skips:
            print("  -", s)
    if not all_candidates:
        print("\nNo qualifying candidates today.")
        _write_log(stamp, [], all_skips)
        return

    result = run_v2(all_candidates, weather_fetcher=get_live_weather)

    # Recompute per-game probability with (a) the CSV's L5 PA/G when present
    # and (b) the starter/bullpen PA split, then refresh edge + fair prob.
    from hr_model import (edge_vs_market, split_expected_pa, p_hr_game_split,
                          market_fair_prob, LEAGUE_BULLPEN_HR_PER_PA)
    for proj in result["projections"]:
        cand = next((c for c in all_candidates if c["name"] == proj["hitter"]), None)
        if cand is None:
            continue
        pa = cand.get("expected_pa_override") or proj["expected_pa"]
        starter_ip = cand.get("opposing_starter_avg_ip", 5.5)
        per_pa_starter = proj["adjusted_per_pa"] * proj["dtp_tier_multiplier"]
        pa_s, pa_p = split_expected_pa(pa, starter_ip)
        p = p_hr_game_split(per_pa_starter, LEAGUE_BULLPEN_HR_PER_PA, pa_s, pa_p)
        p *= proj["news_multiplier"]
        proj["expected_pa"] = round(pa, 2)
        proj["pa_vs_starter"] = round(pa_s, 2)
        proj["pa_vs_bullpen"] = round(pa_p, 2)
        proj["p_home_run_final"] = round(p, 4)
        if proj["market_odds"] is not None:
            ev = edge_vs_market(p, proj["market_odds"])
            proj["edge_pct_points"] = ev["edge_pct_points"]
            proj["recommendation"] = ev["bet_recommendation"]
            proj["market_fair_prob"] = round(market_fair_prob(proj["market_odds"]), 4)
    result["projections"].sort(key=lambda r: r["p_home_run_final"], reverse=True)
    stats["projections"] = len(result["projections"])
    stats["projection_rows"] = result["projections"]
    stats["bets"] = sum(1 for p in result["projections"] if p["recommendation"] == "BET")

    print(f"\n{'Hitter':<24} {'Tier':<11} {'PA':>4} {'HR%':>6} {'Fair%':>6} {'Odds':>7} {'Edge':>6}  Rec")
    print("-" * 80)
    for r in result["projections"]:
        fair = r.get("market_fair_prob")
        fair_s = f"{fair*100:5.1f}%" if fair is not None else "     -"
        print(f"{r['hitter']:<24} {r['dtp_tier']:<11} {r['expected_pa']:>4.1f} "
              f"{r['p_home_run_final']*100:5.1f}% {fair_s} {r['market_odds']:>+7d} "
              f"{r['edge_pct_points']:>+5.1f}  {r['recommendation']}")

    from schemas import RunReport, Projection
    RunReport(                                   # output-boundary check
        date=datetime.now().strftime("%Y-%m-%d"),
        candidates=len(all_candidates),
        projections=[Projection(hitter=p["hitter"], dtp_tier=p["dtp_tier"],
                                p_home_run_final=p["p_home_run_final"],
                                market_odds=p["market_odds"],
                                edge_pct_points=p["edge_pct_points"],
                                recommendation=p["recommendation"])
                     for p in result["projections"]],
        skipped=all_skips,
        bets=sum(1 for p in result["projections"] if p["recommendation"] == "BET"),
    )

    _write_log(stamp, result["projections"], all_skips)


def _write_log(stamp: str, projections: list[dict], skips: list[str]) -> None:
    """One CSV-ish file per day: header, projection rows, then '# skipped' lines.
    Written on EVERY run (even zero candidates) so absence of the file means
    the run never happened — a health signal, not an ambiguity."""
    os.makedirs("logs", exist_ok=True)
    path = os.path.join("logs", f"propfinder_{stamp}.txt")
    with open(path, "w") as f:
        f.write("# hitter,tier,expected_pa,model_prob,fair_prob,odds,edge,rec\n")
        for r in projections:
            f.write(f"{r['hitter']},{r['dtp_tier']},{r['expected_pa']},"
                    f"{r['p_home_run_final']},{r.get('market_fair_prob', '')},"
                    f"{r['market_odds']},{r['edge_pct_points']},{r['recommendation']}\n")
        f.write(f"# projections={len(projections)} skipped={len(skips)}\n")
        for s in skips:
            f.write(f"# skipped: {s}\n")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
