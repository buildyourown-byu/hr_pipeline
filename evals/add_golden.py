"""
Append a graded-night "outcome" golden case from a real export, so the eval
set grows with real use. Run it the morning after, once you know the result.

  python evals/add_golden.py --csv data/propfinder/2026-08-24/hr-matchups-BOS-at-MIA-Ranger-Suarez-2026-08-24.csv \\
      --hand L --note "GRADED: 0 recommendations, 0 HR hit. Correct."

It copies the CSV into golden/fixtures/, computes the candidate/skip counts
the pipeline produced, and writes one JSONL line. From then on, any code
change that would alter that night's decisions fails `run_evals.py --strict`.
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from propfinder_csv import parse_file, build_candidates      # noqa: E402
from run_propfinder import park_for_matchup                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--hand", required=True, choices=["R", "L"], help="opposing pitcher throws")
    ap.add_argument("--note", required=True, help="what happened, e.g. 'GRADED: 0 bets, 0 HR'")
    ap.add_argument("--golden", default=str(ROOT / "golden" / "golden.jsonl"))
    a = ap.parse_args()

    src = Path(a.csv)
    fixtures = ROOT / "golden" / "fixtures"; fixtures.mkdir(parents=True, exist_ok=True)
    dest = fixtures / src.name
    shutil.copy(src, dest)

    parsed = parse_file(dest)
    park = park_for_matchup(parsed["matchup"])
    cands, skipped = build_candidates(parsed, a.hand, park)
    case = {"kind": "outcome",
            "inputs": {"fixture": str(dest.relative_to(ROOT)), "pitcher_hand": a.hand, "park": park},
            "expected": {"candidates": len(cands), "skipped": len(skipped)},
            "note": f"{parsed['matchup']} vs {parsed['pitcher_name']} — {a.note}"}
    with open(a.golden, "a") as f:
        f.write(json.dumps(case) + "\n")
    print(f"added outcome golden: {parsed['matchup']} — {len(cands)} candidates, "
          f"{len(skipped)} skipped. Fixture saved to {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
