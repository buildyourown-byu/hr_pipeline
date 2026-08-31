"""
Golden-set eval runner — the judgment gate (pytest is the code gate).

Usage: python evals/run_evals.py [--strict] [--path golden/golden.jsonl]
Exit 1 on any failure when --strict. Each JSONL line has a "kind":
  tier         classify_tier(inputs) == expected
  projection   hand/derived probability within tol
  parser       parse_file(fixture) properties
  outcome      full candidate build on a graded real date: expected bet count
  faithfulness every numeral in `summary` must appear in `report`
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from propfinder_csv import classify_tier, parse_file, build_candidates      # noqa: E402
from hr_model import split_expected_pa, p_hr_game_split, LEAGUE_BULLPEN_HR_PER_PA  # noqa: E402

NUM = re.compile(r"\d+(?:\.\d+)?")


def _tier(c):    return classify_tier(c["inputs"]) == c["expected"]

def _projection(c):
    i, e = c["inputs"], c["expected"]
    per_pa = i["hitter_rate"] * i["pitcher_rate"] / 0.030 * i["park"] * i["weather"] * i["tier_mult"]
    pa_s, pa_p = split_expected_pa(i["pa"], i["starter_ip"])
    p = p_hr_game_split(per_pa, LEAGUE_BULLPEN_HR_PER_PA, pa_s, pa_p)
    return abs(p - e["p_hr"]) <= e["tol"]

def _parser(c):
    parsed = parse_file(ROOT / c["inputs"]["fixture"])
    e = c["expected"]
    ok = parsed["pitcher_name"] == e["pitcher_name"] and len(parsed["batters"]) == e["n_batters"]
    names = {b["_name"] for b in parsed["batters"]}
    return ok and all(n in names for n in e.get("contains", []))

def _outcome(c):
    parsed = parse_file(ROOT / c["inputs"]["fixture"])
    cands, skipped = build_candidates(parsed, c["inputs"]["pitcher_hand"], c["inputs"]["park"])
    e = c["expected"]
    return len(cands) == e["candidates"] and len(skipped) == e["skipped"]

def _faithfulness(c):
    report_nums = set(NUM.findall(c["inputs"]["report"]))
    summary_nums = set(NUM.findall(c["inputs"]["summary"]))
    leaked = summary_nums - report_nums
    return (len(leaked) == 0) == c["expected"]["faithful"]

DISPATCH = {"tier": _tier, "projection": _projection, "parser": _parser,
            "outcome": _outcome, "faithfulness": _faithfulness}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--path", default=str(ROOT / "golden" / "golden.jsonl"))
    a = ap.parse_args()
    cases = [json.loads(l) for l in open(a.path) if l.strip()]
    results, failures = {}, []
    for n, c in enumerate(cases, 1):
        kind = c["kind"]
        try:
            ok = DISPATCH[kind](c)
        except Exception as ex:
            ok = False; c["_err"] = repr(ex)
        results.setdefault(kind, [0, 0]); results[kind][1] += 1
        if ok: results[kind][0] += 1
        else:  failures.append((n, kind, c.get("note", ""), c.get("_err", "")))
    for kind, (p, t) in results.items():
        print(f"{kind:<13} {p:>3}/{t}")
    total_p = sum(p for p, _ in results.values()); total = sum(t for _, t in results.values())
    print(f"{'TOTAL':<13} {total_p:>3}/{total}")
    for n, kind, note, err in failures:
        print(f"  FAIL #{n} [{kind}] {note} {err}")
    if a.strict and failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
