"""
One command to answer "is it running and is it healthy?":  python src/status.py

Reads only local state — no network — and prints:
  cron installed?   (crontab -l contains run_propfinder)
  last run          (newest logs/propfinder_*.txt: when, candidates, bets)
  last cron output  (tail of logs/cron.log)
  budget today      (cache/token_budget.json snapshot)
  coverage gaps     (newest logs/coverage_*.txt)
"""
from __future__ import annotations
import glob, os, subprocess, sys, time
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))


def _newest(pattern: str):
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def cron_installed() -> bool:
    try:
        out = subprocess.run(["crontab", "-l"], capture_output=True, text=True, timeout=5).stdout
        return "run_propfinder" in out
    except Exception:
        return False


def main() -> None:
    print(f"hr_pipeline status — {datetime.now():%Y-%m-%d %H:%M}")
    print(f"  cron installed:   {'yes' if cron_installed() else 'NO — see DEPLOYMENT_GUIDE §5'}")

    log = _newest("logs/propfinder_*.txt")
    if log:
        age_h = (time.time() - os.path.getmtime(log)) / 3600
        rows = [l for l in open(log) if l.strip() and not l.startswith("#")]
        bets = sum(1 for l in rows if l.rstrip().endswith(",BET"))
        flag = "" if age_h < 26 else "   <-- STALE: no run in >26h"
        print(f"  last run:         {os.path.basename(log)} ({age_h:.1f}h ago) — "
              f"{len(rows)} projections, {bets} BET{flag}")
    else:
        print("  last run:         none yet (logs/propfinder_*.txt absent)")

    if os.path.exists("logs/cron.log"):
        tail = open("logs/cron.log").read().splitlines()[-3:]
        print("  cron.log tail:    " + (" | ".join(t.strip() for t in tail) or "(empty)"))
    else:
        print("  cron.log:         absent (cron has never fired, or runs were manual)")

    try:
        from token_budget import TokenBudget
        s = TokenBudget().snapshot()
        print(f"  budget today:     {s['tokens_used']:,}/{s['token_limit']:,} tok "
              f"(${s['cost_used_usd']:.2f}/${s['cost_limit_usd']:.2f}), "
              f"{s['rejected_calls']} rejected")
    except Exception as e:
        print(f"  budget:           unavailable ({e})")

    cov = _newest("logs/coverage_*.txt")
    if cov:
        body = open(cov).read().strip().splitlines()
        gaps = [l for l in body if not l.startswith("coverage OK")]
        print(f"  coverage:         {'OK' if not gaps else str(len(gaps)) + ' gap(s) — see ' + cov}")


if __name__ == "__main__":
    main()
