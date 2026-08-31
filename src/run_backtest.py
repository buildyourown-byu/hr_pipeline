"""
CLI: python -m run_backtest --start 2024-06-01 --end 2024-06-30 --season 2024
"""
import argparse
from datetime import datetime, timedelta
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from backtest import run_backtest, save_results


def date_range(start: str, end: str) -> list[str]:
    d0 = datetime.fromisoformat(start)
    d1 = datetime.fromisoformat(end)
    out = []
    while d0 <= d1:
        out.append(d0.strftime("%Y-%m-%d"))
        d0 += timedelta(days=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD")
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--out", default="backtest_results")
    ap.add_argument("--stake", type=float, default=10.0)
    args = ap.parse_args()

    dates = date_range(args.start, args.end)
    print(f"Backtesting {len(dates)} dates ({args.start} → {args.end})...")
    result = run_backtest(dates=dates, season=args.season, verbose=True,
                          stake_per_bet=args.stake)
    save_results(result, out_dir=args.out)

    import json
    print("\n=== SUMMARY ===")
    print(json.dumps(result["summary"], indent=2))
    print(f"\nWrote {args.out}/predictions.csv, calibration.csv, summary.json")


if __name__ == "__main__":
    main()
