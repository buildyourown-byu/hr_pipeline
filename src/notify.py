"""
Discord webhook notification — the phone-facing surface of the pipeline.

- DISCORD_WEBHOOK_URL unset -> no-op (returns False). Never a crash.
- Message = decisions first (BET rows), then a one-line health summary.
- `poster` is injectable so tests never touch the network.
"""
from __future__ import annotations
import json
import os
import urllib.request
from typing import Callable, Optional


def build_message(date: str, projections: list[dict], skips: dict[str, int],
                  duration_s: float, success: bool, n_games: int,
                  coverage_gaps: list[str] | None = None) -> str:
    if not success:
        return f"**HR Pipeline {date} — RUN FAILED** after {duration_s:.0f}s. Check logs/cron.log."
    bets = [p for p in projections if p.get("recommendation") == "BET"]
    head = (f"**HR Pipeline {date}** — {n_games} game(s), "
            f"{len(projections)} projection(s), **{len(bets)} play(s)**")
    lines = [head]
    for p in bets[:8]:
        implied = 100 / (p["market_odds"] + 100) if p["market_odds"] > 0 \
            else -p["market_odds"] / (-p["market_odds"] + 100)
        lines.append(f"• **BET** {p['hitter']} {p['market_odds']:+d} · "
                     f"model {p['p_home_run_final']*100:.1f}% vs {implied*100:.1f}% "
                     f"({p['edge_pct_points']:+.1f})")
    if not bets and projections:
        top = max(projections, key=lambda p: p["p_home_run_final"])
        lines.append(f"• No plays. Top model name: {top['hitter']} "
                     f"{top['p_home_run_final']*100:.1f}% at {top['market_odds']:+d} "
                     f"({top['edge_pct_points']:+.1f})")
    if not projections:
        lines.append("• No qualifying candidates on this slate.")
    skip_txt = " · ".join(f"{n} {k.replace('_', ' ')}" for k, n in skips.items()) or "0 skipped"
    lines.append(f"_{skip_txt} · run {duration_s:.0f}s · all nodes ok_")
    if coverage_gaps:
        lines.append(f"⚠ {len(coverage_gaps)} coverage gap(s) — see logs/coverage_{date}.txt")
    return "\n".join(lines)


def _default_poster(url: str, payload: dict) -> None:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "hr-pipeline/1.0"})
    with urllib.request.urlopen(req, timeout=10) as r:
        r.read()


def send(message: str, url: Optional[str] = None,
         poster: Callable[[str, dict], None] = _default_poster) -> bool:
    url = url or os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        return False
    try:
        poster(url, {"content": message[:1900]})    # Discord hard limit 2000 chars
        return True
    except Exception as e:                            # never break the pipeline on notify
        print(f"[notify] Discord post failed: {e}")
        return False
