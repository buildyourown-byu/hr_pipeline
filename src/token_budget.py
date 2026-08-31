"""
Daily LLM token + cost budget enforcement.

Design:
- Hard daily caps (tokens AND estimated USD), env-overridable:
    LLM_DAILY_TOKEN_LIMIT   (default 200,000)
    LLM_DAILY_COST_LIMIT    (default $2.00)
- State persists to a small JSON file keyed by date; a new day resets it.
- check(est) BEFORE a call raises BudgetExceeded when the reservation
  would cross either cap; record(in,out,cost) AFTER a call accumulates.
- Policy on exhaustion: callers catch BudgetExceeded and route to their
  deterministic fallback (e.g. programmatic summary). The pipeline never
  crashes on budget — it degrades to LLM-free output, loudly logged.
"""
from __future__ import annotations
import json
import os
from datetime import date
from pathlib import Path
from typing import Callable, Optional


class BudgetExceeded(RuntimeError):
    """Raised when a reservation would cross the daily token or cost cap."""


class TokenBudget:
    def __init__(self,
                 daily_token_limit: Optional[int] = None,
                 daily_cost_limit_usd: Optional[float] = None,
                 state_path: str | Path = "cache/token_budget.json",
                 today: Callable[[], str] = lambda: date.today().isoformat()):
        self.token_limit = daily_token_limit if daily_token_limit is not None \
            else int(os.environ.get("LLM_DAILY_TOKEN_LIMIT", 200_000))
        self.cost_limit = daily_cost_limit_usd if daily_cost_limit_usd is not None \
            else float(os.environ.get("LLM_DAILY_COST_LIMIT", 2.00))
        self.state_path = Path(state_path)
        self._today = today
        self._state = self._load()

    # ---------- persistence ----------
    def _load(self) -> dict:
        if self.state_path.exists():
            try:
                s = json.loads(self.state_path.read_text())
                if s.get("date") == self._today():
                    return s
            except (json.JSONDecodeError, OSError):
                pass
        return {"date": self._today(), "tokens": 0, "cost_usd": 0.0,
                "rejected_calls": 0}

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self._state))

    def _roll_day(self) -> None:
        if self._state["date"] != self._today():
            self._state = {"date": self._today(), "tokens": 0, "cost_usd": 0.0,
                           "rejected_calls": 0}

    # ---------- public API ----------
    def check(self, est_tokens: int, est_cost_usd: float = 0.0) -> None:
        """Call BEFORE an LLM request. Raises BudgetExceeded if the
        reservation would cross either daily cap."""
        self._roll_day()
        if self._state["tokens"] + est_tokens > self.token_limit or \
           self._state["cost_usd"] + est_cost_usd > self.cost_limit:
            self._state["rejected_calls"] += 1
            self._save()
            raise BudgetExceeded(
                f"daily budget: {self._state['tokens']}/{self.token_limit} tok, "
                f"${self._state['cost_usd']:.2f}/${self.cost_limit:.2f}")

    def record(self, in_tokens: int, out_tokens: int, cost_usd: float) -> None:
        """Call AFTER a successful LLM request with actual usage."""
        self._roll_day()
        self._state["tokens"] += in_tokens + out_tokens
        self._state["cost_usd"] += cost_usd
        self._save()

    # ---------- introspection (feeds Prometheus gauges) ----------
    def snapshot(self) -> dict:
        self._roll_day()
        return {
            "date": self._state["date"],
            "tokens_used": self._state["tokens"],
            "token_limit": self.token_limit,
            "cost_used_usd": round(self._state["cost_usd"], 4),
            "cost_limit_usd": self.cost_limit,
            "utilization": (self._state["tokens"] / self.token_limit
                            if self.token_limit else 0.0),
            "rejected_calls": self._state["rejected_calls"],
        }
