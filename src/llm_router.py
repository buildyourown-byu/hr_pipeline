"""
Task-class model router with retry/backoff, fallback ladder, and daily budget.

- ROUTES maps a task class to (model, max_tokens, temperature). Temperature 0
  everywhere: this is a numbers pipeline. Haiku for anything schema-validated
  (the schema catches what a smaller model gets wrong); Sonnet for judgment;
  Opus almost never. Downgrade a route only after the golden set confirms parity.
- 429 -> exponential backoff (2 tries); 5xx -> fall one rung down the ladder.
- Budget: reserve BEFORE the call (raises BudgetExceeded), record AFTER.
  Callers catch BudgetExceeded and use their deterministic fallback.
- `client` is injectable so tests never touch the network.
"""
from __future__ import annotations
import time
from typing import Optional

from token_budget import TokenBudget, BudgetExceeded  # noqa: F401 (re-export)
from tracing import traceable

ROUTES = {
    "extract":   ("claude-haiku-4-5-20251001", 500, 0.0),
    "summarize": ("claude-haiku-4-5-20251001", 800, 0.0),
    "analyze":   ("claude-sonnet-4-6", 1500, 0.0),
    "reason":    ("claude-opus-4-6", 3000, 0.0),
}
FALLBACK = {"claude-opus-4-6": "claude-sonnet-4-6",
            "claude-sonnet-4-6": "claude-haiku-4-5-20251001"}

PRICE_PER_MTOK = {  # (input, output) USD per million tokens — VERIFY current pricing
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-opus-4-6": (15.00, 75.00),
}

_budget: Optional[TokenBudget] = None


def get_budget() -> TokenBudget:
    global _budget
    if _budget is None:
        _budget = TokenBudget()
    return _budget


def estimate_cost(model: str, in_tok: int, out_tok: int) -> float:
    pin, pout = PRICE_PER_MTOK.get(model, (0.0, 0.0))
    return in_tok / 1e6 * pin + out_tok / 1e6 * pout


def _default_client():
    from anthropic import Anthropic          # lazy: tests never import it
    return Anthropic()


def _status(exc: Exception) -> int:
    return getattr(exc, "status_code", 0) or 0


@traceable(name="llm_call", metadata={"component": "router"})
def call(task_class: str, system: str, user: str,
         client=None, budget: Optional[TokenBudget] = None,
         sleep=time.sleep) -> dict:
    model, max_tok, temp = ROUTES[task_class]
    budget = budget or get_budget()
    est_in = len(system + user) // 3               # rough input estimate
    budget.check(est_in + max_tok,
                 estimate_cost(model, est_in, max_tok))   # may raise BudgetExceeded
    client = client or _default_client()
    t0 = time.time()
    attempt = 0
    while True:
        try:
            r = client.messages.create(
                model=model, max_tokens=max_tok, temperature=temp,
                system=system, messages=[{"role": "user", "content": user}])
            in_tok, out_tok = r.usage.input_tokens, r.usage.output_tokens
            cost = estimate_cost(model, in_tok, out_tok)
            budget.record(in_tok, out_tok, cost)
            return {"text": r.content[0].text, "model": model,
                    "in_tokens": in_tok, "out_tokens": out_tok,
                    "cost_usd": cost, "latency_s": time.time() - t0,
                    "task_class": task_class}
        except Exception as e:
            code = _status(e)
            if code == 429 and attempt < 2:
                sleep(2 ** attempt); attempt += 1; continue
            if code >= 500 and model in FALLBACK:
                model = FALLBACK[model]; attempt = 0; continue
            raise
