import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest
from llm_router import call, ROUTES, FALLBACK, BudgetExceeded
from token_budget import TokenBudget


class _Usage:
    def __init__(self, i, o): self.input_tokens, self.output_tokens = i, o
class _Block:
    def __init__(self, t): self.text = t
class _Resp:
    def __init__(self, text, i=100, o=50):
        self.content, self.usage = [_Block(text)], _Usage(i, o)
class _Err(Exception):
    def __init__(self, code): super().__init__(f"http {code}"); self.status_code = code


class StubClient:
    """Scripted responses: list of _Resp or _Err, consumed in order."""
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.messages = self
    def create(self, **kw):
        self.calls.append(kw)
        nxt = self.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _budget(tmp_path, tokens=10_000_000, cost=100.0):
    return TokenBudget(daily_token_limit=tokens, daily_cost_limit_usd=cost,
                       state_path=tmp_path / "b.json")


def test_route_table_honored(tmp_path):
    c = StubClient([_Resp("ok")])
    r = call("extract", "sys", "usr", client=c, budget=_budget(tmp_path))
    assert c.calls[0]["model"] == ROUTES["extract"][0]
    assert c.calls[0]["temperature"] == 0.0
    assert r["text"] == "ok" and r["in_tokens"] == 100 and r["out_tokens"] == 50


def test_429_retries_with_backoff(tmp_path):
    sleeps = []
    c = StubClient([_Err(429), _Err(429), _Resp("third time")])
    r = call("summarize", "s", "u", client=c, budget=_budget(tmp_path),
             sleep=sleeps.append)
    assert r["text"] == "third time"
    assert sleeps == [1, 2]                 # 2**0, 2**1


def test_5xx_falls_down_the_ladder(tmp_path):
    c = StubClient([_Err(503), _Resp("from sonnet")])
    r = call("reason", "s", "u", client=c, budget=_budget(tmp_path))
    assert c.calls[0]["model"] == "claude-opus-4-6"
    assert c.calls[1]["model"] == FALLBACK["claude-opus-4-6"]
    assert r["model"] == "claude-sonnet-4-6"


def test_unrecoverable_error_raises(tmp_path):
    c = StubClient([_Err(400)])
    with pytest.raises(_Err):
        call("extract", "s", "u", client=c, budget=_budget(tmp_path))


def test_budget_blocks_before_call(tmp_path):
    b = _budget(tmp_path, tokens=100)      # far below any reservation
    c = StubClient([_Resp("should not run")])
    with pytest.raises(BudgetExceeded):
        call("extract", "s", "u", client=c, budget=b)
    assert c.calls == []                    # never reached the network


def test_budget_records_actual_usage(tmp_path):
    b = _budget(tmp_path)
    call("extract", "s", "u", client=StubClient([_Resp("ok", 300, 70)]), budget=b)
    assert b.snapshot()["tokens_used"] == 370
