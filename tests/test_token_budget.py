import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from token_budget import TokenBudget, BudgetExceeded


def make(tmp_path, **kw):
    kw.setdefault("daily_token_limit", 1000)
    kw.setdefault("daily_cost_limit_usd", 1.00)
    kw.setdefault("state_path", tmp_path / "budget.json")
    return TokenBudget(**kw)


def test_fresh_budget_allows_and_records(tmp_path):
    b = make(tmp_path)
    b.check(400)
    b.record(300, 100, 0.05)
    snap = b.snapshot()
    assert snap["tokens_used"] == 400
    assert snap["cost_used_usd"] == 0.05
    assert snap["rejected_calls"] == 0


def test_token_cap_enforced(tmp_path):
    b = make(tmp_path)
    b.record(700, 200, 0.10)          # 900 used of 1000
    with pytest.raises(BudgetExceeded):
        b.check(200)                   # 900+200 > 1000
    assert b.snapshot()["rejected_calls"] == 1


def test_cost_cap_enforced_independently(tmp_path):
    b = make(tmp_path)
    b.record(10, 10, 0.99)             # tokens fine, cost nearly maxed
    with pytest.raises(BudgetExceeded):
        b.check(10, est_cost_usd=0.05)


def test_state_persists_across_instances(tmp_path):
    p = tmp_path / "budget.json"
    make(tmp_path, state_path=p).record(500, 100, 0.20)
    b2 = make(tmp_path, state_path=p)
    assert b2.snapshot()["tokens_used"] == 600


def test_new_day_resets(tmp_path):
    p = tmp_path / "budget.json"
    day = ["2026-08-26"]
    b = make(tmp_path, state_path=p, today=lambda: day[0])
    b.record(900, 50, 0.50)
    day[0] = "2026-08-27"              # midnight passes
    b.check(900)                       # would exceed yesterday; fine today
    assert b.snapshot()["tokens_used"] == 0


def test_utilization_and_snapshot_shape(tmp_path):
    b = make(tmp_path)
    b.record(250, 250, 0.10)
    s = b.snapshot()
    assert abs(s["utilization"] - 0.5) < 1e-9
    assert set(s) >= {"tokens_used", "token_limit", "cost_used_usd",
                      "cost_limit_usd", "utilization", "rejected_calls"}


def test_corrupt_state_file_recovers(tmp_path):
    p = tmp_path / "budget.json"
    p.write_text("{not json")
    b = make(tmp_path, state_path=p)
    assert b.snapshot()["tokens_used"] == 0   # fresh state, no crash
