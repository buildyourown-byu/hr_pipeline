import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import metrics


def test_record_llm_counts_tokens_and_cost():
    before = metrics.value("llm_tokens_total", model="m", task_class="t", direction="input") or 0
    metrics.record_llm({"model": "m", "task_class": "t", "in_tokens": 120,
                        "out_tokens": 30, "cost_usd": 0.01, "latency_s": 0.4})
    assert metrics.value("llm_tokens_total", model="m", task_class="t", direction="input") == before + 120
    assert metrics.value("llm_tokens_total", model="m", task_class="t", direction="output") >= 30


def test_record_run_sets_gauges():
    metrics.record_run(15, 15, 0, {"no_odds": 4, "no_tier": 88}, 41.2, True)
    assert metrics.value("pipeline_candidates") == 15
    assert metrics.value("pipeline_bets") == 0
    assert metrics.value("pipeline_last_run_success") == 1
    assert metrics.value("pipeline_skips", reason="no_odds") == 4


def test_failure_path_records_zero():
    metrics.record_run(0, 0, 0, {}, 2.0, False)
    assert metrics.value("pipeline_last_run_success") == 0


def test_record_budget_gauges():
    metrics.record_budget({"tokens_used": 5000, "token_limit": 200000,
                           "cost_used_usd": 0.05, "cost_limit_usd": 2.0,
                           "rejected_calls": 0, "utilization": 0.025})
    assert metrics.value("llm_daily_budget_utilization") == 0.025


def test_push_without_gateway_is_noop(monkeypatch):
    monkeypatch.delenv("METRICS_PUSHGATEWAY", raising=False)
    assert metrics.push() is False


def test_push_unreachable_gateway_never_raises():
    assert metrics.push(gateway="127.0.0.1:1") is False
