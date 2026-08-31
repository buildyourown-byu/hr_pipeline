"""
Prometheus metrics for a BATCH job: the pipeline runs once and exits, so it
cannot be scraped — metrics are pushed to a Pushgateway at run end (from a
`finally:` block, so `pipeline_last_run_success 0` ships even on crash).
push() is best-effort: no gateway configured (METRICS_PUSHGATEWAY unset) or
unreachable -> logs and continues. Metrics never break the pipeline.
"""
from __future__ import annotations
import os
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, push_to_gateway

registry = CollectorRegistry()

TOKENS = Counter("llm_tokens_total", "LLM tokens", ["model", "task_class", "direction"], registry=registry)
LLM_COST = Counter("llm_cost_usd_total", "Estimated LLM spend", ["model"], registry=registry)
LLM_LATENCY = Histogram("llm_latency_seconds", "LLM call latency", ["model"], registry=registry)
NODE_FAILURES = Counter("pipeline_node_failures_total", "Node errors", ["node"], registry=registry)
CANDIDATES = Gauge("pipeline_candidates", "Qualified candidates", registry=registry)
PROJECTIONS = Gauge("pipeline_projections", "Projections produced", registry=registry)
BETS = Gauge("pipeline_bets", "BET recommendations", registry=registry)
SKIPS = Gauge("pipeline_skips", "Skipped batters", ["reason"], registry=registry)
RUN_SUCCESS = Gauge("pipeline_last_run_success", "1 ok / 0 failed", registry=registry)
RUN_DURATION = Gauge("pipeline_run_duration_seconds", "Wall time", registry=registry)

BUDGET_TOKENS_USED = Gauge("llm_daily_tokens_used", "Tokens used today", registry=registry)
BUDGET_TOKEN_LIMIT = Gauge("llm_daily_token_limit", "Daily token cap", registry=registry)
BUDGET_COST_USED = Gauge("llm_daily_cost_usd", "Est. USD spent today", registry=registry)
BUDGET_COST_LIMIT = Gauge("llm_daily_cost_limit_usd", "Daily USD cap", registry=registry)
BUDGET_REJECTED = Gauge("llm_calls_rejected_budget_total", "Calls refused today", registry=registry)
BUDGET_UTILIZATION = Gauge("llm_daily_budget_utilization", "used/limit 0-1", registry=registry)


def record_llm(result: dict) -> None:
    """result = dict returned by llm_router.call"""
    m, tc = result["model"], result.get("task_class", "unknown")
    TOKENS.labels(m, tc, "input").inc(result["in_tokens"])
    TOKENS.labels(m, tc, "output").inc(result["out_tokens"])
    LLM_COST.labels(m).inc(result.get("cost_usd", 0.0))
    LLM_LATENCY.labels(m).observe(result.get("latency_s", 0.0))


def record_run(candidates: int, projections: int, bets: int,
               skips: dict[str, int], duration_s: float, success: bool) -> None:
    CANDIDATES.set(candidates); PROJECTIONS.set(projections); BETS.set(bets)
    for reason, n in skips.items():
        SKIPS.labels(reason).set(n)
    RUN_DURATION.set(duration_s); RUN_SUCCESS.set(1 if success else 0)


def record_budget(snap: dict) -> None:
    BUDGET_TOKENS_USED.set(snap["tokens_used"]); BUDGET_TOKEN_LIMIT.set(snap["token_limit"])
    BUDGET_COST_USED.set(snap["cost_used_usd"]); BUDGET_COST_LIMIT.set(snap["cost_limit_usd"])
    BUDGET_REJECTED.set(snap["rejected_calls"]); BUDGET_UTILIZATION.set(snap["utilization"])


def push(job: str = "hr_pipeline", gateway: str | None = None) -> bool:
    gw = gateway or os.environ.get("METRICS_PUSHGATEWAY")
    if not gw:
        return False
    try:
        push_to_gateway(gw, job=job, registry=registry)
        return True
    except Exception as e:                       # never break the pipeline on metrics
        print(f"[metrics] push to {gw} failed: {e}")
        return False


def value(name: str, **labels) -> float | None:
    """Test/debug helper: read a sample from the registry."""
    return registry.get_sample_value(name, labels or None)
