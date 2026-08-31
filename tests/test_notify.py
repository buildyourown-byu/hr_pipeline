import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from notify import build_message, send

PROJ = [
    {"hitter": "Trevor Story", "market_odds": 520, "p_home_run_final": 0.196,
     "edge_pct_points": 3.5, "recommendation": "BET"},
    {"hitter": "Aaron Judge", "market_odds": 230, "p_home_run_final": 0.271,
     "edge_pct_points": -3.2, "recommendation": "PASS"},
]


def test_message_leads_with_bets():
    m = build_message("2026-08-26", PROJ, {"no_odds": 4, "no_tier": 22}, 41, True, 3)
    assert "**1 play(s)**" in m
    assert "BET** Trevor Story +520" in m and "19.6% vs 16.1%" in m
    assert "Judge" not in m                       # PASS rows not listed
    assert "4 no odds · 22 no tier" in m


def test_no_plays_names_top_candidate():
    m = build_message("2026-08-26", [PROJ[1]], {}, 30, True, 1)
    assert "No plays" in m and "Aaron Judge 27.1%" in m


def test_empty_slate_message():
    m = build_message("2026-08-24", [], {"no_tier": 9, "no_odds": 4}, 12, True, 1)
    assert "No qualifying candidates" in m


def test_failed_run_message():
    m = build_message("2026-08-26", [], {}, 3, False, 0)
    assert "RUN FAILED" in m and "cron.log" in m


def test_send_noop_without_webhook(monkeypatch):
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    assert send("hi") is False


def test_send_posts_payload():
    posted = {}
    def fake(url, payload): posted.update(url=url, **payload)
    assert send("hello", url="https://discord.test/hook", poster=fake) is True
    assert posted["url"] == "https://discord.test/hook" and posted["content"] == "hello"


def test_send_failure_never_raises():
    def boom(url, payload): raise RuntimeError("discord down")
    assert send("x", url="https://discord.test/hook", poster=boom) is False


def test_message_truncated_to_discord_limit():
    posted = {}
    send("x" * 5000, url="https://d", poster=lambda u, p: posted.update(p))
    assert len(posted["content"]) <= 1900
