import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from daily_agent import (
    run_daily_agent, build_daily_agent,
    stub_fetch_dtp, stub_fetch_slate, stub_fetch_multi_book,
    fetch_multi_book_odds,
)


def test_daily_agent_runs_end_to_end():
    result = run_daily_agent()
    assert result["date"], "should set today's date"
    assert result["dtp_candidates"], "should fetch DTP"
    assert result["slate"], "should fetch slate"
    assert result["pitcher_arsenals"], "should fetch arsenals"
    assert result["starter_lengths"], "should fetch lengths"
    assert result["platoon_splits"], "should fetch platoon splits"
    assert result["news_flags"], "should check news"
    assert result["weather"], "should fetch weather"
    assert result["multi_book_odds"], "should shop lines"
    assert result["best_odds"], "should pick best per hitter"
    assert result["v2_input"], "should assemble candidates"
    assert result["v2_result"], "should run projections"
    assert result["notification_sent"] is True


def test_line_shopping_picks_best_odds():
    state = {"dtp_candidates": [{"name": "Judge"}, {"name": "Schwarber"}]}
    result = fetch_multi_book_odds(state)
    for name, (book, odds) in result["best_odds"].items():
        # Best = highest positive odds (best payout)
        all_odds = result["multi_book_odds"][name]
        assert odds == max(all_odds.values())


def test_line_shopping_uses_multiple_books():
    state = {"dtp_candidates": [{"name": "Judge"}]}
    result = fetch_multi_book_odds(state)
    books = result["multi_book_odds"]["Judge"]
    assert len(books) >= 3  # at least DK/FD/Caesars


def test_notifier_receives_message():
    sent = []
    def capture(msg): sent.append(msg)
    result = run_daily_agent(notifier=capture)
    assert len(sent) == 1
    assert "picks" in sent[0].lower() or "no +ev" in sent[0].lower()


def test_db_writer_receives_payload():
    logged = []
    def capture(payload): logged.append(payload)
    result = run_daily_agent(db_writer=capture)
    assert len(logged) == 1
    assert "date" in logged[0]
    assert "picks" in logged[0]


def test_custom_dtp_fetcher_flows_through():
    custom = [{"name": "Test Player", "dtp_tier": "ELITE", "bats": "R"}]
    result = run_daily_agent(dtp_fetcher=lambda date: custom)
    assert result["dtp_candidates"] == custom


def test_filter_keeps_only_positive_edges():
    result = run_daily_agent()
    for pick in result["filtered_picks"]:
        assert pick["edge_pct_points"] > 3.0
