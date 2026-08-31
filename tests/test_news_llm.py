import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from news_llm import classify_news, NewsAssessment

ARTICLE = ("The Yankees announced that Ben Rice is day-to-day with a sore wrist "
           "and is expected to miss Tuesday's game against Houston.")


def _stub(text):
    return lambda task, system, user: {"text": text}


def test_valid_grounded_output_accepted():
    out = json.dumps({"player": "Ben Rice", "status": "DTD", "severity_multiplier": 0.85,
                      "evidence_quote": "Ben Rice is day-to-day with a sore wrist"})
    a = classify_news(ARTICLE, "Ben Rice", _stub(out))
    assert a.status == "DTD" and a.severity_multiplier == 0.85


def test_fabricated_quote_rejected_to_fallback():
    out = json.dumps({"player": "Ben Rice", "status": "IL", "severity_multiplier": 0.5,
                      "evidence_quote": "Rice placed on the 60-day injured list"})  # not in article
    a = classify_news(ARTICLE, "Ben Rice", _stub(out))
    assert a.status == "UNKNOWN" and a.severity_multiplier == 1.0


def test_out_of_bounds_severity_falls_back():
    out = json.dumps({"player": "Ben Rice", "status": "DTD", "severity_multiplier": 0.2,
                      "evidence_quote": "Ben Rice is day-to-day with a sore wrist"})
    a = classify_news(ARTICLE, "Ben Rice", _stub(out))
    assert a.status == "UNKNOWN"


def test_malformed_json_falls_back():
    a = classify_news(ARTICLE, "Ben Rice", _stub("not json at all"))
    assert a.status == "UNKNOWN" and a.evidence_quote == "(fallback)"


def test_retry_then_success():
    calls = {"n": 0}
    good = json.dumps({"player": "Ben Rice", "status": "DTD", "severity_multiplier": 0.85,
                       "evidence_quote": "expected to miss Tuesday's game"})
    def flaky(task, system, user):
        calls["n"] += 1
        return {"text": "garbage" if calls["n"] == 1 else good}
    a = classify_news(ARTICLE, "Ben Rice", flaky)
    assert a.status == "DTD" and calls["n"] == 2


def test_llm_exception_never_propagates():
    def boom(*a): raise RuntimeError("api down")
    a = classify_news(ARTICLE, "Ben Rice", boom)
    assert isinstance(a, NewsAssessment) and a.status == "UNKNOWN"
