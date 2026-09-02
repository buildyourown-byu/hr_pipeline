import sys, os, json, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coverage import check
from notify import build_message

TP = {"NYY": "Yankee Stadium", "MIA": "loanDepot park", "XYZ": "Mystery Park"}
SM = {"Yankee Stadium": {}, "loanDepot park": {}}
PF = {"Yankee Stadium": (1, 1)}


def test_clean_slate():
    rep = check(["HOU @ NYY"], TP, SM, PF)
    assert rep.clean and rep.lines()[0].startswith("coverage OK")


def test_unknown_team_abbrev():
    rep = check(["BOS @ ZZZ"], TP, SM, PF)
    assert rep.unknown_teams == ["ZZZ"] and "TEAM_PARK" in rep.lines()[0]


def test_missing_meta_and_factor_reported_separately():
    rep = check(["BOS @ MIA", "A @ XYZ"], TP, SM, PF)
    assert "loanDepot park" in rep.no_park_factor        # in meta, not in factors
    assert "Mystery Park" in rep.no_weather_meta and "Mystery Park" in rep.no_park_factor
    assert len(rep.lines()) == 3


def test_duplicate_home_team_counted_once():
    rep = check(["A @ XYZ", "B @ XYZ"], TP, SM, PF)
    assert rep.no_weather_meta.count("Mystery Park") == 1


def test_all_30_real_tables_consistent():
    from run_propfinder import TEAM_PARK
    from live_weather import STADIUM_META
    from park_weather import PARK_FACTORS
    rep = check([f"X @ {t}" for t in TEAM_PARK], TEAM_PARK, STADIUM_META, PARK_FACTORS)
    assert rep.clean, rep.lines()


def test_ping_surfaces_coverage_gaps():
    m = build_message("2026-09-01", [], {}, 5, True, 1, coverage_gaps=["UNKNOWN TEAM 'ZZZ'"])
    assert "1 coverage gap" in m and "coverage_2026-09-01" in m


def test_zero_candidate_run_still_writes_log(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fixture = os.path.join(os.path.dirname(__file__), "fixtures_propfinder.csv")
    import run_propfinder
    monkeypatch.setattr(run_propfinder, "resolve_pitcher_hand", lambda name: "L")
    run_propfinder.main([fixture])
    logs = os.listdir("logs")
    assert any(l.startswith("propfinder_") for l in logs)
    assert any(l.startswith("coverage_") for l in logs)
    body = open(os.path.join("logs", [l for l in logs if l.startswith("propfinder_")][0])).read()
    assert "projections=0 skipped=13" in body


def test_add_golden_appends_outcome_case(tmp_path):
    fixture = os.path.join(os.path.dirname(__file__), "fixtures_propfinder.csv")
    out = tmp_path / "g.jsonl"
    root = os.path.join(os.path.dirname(__file__), "..")
    subprocess.run([sys.executable, os.path.join(root, "evals", "add_golden.py"),
                    "--csv", fixture, "--hand", "L", "--note", "test", "--golden", str(out)],
                   check=True, capture_output=True)
    case = json.loads(out.read_text().strip())
    assert case["kind"] == "outcome" and case["expected"] == {"candidates": 0, "skipped": 13}
