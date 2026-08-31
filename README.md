# MLB Home Run Projection Pipeline

An agentic system that projects **home run probability for every hitter on the day's MLB slate**, compares those projections against sportsbook odds to find +EV bets, and produces a Claude-written briefing you can act on.

Built with **LangGraph** for orchestration, **pybaseball** for real Statcast data, the **MLB Stats API** for projected lineups, and the **Anthropic API** for the final summary.

---

## Table of Contents

1. [What this project does (plain English)](#1-what-this-project-does-plain-english)
2. [Why this is an interesting engineering project](#2-why-this-is-an-interesting-engineering-project)
3. [The betting strategy — how the math works](#3-the-betting-strategy--how-the-math-works)
4. [Architecture](#4-architecture)
5. [What each file does](#5-what-each-file-does)
6. [Local setup and deployment](#6-local-setup-and-deployment)
7. [Running the pipeline](#7-running-the-pipeline)
8. [Testing](#8-testing)
9. [Extending the system](#9-extending-the-system)
10. [Caveats and honesty](#10-caveats-and-honesty)

---

## 1. What this project does (plain English)

Every day, MLB sportsbooks publish a "home run prop" for most starting hitters — e.g. "Kyle Schwarber to hit a home run: +240." That means if you bet $100 and he homers, you win $240.

The question this system answers is: **do the sportsbook's implied odds match reality?** If we think Schwarber has a *real* 40% chance of homering tonight but the book is pricing him at 29%, that's a bet worth making. If the book is pricing him at 42% and we think 40%, we pass.

The pipeline:

1. **Fetches** today's games and starting lineups from MLB.
2. **Fetches** each hitter's and pitcher's real home run rates from Statcast (batted-ball data).
3. **Adjusts** for the specific ballpark (Coors Field is a HR paradise, Oracle Park kills lefty power) and today's weather (temperature + wind).
4. **Computes** each hitter's HR probability using a well-known baseball formula called *log5*.
5. **Fetches** the sportsbook's HR prop odds.
6. **Compares** the two and flags +EV bets.
7. **Asks Claude** to write a briefing: which bets to take, which to avoid, which are sleepers.

You look at the briefing, decide what to actually bet, and go about your day.

---

## 2. Why this is an interesting engineering project

If you're heading toward AI engineer roles, this project touches almost every skill on the checklist:

- **Agent orchestration** with LangGraph (stateful graph, conditional edges, node composition)
- **Real-world data engineering** (rate limits, caching, API failures, stub-vs-live design)
- **LLM integration** (structured prompts, JSON payloads, fallback logic when the LLM is unavailable)
- **Math modeling** (log5, Bayesian-flavored rate combination, physical adjustments)
- **Testing** (dependency injection, monkeypatched external calls, pure-logic unit tests)
- **Domain reasoning** (translating a subject-matter model into code)

It's compact enough to explain in an interview and juicy enough to write about publicly. Article ideas at the bottom.

---

## 3. The betting strategy — how the math works

### Step 1: Get true-talent HR rates for each player

From Statcast, we compute each hitter's **HR per plate appearance (HR/PA)** overall, and separately vs. right-handed and left-handed pitchers (their "splits"). Same for pitchers — HR allowed per PA, split by batter handedness.

League average is about **3%** HR/PA. Elite sluggers are 6-7%. Weak hitters are 1-2%.

### Step 2: Combine with log5

Bill James's log5 formula combines two rates against a league baseline:

```
combined = (H × P / L) / [ (H × P / L) + (1-H)(1-P)/(1-L) ]
```

where H is the hitter's rate, P is the pitcher's rate, L is the league rate. Intuitively: if both are league-average, the combination is league-average. If both are elite, the combination is even more extreme than either.

### Step 3: Park factor

Every stadium has a "HR park factor" — Coors is ~1.30 (30% more HRs than neutral), Oracle Park is ~0.85. And park factors differ for lefty vs. righty batters. Multiply the log5 rate by the appropriate factor.

### Step 4: Weather

Warm air is thinner, so balls fly farther. Wind blowing out helps; wind blowing in hurts. A common rule of thumb: **+2.5% carry per 10°F above 70**, and **±1% per mph of wind** out or in.

### Step 5: Per-PA → per-game

Now we have an adjusted HR probability *per plate appearance*. A hitter batting 2nd gets about 4.3 PAs per game. So:

```
P(at least one HR) = 1 - (1 - adjusted_per_pa)^expected_pa
```

### Step 6: Compare to the market

Convert American odds (+240) to implied probability (~29.4%) and subtract from our model probability. If our number is meaningfully higher, that's a +EV bet.

---

## 4. Architecture

See `docs/architecture.svg` for the diagram.

The pipeline is a **LangGraph** — a stateful graph where each node reads from and writes to a shared `AgentState` object. Nodes execute in order, but a conditional edge can route flow based on state (e.g. skip the odds fetch if no projections are strong enough to bet on).

Nodes:

| Node                  | Reads from state          | Writes to state           |
|-----------------------|---------------------------|---------------------------|
| `fetch_slate`         | date                      | games                     |
| `fetch_player_stats`  | games, season             | hitters, pitchers         |
| `fetch_park_weather`  | games                     | parks, weather            |
| `run_projections`     | all of the above          | projections               |
| **`should_fetch_odds`** (conditional) | projections | routes to next node       |
| `fetch_market_odds`   | projections               | market_odds               |
| `skip_odds`           | —                         | market_odds={}, skipped=True |
| `find_edges`          | projections, market_odds  | edges                     |
| `summarize`           | edges                     | report                    |

---

## 5. What each file does

```
hr_pipeline/
├── src/
│   ├── hr_model.py       # Pure math: log5, park/weather multipliers, edge_vs_market
│   ├── data_layer.py     # pybaseball + MLB Stats API + disk cache (7-day TTL)
│   ├── park_weather.py   # Park factors table + weather stub
│   ├── summarizer.py     # Claude API call (with graceful fallback)
│   └── pipeline.py       # The LangGraph itself
├── tests/
│   ├── test_hr_model.py    # Math tests
│   ├── test_data_layer.py  # Cache + stub-fetcher tests
│   └── test_pipeline.py    # End-to-end graph tests with fake data
├── cache/                # JSON cache files, auto-created
├── docs/
│   └── architecture.svg  # System diagram
├── requirements.txt
└── README.md
```

### `hr_model.py`
Pure functions — no I/O, no API calls, no state. Dataclasses (`Hitter`, `Pitcher`, `Park`, `Weather`) and math. Trivially testable.

### `data_layer.py`
Wraps `pybaseball` calls and disk-caches results. Key design decision: every external fetcher takes an optional `live_fetcher` parameter. In production it's `None` and pybaseball is used; in tests we pass a stub. That's how the tests run in 0.5 seconds without touching the internet.

The cache is JSON files under `cache/`. Entries include a timestamp; anything older than 7 days is treated as missing. Player stats don't change hour-to-hour so this is fine.

### `park_weather.py`
Static dictionary of park factors and a stub weather function. Real deployment would call OpenWeatherMap or Visual Crossing with stadium coordinates.

### `summarizer.py`
Calls `claude-sonnet-4-6` with a betting-analyst system prompt and the edges list as user content. If `ANTHROPIC_API_KEY` isn't set, degrades gracefully to a plain-text summary. That means the pipeline stays runnable in CI, offline, or before you've paid for API access.

### `pipeline.py`
The LangGraph definition. `build_graph()` wires nodes together; `run(date, season)` invokes it. Runs standalone: `python src/pipeline.py 2026-07-23 2025`.

---

## 6. Local setup and deployment

### Prerequisites
- **Python 3.10+**
- **Git**
- (Optional) an **Anthropic API key** — otherwise summarization uses the fallback

### Install

```bash
git clone <your-fork-url> hr_pipeline
cd hr_pipeline
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Configure (optional)

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

Put this in `~/.zshrc` or `~/.bashrc` to persist. On Windows: `setx ANTHROPIC_API_KEY "sk-ant-..."`.

### Verify it works

```bash
cd hr_pipeline
python -m pytest tests/ -v
```

You should see 21 tests pass in under a second.

### Run against a real slate

```bash
python src/pipeline.py 2026-07-23 2025
```

Arguments: `<date> <season>`. Date is used for the schedule fetch; season is used for the stats lookup (usually the current year).

First run will be slow (~30-90 seconds) because pybaseball scrapes Baseball Savant for every player. Subsequent runs are fast because of the cache.

### Schedule daily runs (optional)

**macOS/Linux (cron):**

```bash
crontab -e
# add this to run at 10am ET every day:
0 10 * * * cd /path/to/hr_pipeline && ./.venv/bin/python src/pipeline.py "$(date +\%Y-\%m-\%d)" 2025 >> logs/$(date +\%Y\%m\%d).log 2>&1
```

**Docker (portable):**

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY src/ src/
CMD ["python", "src/pipeline.py"]
```

Build and run:
```bash
docker build -t hr-pipeline .
docker run -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY hr-pipeline
```

---

## 7. Running the pipeline

Programmatically:

```python
from pipeline import run

result = run(date="2026-07-23", season=2025)

# All projections, ranked by HR%
for p in result["projections"]:
    print(p["hitter"], p["p_home_run"])

# Just the flagged bets
for e in result["edges"]:
    if e["bet_recommendation"] == "BET":
        print(e["hitter"], e["market_odds"], e["edge_pct_points"])

# The Claude briefing
print(result["report"])
```

---

## 8. Testing

```bash
python -m pytest tests/ -v
```

**Three tiers of tests:**

1. **`test_hr_model.py`** — pure math. Log5 sanity checks, park/weather multipliers, edge calculation. No I/O, no mocks needed.
2. **`test_data_layer.py`** — cache read/write/expiry, stub-fetcher pattern. Uses pytest's `tmp_path` and `monkeypatch` to isolate.
3. **`test_pipeline.py`** — end-to-end LangGraph runs with stubbed data. Tests both branches of the conditional router (strong slate → fetch odds; weak slate → skip).

The stub-fetcher pattern is the important design lesson: **any function that touches the network takes an optional injected fetcher.** Tests pass a stub; production omits the argument and gets the real one. This is dependency injection at its most useful.

---

## 9. Extending the system

Reasonable next steps:

- **Real weather integration** — OpenWeatherMap with stadium lat/lng.
- **Real odds provider** — [The Odds API](https://the-odds-api.com/) has a HR prop endpoint.
- **Multi-book line shopping** — fetch odds from DraftKings, FanDuel, Caesars separately; use the *best* line per player.
- **Kelly-criterion bankroll sizing** — right now the pipeline says BET/PASS; it should also say how much.
- **Backtesting** — replay past dates against actual outcomes to measure ROI.
- **A Streamlit or FastAPI frontend** — turn the daily report into a live dashboard.
- **Discord/Slack notifier** — post the top 3 plays to a channel each morning.

---

## 10. Caveats and honesty

- The market is efficient. This model is a *good starting point*, not a money printer. Real edge-finders use pitch-level Statcast data, batted-ball spray charts, bullpen usage, and dozens of features this pipeline ignores.
- The weather stub returns neutral conditions. Until you wire in a real API, weather adjustments will be zero.
- The market-odds stub generates fake numbers. It exists so the pipeline runs end-to-end; replace it before you take this seriously.
- Sports betting is legal in most US states but not all. Check your local laws. Bet responsibly. If you lose money because of this code, that is entirely on you.

---

## License

MIT.
