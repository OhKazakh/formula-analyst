# Formula Analyst

A race analysis dashboard built on [FastF1](https://github.com/theOehrly/Fast-F1) and [OpenF1](https://openf1.org) timing data. It covers every Grand Prix weekend from 2018 to the latest 2026 round, from first practice to the race, and the championship around it.

**[Open the live app](https://formula-analyst.streamlit.app/)**

To ask strategy questions from Claude or another MCP client, use [formula-analyst-mcp](https://github.com/OhKazakh/formula-analyst-mcp).

To see predictions, title chances and strategy checks in Raycast, install the [Formula Analyst extension](https://www.raycast.com/ohkazakh/formula-analyst).

![Race replay of the 2024 Italian Grand Prix](docs/replay.gif)

## Features

- **Race:** positions and gaps lap by lap, a timing screen for any lap, a replay on the track map, pace and tyre degradation, pit stops and undercuts, and two drivers' fastest laps compared channel by channel.
- **Strategy:** a model trained on races since 2019 predicts how much time each tyre compound loses, and a simulator ranks one- and two-stop plans against the winner's.
- **Race predictions:** after qualifying, a model trained on every race since 2018 predicts the finishing order from qualifying, practice long runs and recent form. Its own page shows the next forecast, the model's record and every race checked against the result.
- **Win chances:** every driver's chance to win before the start and lap by lap, from a simulator that plays out the rest of the race. [How it was tested](docs/race-simulator.md).
- **Practice, qualifying and sprints:** results, gaps to pole, long runs and sector times for every session of the weekend, plus a perfect lap from the session's fastest sectors and a computer lap simulated for each car in qualifying.
- **Championship:** drivers' and teams' standings after any round, who can still win the title and what it would take, simulated title chances, teammate head-to-heads, points through the season, one driver compared across two seasons, standings as a CSV download, and a countdown to the next season's opener.
- Weather, race control decisions, penalties and team radio for every session.
- Shareable links for every view, a favourite driver highlighted throughout, and light and dark themes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/overview-dark.png">
  <img alt="Race overview" src="docs/overview.png">
</picture>

| Timing | Telemetry |
| --- | --- |
| ![Timing](docs/timing.png) | ![Telemetry](docs/telemetry.png) |
| **Strategy simulator** | **Tyre model** |
| ![Strategy simulator](docs/simulator.png) | ![Tyre model](docs/tyre-model.png) |
| **Qualifying** | **Championship** |
| ![Qualifying](docs/qualifying.png) | ![Championship](docs/championship.png) |

How each number is worked out is in [docs/methodology.md](docs/methodology.md).

## Running locally

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Or run it in Docker behind Nginx and open http://localhost:8080:

```bash
docker compose up --build
```

## Data

The sessions are Parquet files in `data/`. They live in a separate private repo, not in this one: the app downloads them when it starts if `DATA_REPO_TOKEN` is set to a GitHub token that can read that repo, and on a fresh clone `data/` is empty. Formula 1 put its timing archive behind an F1 TV login in October 2026, so new sessions come from OpenF1, which is free. A GitHub Actions job runs every two hours over race weekends, so each session appears within a couple of hours of its end. It also updates the championship and retrains the models. Each Wednesday it downloads the latest weekend again, to pick up what was published or corrected since. OpenF1's live data is paid, so the app shows sessions once they're over. To run it by hand:

```bash
pip install -r requirements-dev.txt
python -m src.sync --sessions
```

`python -m src.sync --help` lists the other options.

## Model answers as JSON

`python -m scripts.export_api` writes the models' answers as static JSON to `site/v1/` (`--data` and `--out` change the paths): `index.json` lists every season and round and the next race, and each round has `prediction.json`, `tyres.json` and `strategy.json` where the data supports them, plus `title.json` per season. Every file carries a `schema_version`. The Pages workflow runs it and publishes the result at `https://ohkazakh.github.io/formula-analyst/v1/`.

## Bluesky post

`python -m scripts.post_race` builds a summary post and card for the latest race and saves them to `bluesky-post/`. It only posts for real when the repo variable `BLUESKY_POST` is `1` and `BLUESKY_HANDLE` and `BLUESKY_APP_PASSWORD` are set; otherwise it's a dry run. `--race YEAR EVENT` dry-runs any race. Posted races are recorded in `posted.json` in the data repo so none goes out twice.

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

## Credits

Timing data comes from FastF1 up to October 2026 and from OpenF1 since, results and standings from the [Jolpica F1 API](https://github.com/jolpica/jolpica-f1), and circuit corners from the MultiViewer circuit API through FastF1. Teams are shown by colour and initials; no team or series logos are used. [Archivo](https://fonts.google.com/specimen/Archivo) is used under the SIL Open Font License. This is an unofficial, non-commercial project and isn't affiliated with any racing series or its rights holders.

The code is copyright Danial, all rights reserved. You can read it and run it unmodified for personal use; anything else needs permission: see [LICENSE](LICENSE). That covers the code only, not F1 data, names or marks: see [NOTICE.md](NOTICE.md).
