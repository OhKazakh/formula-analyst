"""Build the local demo page from day 3's saved score: the strategist's stops beside the team's.

    PYTHONPATH=. .venv/bin/python scripts/demo_strategist.py   # writes cache/strategist/demo.html

One file that opens without a server. It holds race data, so it stays out of git with the cache.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from scripts import backtest_sim
from src.race_sim import GREEN

OUT = Path("cache/strategist")
PAGE = Path(__file__).with_name("demo_strategist.html")
FONT = Path("static/fonts/Archivo.woff")


def flags(live: list[dict]) -> list[list[int]]:
    """Runs of laps under a safety car, virtual safety car or red flag: status, first, last."""
    runs: list[list[int]] = []
    for lap, state in enumerate(live, start=1):
        if state["status"] == GREEN:
            continue
        if runs and runs[-1][0] == state["status"] and runs[-1][2] == lap - 1:
            runs[-1][2] = lap
        else:
            runs.append([int(state["status"]), lap, lap])
    return runs


def content(rows: list[dict], races: list[dict]) -> list[dict]:
    known = {race["year"] * 100 + race["round"]: race for race in races}
    out = []
    for number in sorted({row["race"] for row in rows}):
        race, before = known[number], known[number]["before"]
        teams = dict(zip(before["drivers"], before["teams"], strict=True))
        order = {driver: i for i, driver in enumerate(before["drivers"])}
        drivers = [
            row | {"team_name": teams[row["driver"]]} for row in rows if row["race"] == number
        ]
        drivers.sort(key=lambda row: order[row["driver"]])
        names = {"year": race["year"], "event": race["event"], "laps": before["laps"]}
        out.append(names | {"id": number, "flags": flags(race["live"]), "drivers": drivers})
    return out


def page(races: list[dict], result: dict) -> str:
    data = json.dumps({"races": races, "result": result}).replace("<", "\\u003c")
    font = base64.b64encode(FONT.read_bytes()).decode()
    return PAGE.read_text().replace("__FONT__", font).replace("__DATA__", data)


def main() -> None:
    rows = [json.loads(line) for line in (OUT / "day3.jsonl").read_text().splitlines()]
    result = json.loads((OUT / "day3.json").read_text())
    path = OUT / "demo.html"
    path.write_text(page(content(rows, backtest_sim.prepare(9999)), result))
    print(path.resolve())


if __name__ == "__main__":
    main()
