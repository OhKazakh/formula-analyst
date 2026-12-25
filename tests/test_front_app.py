"""The installable app and the iPhone widget, run with Node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
APP = Path(__file__).parents[1] / "front" / "app"

INDEX = {
    "schema_version": 1,
    "seasons": [
        {
            "year": 2026,
            "title": True,
            "rounds": [
                {"round": 1, "event": "First Grand Prix", "date": "2026-03-08T04:00:00Z"}
                | {"raced": True, "prediction": True},
                {"round": 2, "event": "Second Grand Prix", "date": "2026-03-15T07:00:00Z"}
                | {"raced": False, "prediction": False},
            ],
        }
    ],
}
ORDER = [
    {"predicted": place, "driver": code, "finished": None if code == "RUS" else place}
    for place, code in enumerate(["NOR", "VER", "RUS", "PIA"], 1)
]


def node(script: str) -> object:
    command = ["node", "--input-type=module", "-e", script]
    out = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def app(call: str) -> object:
    source = (APP / "app.js").read_text()
    return node(f"{source}\nconsole.log(JSON.stringify({call}))")


def widget(now: str, files: dict, saved: dict | None = None) -> dict:
    """The lines the widget draws, with stand-ins for what Scriptable provides."""
    source = (APP / "widget.js").read_text().replace("new Date())", f"new Date({now!r}))")
    return node(f"""
    const files = {json.dumps(files)}, saved = {json.dumps(saved or {})}, lines = [];
    const FileManager = {{ local: () => ({{
      joinPath: (a, b) => b, cacheDirectory: () => "", fileExists: (path) => path in saved,
      readString: (path) => saved[path], writeString: (path, text) => {{ saved[path] = text; }},
    }}) }};
    class Request {{
      constructor(url) {{ this.path = url.split("/v1/")[1]; }}
      async loadJSON() {{
        if (!files[this.path]) throw new Error("offline");
        return files[this.path];
      }}
    }}
    class Color {{}}
    const Font = new Proxy({{}}, {{ get: () => () => ({{}}) }});
    class ListWidget {{
      setPadding() {{}} addSpacer() {{}}
      addText(text) {{ lines.push(text); return {{}}; }}
      addDate(date) {{ lines.push(date.toISOString()); return {{ applyRelativeStyle() {{}} }}; }}
    }}
    const config = {{ runsInWidget: true }}; let shown;
    const Script = {{ setWidget: (made) => {{ shown = made; }}, complete() {{}} }};
    console.error = () => {{}};
    {source}
    console.log(JSON.stringify({{ lines, refresh: shown.refreshAfterDate, saved }}));
    """)


FILES = {"index.json": INDEX, "2026/1/prediction.json": {"schema_version": 1, "order": ORDER}}


@pytest.mark.parametrize(
    ("now", "expected"),
    [("2026-03-10", 2), ("2026-03-15T07:00:00Z", None), ("2026-03-01", 1)],
    ids=["between races", "last race started", "before the season"],
)
def test_the_app_counts_down_to_the_next_start(now, expected):
    found = app(f"choose({json.dumps(INDEX)}, new Date({now!r}))")
    assert found.get("next", {}).get("round") == expected
    assert (found["predicted"]["round"], found["title"]) == (1, 2026)


def test_time_left_and_race_links():
    assert app('timeLeft("2026-03-15T07:00:00Z", new Date("2026-03-13T05:29:30Z"))') == {
        "days": 2,
        "hours": 1,
        "minutes": 31,
    }
    assert app('slug("São Paulo Grand Prix")') == "sao-paulo-grand-prix"


def test_the_widget_shows_the_next_race_and_names_an_older_prediction():
    drawn = widget("2026-03-15T06:30:00Z", FILES)
    assert drawn["lines"][0] == "Second GP"
    assert drawn["lines"][2:] == [
        "2026-03-15T07:00:00.000Z",
        "First GP prediction",
        "1  NOR, finished 1",
        "2  VER, finished 2",
        "3  RUS",
    ]
    assert drawn["refresh"] == "2026-03-15T07:01:00.000Z"


def test_the_widget_out_of_season_offline_and_with_nothing_saved():
    drawn = widget("2026-12-25", FILES)
    assert drawn["lines"][0] == "2026 season over"
    assert widget("2026-12-25", {}, drawn["saved"])["lines"] == drawn["lines"]
    assert "didn't load" in widget("2026-12-25", {})["lines"][1]
