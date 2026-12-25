"""The replay page's own sums, run with Node."""

import json
import re
import shutil
import subprocess

import pytest

from views.replay_tab import TEMPLATE

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node")


def run(name: str, *args: object) -> object:
    source = re.search(rf"^function {name}\(.*?^}}$", TEMPLATE.read_text(), re.M | re.S)[0]
    script = f"{source}\nconsole.log(JSON.stringify({name}(...{json.dumps(args)})))"
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def car(*ends: float) -> dict:
    laps = [{"number": number, "end": end} for number, end in enumerate(ends, 1)]
    by_number = {lap["number"]: lap for lap in laps}
    return {"laps": laps, "byNumber": by_number, "last": laps[-1], "unfinished": False}


def test_the_gap_is_taken_at_the_end_of_each_lap_both_finished():
    assert run("lapGaps", car(90, 180, 270), car(92, 179)) == [[1, 2], [2, -1]]


def test_a_lap_a_car_stopped_partway_round_has_no_gap():
    # `last` must be the same object as the lap, as it is in the page.
    source = re.search(r"^function lapGaps\(.*?^}$", TEMPLATE.read_text(), re.M | re.S)[0]
    script = f"""{source}
    const make = (ends, unfinished) => {{
      const laps = ends.map((end, i) => ({{number: i + 1, end}}));
      const byNumber = Object.fromEntries(laps.map(lap => [lap.number, lap]));
      return {{laps, byNumber, last: laps.at(-1), unfinished}};
    }};
    console.log(JSON.stringify(lapGaps(make([90, 180], 0), make([91, 500], 120))))"""
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [[1, 1]]


@pytest.mark.parametrize(
    ("x", "y", "height", "expected"),
    [(300, 100, 400, 100), (105, 105, 400, 115), (105, 392, 400, 375)],
    ids=["well clear", "moved below", "no room below"],
)
def test_the_ghost_label_keeps_off_the_start_label(x, y, height, expected):
    start_y = 390 if y > 300 else 100
    assert run("clearOfStart", x, y, 60, [100, start_y, 90], height) == expected
