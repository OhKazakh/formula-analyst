import json

from scripts import demo_strategist as demo
from src.race_sim import GREEN, RED, SC


def test_flags_are_grouped_into_runs_of_laps():
    live = [{"status": s} for s in (GREEN, SC, SC, RED, GREEN, SC)]
    assert demo.flags(live) == [[SC, 2, 3], [RED, 4, 4], [SC, 6, 6]]


def test_the_page_holds_its_data_and_nothing_can_end_the_script_early():
    html = demo.page([{"event": "</script>é"}], {"races": 1})
    assert "__DATA__" not in html and "__FONT__" not in html
    data = html.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(data)["races"] == [{"event": "</script>é"}]
