import json
import re
import subprocess
import sys
import zlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from test_strategist import BEFORE, CTX, LAPS, RUNS, US, recorded
from test_strategist import race as simulate

from src import races
from src import strategist_page as page
from src.doubter import Doubter
from src.race_sim import GREEN, HARD, MEDIUM, RED, SC, SOFT, STAY, STRATEGY, VSC
from src.strategist import TRAINED, FixedPlan, Strategist, stop_price
from views import data, strategist_page

BUSY = CTX | {"sc": 0.05, "vsc": 0.04, "red": 0.4, "passing": 0.3}
CODES = BEFORE["drivers"]
TEAM = {20: HARD}


def test_the_strategist_still_makes_the_choices_from_before_it_showed_its_numbers():
    crc = stops = 0
    for start in (SOFT, MEDIUM, HARD):
        pilot = Strategist(BUSY, STRATEGY, LAPS, US, TRAINED)

        def decide(view, pilot=pilot):
            nonlocal crc, stops
            choice = pilot(view)
            crc = zlib.crc32(np.asarray(choice, dtype=np.int8).tobytes(), crc)
            stops += int((choice != STAY).sum())
            return choice

        simulate(decide, BUSY, start)
    assert (stops, crc) == (2627, 4271478139)


# --- the AI on a real race ------------------------------------------------------------------------


def timing(run=0, ctx=BUSY):
    """One simulated race, as the timing of a real one."""
    views = [view for view, _ in recorded(ctx)[0]]
    return [
        {
            "clock": view.clock[:, run],
            "compound": view.kind[:, run],
            "age": view.age[:, run],
            "stops": view.stopped[:, run].astype(int),
            "two": np.zeros(len(CODES), dtype=bool),
            "status": int(view.neutral[run]),
        }
        for view in views
    ]


def race_of(live, ctx=BUSY):
    drivers = range(len(CODES))
    return {
        "year": 2024,
        "round": 1,
        "event": "Test Grand Prix",
        "before": BEFORE,
        "ctx": ctx,
        "live": live,
        "starts": dict.fromkeys(drivers, MEDIUM),
        "driven": dict.fromkeys(drivers, LAPS),
        "team": dict.fromkeys(drivers, TEAM),
        "best": dict.fromkeys(drivers, {22: HARD}),
        "finished": [d for d in drivers if d != 9],
    }


def test_the_reasons_numbers_are_the_ones_the_ai_compared(monkeypatch):
    asked = []

    class Watched(Strategist):
        def __call__(self, view):
            asked.append((view, super().__call__(view)[0]))
            return np.array([asked[-1][1]])

    monkeypatch.setattr(page, "make_ai", lambda *args: Watched(*args, TRAINED))
    found = 0
    for run in range(12):
        asked.clear()
        race = race_of(timing(run))
        stops = page.ai_stops(race, US)
        ai = Strategist(BUSY, STRATEGY, LAPS, US, TRAINED)
        called = [(view, choice) for view, choice in asked if choice != STAY]
        assert [stop["lap"] for stop in stops] == [view.lap for view, _ in called]
        for stop, (view, choice) in zip(stops, called, strict=True):
            kind, age = stop["from"], stop["age"]
            assert (stop["to"], kind, age) == (choice, view.kind[US, 0], view.age[US, 0])
            two = int((view.used > 0).sum() > 1)
            assert stop["stay"] == ai.table[view.lap + 1, two, kind, age + 1]
            assert stop["stop"] == ai.fresh[view.lap + 1, two, kind, choice]
            cheap = 1 if stop["flag"] == GREEN else TRAINED.cheap
            assert stop["price"] == pytest.approx(stop_price(BUSY, stop["flag"]) * cheap)
            price = stop["price"] + stop["extra"] - stop["held_up"] - stop["lean"]
            assert stop["total"] == pytest.approx(price)
            assert stop["stop"] + price < stop["stay"]
            said = [float(n) for n in re.findall(r"(\d+\.\d+)\xa0s\b", page.why(stop))]
            gain = abs(stop["stay"] - stop["stop"])
            known = [gain, *(stop[k] for k in ("price", "usual", "extra", "held_up", "lean"))]
            assert all(min(abs(n - value) for value in known) <= 0.0501 for n in said)
            assert stop["last_chance"] or any(abs(n - gain) <= 0.0501 for n in said)
            found += 1
    assert found >= 12


def test_the_reasons_numbers_include_the_ais_latest_doubts(monkeypatch):
    compared, differs = {}, False

    class Watched(Doubter):
        def to_go(self, view, two):
            stay, stop = super().to_go(view, two)
            compared.setdefault(view.lap, (stay[0], stop[0]))  # the first time is the decision
            return stay, stop

    assert type(page.make_ai(BUSY, STRATEGY, LAPS, US)) is Doubter
    monkeypatch.setattr(page, "make_ai", lambda *args: Watched(*args, TRAINED))
    told = Strategist(BUSY, STRATEGY, LAPS, US, TRAINED)
    for run in range(4):
        compared.clear()
        for stop in page.ai_stops(race_of(timing(run)), US):
            stay, rest = compared[stop["lap"]]
            assert (stop["stay"], stop["stop"]) == (stay, rest[stop["to"]])
            as_told = told.table[stop["lap"] + 1, :, stop["from"], stop["age"] + 1]
            differs |= bool((abs(stay - as_told) > 0.1).all())
    assert differs


STOP = {
    "from": MEDIUM,
    "to": HARD,
    "age": 15,
    "flag": GREEN,
    "stay": 130.0,
    "stop": 100.0,
    "price": 22.5,
    "usual": 22.5,
    "extra": 0.0,
    "held_up": 0.0,
    "lean": 0.4,
    "last_chance": False,
}


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (
            {},
            "After 15 laps on mediums: a stop costs 22.5 s, "
            "and new hards should win back 30.0 s by the flag.",
        ),
        (
            {"flag": SC, "price": 12.0},
            "Safety car: a stop costs 12.0 s instead of 22.5 s, "
            "and new hards should win back 30.0 s by the flag.",
        ),
        (
            {"flag": VSC, "price": 12.0, "stop": 117.5, "extra": 0.9, "held_up": 1.2},
            "Virtual safety car: a stop costs 12.0 s instead of 22.5 s, plus 0.9 s for traffic "
            "and lost places, and new hards should win back 12.5 s by the flag; "
            "the AI adds 1.2 s for getting out from behind a car, which tips it.",
        ),
        (
            {"stop": 107.7},
            "After 15 laps on mediums: a stop costs 22.5 s, and new hards should win back 22.3 s "
            "by the flag; the AI leans 0.4 s towards stopping, which tips it.",
        ),
        (
            {"stop": 109.0, "held_up": 1.2},
            "After 15 laps on mediums: a stop costs 22.5 s, and new hards should win back 21.0 s "
            "by the flag; the AI adds 1.2 s for getting out from behind a car and "
            "leans 0.4 s towards stopping, which tips it.",
        ),
        (  # the numbers of MAG in Australia 2024, which didn't add up at one decimal
            {"price": 23.262, "extra": 0.254, "stop": 107.666, "held_up": 1.206},
            "After 15 laps on mediums: a stop costs 23.26 s plus 0.25 s for traffic and lost "
            "places, and new hards should win back 22.33 s by the flag; "
            "the AI adds 1.21 s for getting out from behind a car, which tips it.",
        ),
        (
            {"flag": SC, "price": 12.0, "extra": 3.1},
            "Safety car: a stop costs 12.0 s instead of 22.5 s, plus 3.1 s for traffic and lost "
            "places, and new hards should win back 30.0 s by the flag.",
        ),
        (
            {"flag": RED, "price": 0.0},
            "Red flag: a stop costs no time, and new hards should win back 30.0 s by the flag.",
        ),
        (
            {"last_chance": True},
            "The rules ask for two compounds and this is the last chance to fit a second, "
            "so new hards go on whatever the stop costs.",
        ),
    ],
)
def test_the_reason_names_what_tipped_the_choice(change, says):
    assert page.why(STOP | change).replace("\xa0", " ") == says


def test_a_flag_that_changed_before_the_stop_is_not_called_current():
    stop = STOP | {"flag": VSC, "price": 12.0}
    assert page.why(stop, VSC) == page.why(stop)
    assert ", heard a lap late and already over: a stop" in page.why(stop, GREEN)
    assert ", heard a lap late and by then a safety car: a stop" in page.why(stop, SC)
    assert page.why(STOP, SC) == page.why(STOP)


# --- the real race --------------------------------------------------------------------------------


def laps_of(seconds, pits=None, total=6):
    """Laps of a small race: the time of every lap by driver, and the laps that end in the pits."""
    rows = []
    for driver, times in seconds.items():
        stint, clock = 1, 0.0
        for lap, time in enumerate(times, start=1):
            clock += time
            pit = lap in (pits or {}).get(driver, ())
            rows.append(
                {
                    "Driver": driver,
                    "LapNumber": lap,
                    "Time": pd.Timedelta(seconds=clock),
                    "LapTimeSeconds": time,
                    "Compound": "MEDIUM" if stint == 1 else "HARD",
                    "Stint": stint,
                    "TrackStatus": "1",
                    "PitInTime": pd.Timedelta(seconds=clock) if pit else pd.NaT,
                }
            )
            stint += pit
    return pd.DataFrame(rows)


def test_a_car_in_the_pits_keeps_its_place_and_gets_its_tyres_after_the_lap():
    laps = laps_of(
        {"AAA": [90.0] * 6, "BBB": [91.0, 91, 91, 110, 91, 91], "CCC": [92.0] * 6},
        pits={"BBB": [3]},
    )
    real = page.real_race(laps, ["AAA", "BBB", "CCC"])
    assert [[row[0] for row in rows] for rows in real["order"]] == [["AAA", "BBB", "CCC"]] * 3 + [
        ["AAA", "CCC", "BBB"]
    ] * 3
    assert real["order"][2][1] == ["BBB", 3.0, "HARD", 0, True]
    assert real["order"][3][2] == ["BBB", 23.0, "HARD", 1, False]
    assert real["stints"]["BBB"] == [["MEDIUM", 1, 3], ["HARD", 4, 6]]
    assert real["out"] == {}


def test_lapped_cars_stay_and_retired_cars_leave_after_their_last_full_lap():
    laps = laps_of({"AAA": [90.0] * 6, "SLO": [112.0] * 5, "OUT": [91.0] * 2})
    real = page.real_race(laps, ["AAA", "SLO", "OUT", "DNS"])
    assert real["out"] == {"OUT": 2, "DNS": 0}
    assert [len(rows) for rows in real["order"]] == [3, 3, 2, 2, 2, 2]
    assert real["order"][2][1][1] == 66.0
    assert real["order"][4][1][1] == real["order"][5][1][1] == "+1 lap"


def test_a_lapped_car_whose_last_lap_has_no_time_still_finished():
    laps = laps_of({"AAA": [90.0] * 6, "SLO": [112.0] * 5, "OUT": [112.0] * 5})
    laps["Sector3"] = 30.0
    last = laps["LapNumber"].eq(5)
    laps.loc[last & laps["Driver"].ne("AAA"), "LapTimeSeconds"] = np.nan
    laps.loc[last & laps["Driver"].eq("OUT"), "Sector3"] = np.nan
    real = page.real_race(laps, ["AAA", "SLO", "OUT"])
    assert real["out"] == {"OUT": 4}
    assert real["order"][5][1][:2] == ["SLO", "+1 lap"]


def test_a_set_the_feed_never_named_stays_unknown():
    laps = laps_of({"AAA": [90.0] * 6}, pits={"AAA": [2]})
    laps.loc[laps["Stint"] == 2, "Compound"] = None
    assert page.stints(laps)["AAA"] == [["MEDIUM", 1, 2], ["UNKNOWN", 3, 6]]


def test_why_the_team_is_missing():
    saved = race_of([]) | {"finished": [], "driven": {0: LAPS, 1: LAPS - 9}}
    real = {"out": {CODES[2]: 30}}
    assert "9 laps down" in strategist_page.no_team(saved, real, CODES[1])
    assert "retired after 30 laps" in strategist_page.no_team(saved, real, CODES[2])
    saved["team"][0] = {1: HARD}
    assert "can't run" in strategist_page.no_team(saved, real, CODES[0])


def test_a_lap_shows_its_worst_flag_even_if_it_ended_under_another():
    laps = laps_of({"AAA": [90.0] * 6, "BBB": [91.0] * 6})
    status = {1: "1254", 2: "41", 4: "26", 5: "64"}
    laps["TrackStatus"] = laps["LapNumber"].map(status).fillna("1")
    assert page.flags(laps) == [[RED, 1, 1], [SC, 2, 2], [VSC, 4, 4], [SC, 5, 5]]
    assert page.ends(laps) == [SC, GREEN, GREEN, VSC, SC, GREEN]


# --- your stops against the AI's ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stops", "says"),
    [
        ([(20, HARD)], None),
        ([(25, HARD), (10, SOFT)], None),
        ([(1, HARD)], "Stop 1 needs a lap from 2 to 39."),
        ([(20, HARD), (40, SOFT)], "Stop 2 needs a lap from 2 to 39."),
        ([(20, HARD), (20, SOFT)], "Stops 1 and 2 are both on lap 20. Move one."),
        ([(20, MEDIUM)], "Your plan only uses mediums."),
        ([(9, HARD), (18, HARD), (27, HARD)], "Your plan uses 3 sets of hards"),
        ([(9, HARD), (18, MEDIUM), (20, MEDIUM), (27, MEDIUM)], "Your plan uses 4 sets of mediums"),
    ],
)
def test_the_plan_check_names_what_the_simulator_cannot_run(stops, says):
    problem = page.plan_problem(stops, MEDIUM, LAPS)
    assert problem is None if says is None else problem.startswith(says)


def test_the_plan_check_agrees_with_the_simulator():
    """What the check lets through, the simulator runs as written."""
    for stops in ([(2, HARD)], [(39, SOFT)], [(5, HARD), (10, HARD), (20, SOFT), (30, SOFT)]):
        assert page.plan_problem(stops, MEDIUM, LAPS) is None
        fitted = {}
        plan = FixedPlan(dict(stops))

        def decide(view, plan=plan, fitted=fitted):
            running = np.isfinite(view.clock[US])
            fitted[view.lap] = (view.used[:, running].T, running.any())
            return plan(view)

        simulate(decide)
        sets, _ = fitted[max(fitted)]
        want = np.bincount([MEDIUM, *(k for lap, k in stops if lap < max(fitted))], minlength=3)
        assert (sets == want).all()


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(page, "RUNS", RUNS)
    return race_of([])


def test_everyone_gets_the_same_luck_so_the_teams_own_stops_give_the_teams_result(small):
    others = page.rivals(small, US)
    yours = page.finishes(small, US, FixedPlan(dict(TEAM)))
    assert list(others) == ["ai", "best", "team"]
    assert np.array_equal(yours, others["team"])
    duel = page.against(yours, others["team"])
    assert duel == {"ahead": 0, "level": RUNS, "behind": 0, "gain": 0.0, "winner": None}
    assert np.array_equal(others["ai"], page.rivals(small, US)["ai"])
    assert "team" not in page.rivals(small, 9)


def test_a_win_takes_more_than_luck():
    def winner(gains):
        return page.against(np.zeros(len(gains)), np.array(gains, dtype=float))["winner"]

    assert winner([1.0, 2.0] * 50) == "you"
    assert winner([-1.0, -2.0] * 50) == "them"
    assert winner([5.0, -5.0, 1.0, 0.0] * 5) is None
    assert winner([9.0] * 30 + [-1.0] * 70) is None  # ahead on average, behind in most races


def test_a_saved_race_comes_back_the_same(small, tmp_path):
    small["ai"] = {US: page.ai_stops(race_of(timing()), US)}
    page.save(small, tmp_path)
    back = page.load(2024, 1, tmp_path)
    assert back["ai"] == small["ai"] and back["team"] == small["team"]
    assert np.array_equal(page.rivals(back, US)["ai"], page.rivals(small, US)["ai"])
    text = (tmp_path / "2024-1.json").read_text()
    page.save(small, tmp_path)
    assert (tmp_path / "2024-1.json").read_text() == text


# --- every state of the page ----------------------------------------------------------------------


@pytest.fixture
def app(monkeypatch, tmp_path):
    """The page on one made-up race: D5 finished, D9 stopped after 12 laps."""
    saved = race_of(timing())
    saved["ai"] = {driver: page.ai_stops(saved, driver) for driver in saved["starts"]}
    page.save(saved, tmp_path)
    times = {code: [90 + i / 10] * LAPS for i, code in enumerate(CODES)} | {"D9": [91.0] * 12}
    loaded = SimpleNamespace(
        year=2024,
        round_number=1,
        drivers=CODES,
        laps=laps_of(times, pits={"D5": [20]}),
        driver_styles={code: {"color": "#3671C6"} for code in CODES},
        compound_colors={"SOFT": "#FF3333", "MEDIUM": "#FFD12E", "HARD": "#FFFFFF"},
    )
    rounds = pd.DataFrame(
        {"Year": 2024, "Round": [1], "EventName": ["Test Grand Prix"], "Session": [races.RACE]}
    )
    monkeypatch.setattr(page, "RUNS", 40)
    monkeypatch.setattr(page, "index", lambda: {"2024-1": page.READY})
    monkeypatch.setattr(page, "race_file", lambda y, r, folder=tmp_path: tmp_path / f"{y}-{r}.json")
    monkeypatch.setattr(data, "bundle_version", lambda: "test")
    monkeypatch.setattr(data, "bundled_sessions", lambda version: rounds)
    monkeypatch.setattr(data, "race", lambda *args: loaded)
    monkeypatch.setattr(data, "venue_facts", lambda *args: [])
    monkeypatch.setattr(strategist_page, "bundled_season", lambda *args: None)
    frames = []
    monkeypatch.setattr(strategist_page.st, "iframe", frames.append)
    for cached in ("prepared", "rivals", "real_race"):
        getattr(strategist_page, cached).clear()

    def script():
        from views import strategist_page

        strategist_page.render()

    def start(who="D5", before=None):
        test = AppTest.from_function(script, default_timeout=60)
        if before:
            test.session_state[strategist_page.LAST_DRIVER] = before
        test.query_params["who"] = who
        test.run()
        assert not test.exception
        return test

    start.frames = frames
    return start


def words(test):
    shown = [*test.markdown, *test.info, *test.caption, *test.error]
    return " ".join([*(e.value for e in shown), *(e.proto.body for e in test.get("html"))])


def press(test, label):
    next(button for button in test.button if button.label == label).click()
    test.run()
    assert not test.exception


def test_before_any_export_the_page_says_how_to_make_one(app, monkeypatch):
    monkeypatch.setattr(page, "index", dict)
    test = app()
    assert "No races are prepared yet" in words(test)
    assert test.code[0].value == strategist_page.COMMAND


@pytest.mark.parametrize(
    ("status", "says"),
    [(page.WET, "it was wet"), (page.NO_TYRES, "tyre data is missing"), (page.WAITING, "ready")],
)
def test_a_race_without_an_ai_says_why(app, monkeypatch, status, says):
    monkeypatch.setattr(page, "index", lambda: {"2024-1": status})
    test = app()
    assert says in words(test)
    assert not test.button and not app.frames


def test_the_player_gets_the_whole_real_race_and_the_ais_reasons(app):
    app()
    html = app.frames[-1]
    shown = json.JSONDecoder().raw_decode(html.split("const RACE = ")[1])[0]
    assert shown["who"] == "D5" and len(shown["order"]) == shown["total"] == LAPS
    assert shown["lanes"]["team"] == [["MEDIUM", 1, 20], ["HARD", 21, LAPS]]
    assert len(shown["why"]) == len(shown["lanes"]["ai"]) - 1
    assert shown["out"] == {"D9": 12}


def test_your_first_plan_is_the_teams_and_running_it_gives_the_teams_result(app):
    test = app()
    assert strategist_page.PROOF in words(test)
    assert [box.value for box in test.number_input] == [20]
    assert 'class="verdict"' not in words(test)
    assert 'role="status"' in words(test)  # there before the result, so that it's read out
    press(test, "Run 1,000 races")
    shown = words(test)
    assert 'class="verdict"' in shown and strategist_page.PROOF in shown
    assert shown.count("You against") == 3
    value = {
        who: re.search(rf'class="{who}".*?data-to="([\d.]+)"', shown)[1] for who in ("you", "team")
    }
    assert value["you"] == value["team"]
    counted = re.findall(r'class="sr">([\d.]+)</span><span aria-hidden="true" data-to', shown)
    assert len(counted) == 4  # a screen reader gets the final numbers, never the counting ones
    test.number_input[0].set_value(25).run()
    assert "You changed your plan" in words(test)
    test.number_input[0].set_value(20).run()
    assert "You changed your plan" not in words(test)


def test_a_plan_the_simulator_cannot_run_switches_the_button_off(app):
    test = app()
    test.session_state["race:beat:D5:tyre0:2024:1"] = MEDIUM
    test.run()
    assert "Your plan only uses mediums." in words(test)
    assert test.button[0].disabled


def test_a_retired_driver_plays_without_the_team(app):
    test = app("D9")
    shown = words(test)
    assert "D9 retired after 12 laps" in shown and "one stop at half distance" in shown
    press(test, "Run 1,000 races")
    assert words(test).count("You against") == 2


def test_a_failed_load_and_a_failed_run_can_be_tried_again(app, monkeypatch):
    works = data.race

    def fails(*args, **kwargs):
        raise OSError("no connection")

    monkeypatch.setattr(data, "race", fails)
    test = app()
    assert "Couldn't load this race" in words(test)
    monkeypatch.setattr(data, "race", works)
    press(test, "Try again")
    assert "Couldn't load" not in words(test)

    test.number_input[0].set_value(25).run()
    finishes = page.finishes
    monkeypatch.setattr(page, "finishes", fails)
    press(test, "Run 1,000 races")
    assert "The races didn't finish" in words(test)
    monkeypatch.setattr(page, "finishes", finishes)
    press(test, "Try again")
    assert "didn't finish" not in words(test) and 'class="verdict"' in words(test)
    assert test.number_input[0].value == 25


def test_a_damaged_list_of_races_counts_as_none(tmp_path):
    (tmp_path / "index.json").write_text('{"2024-1": "rea')
    assert page.index(tmp_path) == {}


def test_the_driver_you_picked_stays_when_the_race_changes(app):
    assert app("D5", before="D7").selectbox[0].value == "D7"
    test = app("D5", before="D99")  # not in this race: the stand-in isn't saved as your choice
    assert test.selectbox[0].value == "D5"
    assert test.session_state[strategist_page.LAST_DRIVER] == "D99"
    test.selectbox[0].select("D7").run()
    assert test.session_state[strategist_page.LAST_DRIVER] == "D7"


def test_the_app_starts_without_scikit_learn():
    """The live app has only requirements.txt, and one missing package takes down every page."""
    code = "import sys; sys.modules['sklearn'] = None; import views.pages"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, timeout=60)
