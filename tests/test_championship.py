import pandas as pd
import pytest

from src import championship


def result(round_number, driver, position, points, session="Race", classified=True):
    return {
        "Round": round_number,
        "Session": session,
        "Driver": driver,
        "Name": f"Driver {driver}",
        "Team": "Team",
        "Position": position,
        "Classified": classified,
        "Points": points,
    }


@pytest.fixture
def results() -> pd.DataFrame:
    return pd.DataFrame(
        [
            result(1, "AAA", 1, 25.0),
            result(1, "BBB", 2, 18.0),
            result(1, "CCC", 3, 15.0),
            result(2, "BBB", 1, 25.0),
            result(2, "AAA", 2, 18.0),
            result(2, "CCC", 3, 15.0),
            result(2, "AAA", 1, 8.0, session="Sprint"),
        ]
    )


def test_standings_sum_race_and_sprint_points(results):
    table = championship.standings(results, after_round=2)

    assert table["Driver"].tolist() == ["AAA", "BBB", "CCC"]
    assert table["Points"].tolist() == [51.0, 43.0, 30.0]
    assert table["Wins"].tolist() == [1, 1, 0]


def test_standings_after_an_earlier_round(results):
    table = championship.standings(results, after_round=1)

    assert table["Points"].tolist() == [25.0, 18.0, 15.0]


def test_countback_ignores_unclassified_finishes():
    results = pd.DataFrame(
        [
            result(1, "AAA", 14, 0.0),
            result(2, "AAA", 15, 0.0),
            result(1, "BBB", 14, 0.0),
            result(2, "BBB", 14, 0.0, classified=False),
        ]
    )

    assert championship.standings(results, after_round=2)["Driver"].tolist() == ["AAA", "BBB"]


@pytest.mark.parametrize(
    ("year", "sprint", "expected"),
    [(2018, False, 25), (2021, True, 29), (2024, True, 34), (2025, True, 33), (2025, False, 25)],
)
def test_max_round_points(year, sprint, expected):
    assert championship.max_round_points(year, sprint) == expected


@pytest.mark.parametrize(
    ("year", "sprint", "expected"), [(2018, False, 43), (2021, True, 49), (2024, True, 59)]
)
def test_a_team_can_score_a_one_two(year, sprint, expected):
    assert championship.max_round_points(year, sprint, cars=2) == expected


def test_remaining_points_counts_rounds_after_the_cutoff():
    schedule = pd.DataFrame({"Round": [1, 2, 3], "Sprint": [False, True, False]})

    assert championship.remaining_points(schedule, 2025, after_round=1) == 33 + 25


def test_title_contenders_compare_maximum_with_leader(results):
    table = championship.standings(results, after_round=2)

    contenders = championship.title_contenders(table, remaining=10, races=1)

    assert contenders["CanWin"].tolist() == [True, True, False]
    assert contenders["Maximum"].tolist() == [61.0, 53.0, 40.0]


def test_points_heatmap_includes_totals(results):
    schedule = pd.DataFrame({"Round": [1, 2], "EventName": ["Alpha Grand Prix", "Beta Grand Prix"]})

    figure = championship.points_heatmap(results, schedule, ["AAA", "BBB", "CCC"], upto_round=2)

    rounds, totals = figure.data
    assert list(rounds.x) == ["Alpha", "Beta"]
    assert totals.z.ravel().tolist() == [51.0, 43.0, 30.0]
    assert "Sprint P1" in rounds.customdata[0][1]


def test_progression_figure_is_cumulative(results):
    schedule = pd.DataFrame({"Round": [1, 2], "EventName": ["Alpha Grand Prix", "Beta Grand Prix"]})
    styles = {"BBB": {"color": "#123456", "linestyle": "dashed"}}

    figure = championship.progression_figure(results, schedule, ["AAA", "BBB"], styles, 2)

    first, second = figure.data
    assert list(first.y) == [25.0, 51.0]
    assert (second.line.color, second.line.dash) == ("#123456", "dash")


OFFICIAL = pd.DataFrame(
    {
        "Round": [1, 1, 2, 2],
        "Team": ["Red", "Blue", "Red", "Blue"],
        "Position": [1, 2, 2, 1],
        "Points": [43.0, 15.0, 58.0, 63.0],
        "Wins": [1, 0, 1, 1],
    }
)


def test_team_standings_use_the_latest_official_round():
    assert championship.team_standings(OFFICIAL, 2)["Team"].tolist() == ["Blue", "Red"]
    assert championship.team_standings(OFFICIAL, 1)["Points"].tolist() == [43.0, 15.0]
    assert championship.team_standings(OFFICIAL, 0).empty


def test_standings_change_counts_points_and_places():
    change = championship.standings_change(
        championship.team_standings(OFFICIAL, 2), championship.team_standings(OFFICIAL, 1), "Team"
    ).set_index("Team")

    assert change["Gained"].to_dict() == {"Blue": 48.0, "Red": 15.0}
    assert change["Moved"].to_dict() == {"Blue": 1, "Red": -1}


def test_team_colours_and_penalties_come_from_the_drivers(results):
    teams = results.assign(Team=results["Driver"].map({"AAA": "Red", "BBB": "Red", "CCC": "Blue"}))
    styles = {"AAA": {"color": "#ff0000"}, "CCC": {"color": "#0000ff"}}
    official = pd.DataFrame(
        {
            "Round": [2, 2],
            "Team": ["Red", "Blue"],
            "Position": [1, 2],
            "Points": [84.0, 20.0],
            "Wins": [2, 0],
        }
    )

    assert championship.team_colors(teams, styles) == {"Red": "#ff0000", "Blue": "#0000ff"}
    assert championship.penalties(official, teams, 2) == {"Red": -10.0, "Blue": -10.0}


def test_team_charts_add_up_both_cars(results):
    schedule = pd.DataFrame({"Round": [1, 2], "EventName": ["Alpha Grand Prix", "Beta Grand Prix"]})
    teams = results.assign(Team=results["Driver"].map({"AAA": "Red", "BBB": "Red", "CCC": "Blue"}))

    heatmap = championship.points_heatmap(teams, schedule, ["Red", "Blue"], 2, by="Team")
    progression = championship.team_progression_figure(
        OFFICIAL, schedule, ["Red", "Blue"], {"Red": "#ff0000"}, 2
    )

    rounds, totals = heatmap.data
    assert totals.z.ravel().tolist() == [94.0, 30.0]
    assert rounds.customdata[0][0] == "Race P1, P2"
    assert list(progression.data[0].y) == [43.0, 58.0]
    assert progression.data[0].line.color == "#ff0000"


def standings_after(points: dict[str, float]) -> pd.DataFrame:
    ranked = sorted(points.items(), key=lambda item: -item[1])
    return pd.DataFrame(
        {
            "Position": range(1, len(ranked) + 1),
            "Driver": [driver for driver, _ in ranked],
            "Name": [f"Driver {driver}" for driver, _ in ranked],
            "Team": "Team",
            "Points": [float(score) for _, score in ranked],
            "Wins": 0,
        }
    )


FIVE_ROUNDS = pd.DataFrame({"Round": [1, 2, 3, 4, 5], "Sprint": [False] * 5})
HISTORY = {
    1: standings_after({"AAA": 25, "BBB": 18, "CCC": 15, "DDD": 0}),
    2: standings_after({"AAA": 50, "BBB": 36, "CCC": 30, "DDD": 10}),
    3: standings_after({"AAA": 70, "BBB": 60, "CCC": 40, "DDD": 10}),
}


def test_title_outlook_explains_what_each_driver_needs():
    outlook = championship.title_outlook(HISTORY, FIVE_ROUNDS, 2025, 3, "Driver")

    assert outlook["Status"].tolist() == ["Leader", "In the fight", "In the fight", "Out"]
    assert outlook["Needed"].tolist()[1:3] == [11.0, 31.0]
    # Two wins give BBB 110, more than AAA's 106 from two second places.
    assert outlook["InControl"].tolist()[1:3] == [True, False]
    assert outlook["Blocker"].iloc[2] == "AAA"
    assert outlook["OutSince"].iloc[3] == 3
    assert outlook["Clinch"].iloc[0] == 4


def test_title_outlook_after_the_final_round():
    history = HISTORY | {
        4: standings_after({"AAA": 95, "BBB": 78, "CCC": 55, "DDD": 10}),
        5: standings_after({"AAA": 113, "BBB": 103, "CCC": 70, "DDD": 10}),
    }

    outlook = championship.title_outlook(history, FIVE_ROUNDS, 2025, 5, "Driver")

    assert outlook["Status"].tolist() == ["Champion", "", "", ""]
    assert outlook["Clinch"].iloc[0] == 5


def test_runner_up_points_leave_the_top_places_to_someone_else():
    schedule = pd.DataFrame({"Round": [1, 2], "Sprint": [True, False]})

    assert championship.runner_up_points(schedule, 2025, after_round=0) == 18 + 7 + 18
    assert championship.runner_up_points(schedule, 2025, after_round=0, cars=2) == 27 + 11 + 27


def test_title_outlook_spells_out_the_margins():
    outlook = championship.title_outlook(HISTORY, FIVE_ROUNDS, 2025, 3, "Driver")

    # Winning both remaining races, BBB still needs AAA on 39 points or fewer.
    assert outlook["Allowed"].tolist()[1:3] == [39.0, 19.0]
    assert outlook["Short"].iloc[3] == 10.0
    # AAA settles it next time out by beating BBB by 16 or more, unless CCC gains 5 or more.
    assert championship.clinch_next(outlook, FIVE_ROUNDS, 2025, 3) == {1: -15.0, 2: 5.0}


@pytest.mark.parametrize(("points", "races", "place"), [(1, 5, None), (10, 5, 9), (2, 1, 9)])
def test_best_finish_that_stays_under_a_points_limit(points, races, place):
    assert championship.best_finish(points, races) == place


def replays(finishes: dict[int, list[str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            result(round_number, driver, place, float(championship.RACE_POINTS[place - 1]))
            for round_number, drivers in finishes.items()
            for place, driver in enumerate(drivers, start=1)
        ]
    )


def test_title_chances_replay_recent_races():
    # BBB has beaten AAA by 7 points in each of the last ten races and trails by 5.
    results = replays({round_number: ["BBB", "AAA"] for round_number in range(1, 11)})
    table = pd.DataFrame({"Driver": ["AAA", "BBB"], "Points": [100.0, 95.0]})
    schedule = pd.DataFrame({"Round": range(1, 12), "Sprint": False})

    chances = championship.title_chances(results, table, schedule, 2025, 10, "Driver")
    finished = championship.title_chances(results, table, schedule[:-1], 2025, 10, "Driver")

    assert chances.to_dict() == {"AAA": 0.0, "BBB": 1.0}
    assert finished.to_dict() == {"AAA": 1.0, "BBB": 0.0}


def test_title_chances_leave_out_drivers_who_stopped_racing():
    # CCC won nine of the last ten races but missed the latest one.
    finishes = {round_number: ["CCC", "BBB", "AAA"] for round_number in range(1, 10)}
    results = replays(finishes | {10: ["BBB", "AAA"]})
    table = pd.DataFrame({"Driver": ["AAA", "CCC", "BBB"], "Points": [100.0, 99.0, 95.0]})
    schedule = pd.DataFrame({"Round": range(1, 12), "Sprint": False})

    chances = championship.title_chances(results, table, schedule, 2025, 10, "Driver")

    assert chances["CCC"] == 0
    # AAA stays ahead when a race CCC won is replayed, BBB when the latest one is.
    assert chances["AAA"] == pytest.approx(0.9, abs=0.02)
    assert chances.sum() == pytest.approx(1)
    assert chances.equals(championship.title_chances(results, table, schedule, 2025, 10, "Driver"))


def test_title_chances_wait_for_ten_races(results):
    table = championship.standings(results, 2)
    schedule = pd.DataFrame({"Round": range(1, 6), "Sprint": False})

    assert championship.title_chances(results, table, schedule, 2025, 2, "Driver").empty


def test_season_points_adds_up_rounds_and_marks_missed_ones():
    results = pd.DataFrame(
        {
            "Round": [1, 1, 2, 3, 3],
            "Name": ["A", "B", "B", "A", "A"],
            "Points": [25.0, 18.0, 25.0, 8.0, 10.0],
        }
    )
    table = championship.season_points(results, "A", 3)

    assert table["Round"].tolist() == [1, 2, 3]
    assert table["Points"].fillna(-1).tolist() == [25, -1, 18]
    assert table["Total"].tolist() == [25, 25, 43]
    assert championship.season_points(results, "A", 1)["Total"].tolist() == [25]


def test_export_table_has_plain_values_and_title_odds():
    outlook = pd.DataFrame(
        {
            "Position": [1, 2],
            "Driver": ["AAA", "BBB"],
            "Name": ["A", "B"],
            "Team": ["X", "Y"],
            "Points": [50.0, 40.0],
            "Gap": [0.0, 10.0],
            "Wins": [2, 0],
            "Status": ["Leader", "In the fight"],
            "CanWin": [True, True],
        }
    )
    table = championship.export_table(outlook, pd.Series({"BBB": 0.2, "AAA": 0.8}), "Driver")
    assert table.columns.tolist()[-3:] == ["Wins", "Status", "TitleChance"]
    assert table["TitleChance"].tolist() == [0.8, 0.2]

    teams = championship.export_table(outlook, pd.Series(dtype=float), "Team")
    assert "Driver" not in teams.columns
    assert teams["TitleChance"].isna().all()


def test_a_rival_can_take_the_fastest_laps_while_finishing_second():
    tables = {3: standings_after({"AAA": 70, "BBB": 57})}

    # Two wins take BBB to 107; two second places take AAA to 106, or 108 with fastest laps.
    before = championship.title_outlook(tables, FIVE_ROUNDS, 2025, 3, "Driver")
    fastest_lap = championship.title_outlook(tables, FIVE_ROUNDS, 2024, 3, "Driver")

    assert before["InControl"].iloc[1]
    assert not fastest_lap["InControl"].iloc[1]


def test_a_tie_that_countback_rules_out_ends_the_title_race():
    tables = {
        3: standings_after({"AAA": 100, "BBB": 50}).assign(Wins=[3, 0]),
        4: standings_after({"AAA": 100, "BBB": 75}).assign(Wins=[3, 1]),
    }

    outlook = championship.title_outlook(tables, FIVE_ROUNDS, 2025, 4, "Driver")
    level = {4: tables[4].assign(Wins=[2, 1])}

    assert outlook["Status"].tolist() == ["Champion", "Out"]
    assert (outlook["Clinch"].iloc[0], outlook["OutSince"].iloc[1]) == (3, 3)
    assert championship.title_outlook(level, FIVE_ROUNDS, 2025, 4, "Driver")["CanWin"].all()


@pytest.mark.parametrize(
    ("points", "wins", "gain"),
    [((90, 90), (9, 8), 1.0), ((90, 78), (7, 7), 12.0), ((90, 78), (9, 7), 13.0)],
)
def test_a_tie_at_the_last_race_goes_to_the_leader_with_more_wins(points, wins, gain):
    table = standings_after(dict(zip(("AAA", "BBB"), points, strict=True))).assign(Wins=wins)
    outlook = championship.title_outlook({4: table}, FIVE_ROUNDS, 2025, 4, "Driver")

    assert championship.clinch_next(outlook, FIVE_ROUNDS, 2025, 4) == {1: gain}


def test_replay_frames_follow_the_standings_round_by_round():
    results = pd.DataFrame(
        {
            "Round": [1, 1, 2, 2],
            "Session": "Race",
            "Driver": ["VER", "NOR", "NOR", "VER"],
            "Name": ["M V", "L N", "L N", "M V"],
            "Team": "T",
            "Position": [1, 2, 1, 3],
            "Classified": True,
            "Points": [25.0, 18.0, 25.0, 15.0],
        }
    )
    schedule = pd.DataFrame({"Round": [1, 2], "EventName": ["A", "B"]})

    frames = championship.replay_frames(results, schedule, 2)

    assert [frame["event"] for frame in frames] == ["A", "B"]
    assert [driver for driver, _ in frames[0]["order"]] == ["VER", "NOR"]
    assert frames[1]["order"] == [["NOR", 43.0], ["VER", 40.0]]
    assert len(championship.replay_frames(results, schedule, 1)) == 1
