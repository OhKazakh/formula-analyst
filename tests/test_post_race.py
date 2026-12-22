import json
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import post_race
from src import races, seasons

NOW = pd.Timestamp("2026-12-07")
EVENT = "Test Grand Prix"
POST = {"text": "Won.", "link": f"{post_race.APP}?season=2026&race=x", "alt": "Card", "image": b"i"}


def results(rows):
    columns = ["Driver", "Name", "Grid", "Position", "Classified"]
    return pd.DataFrame(rows, columns=columns).assign(Round=3, Session="Race")


@pytest.fixture
def saved(tmp_path, monkeypatch):
    path = tmp_path / "2026" / "03-test-grand-prix"
    path.mkdir(parents=True)
    (path / "race.json").write_text(json.dumps({"year": 2026, "round": 3, "event": EVENT}))
    schedule = pd.DataFrame(
        {"Round": [3], "EventName": [EVENT], "Date": [pd.Timestamp("2026-12-06 13:00")]}
    )
    season = seasons.Season(2026, schedule, results([("VER", "Max Verstappen", 1, 1, True)]))
    monkeypatch.setattr(seasons, "saved_seasons", lambda root: [2026])
    monkeypatch.setattr(seasons, "load_season", lambda year, root: season)
    monkeypatch.setattr(post_race, "build", lambda year, event, root: POST)
    return tmp_path


class Client:
    me = SimpleNamespace(did="did:me")

    def __init__(self, links=(), fails=False):
        self.sent, self.fails = [], fails
        facets = [SimpleNamespace(features=[SimpleNamespace(uri=link)]) for link in links]
        post = SimpleNamespace(record=SimpleNamespace(facets=facets))
        self.feed = [SimpleNamespace(post=post)]

    def get_author_feed(self, did, limit):
        return SimpleNamespace(feed=self.feed)

    def send_image(self, **post):
        if self.fails:
            raise ConnectionError
        self.sent.append(post)


class RichText:
    def text(self, text):
        self.parts = [text]
        return self

    def link(self, text, url):
        self.parts.append((text, url))
        return self


def run(root, live, client):
    connect = lambda: (client, RichText())  # noqa: E731
    return post_race.run(root, root / "out", live, NOW, connect=connect)


def test_dry_run_saves_the_post_and_sends_nothing(saved):
    client = Client()
    assert run(saved, False, client).startswith("Dry run")
    assert (saved / "out" / "post.png").read_bytes() == b"i"
    assert "Alt text: Card" in (saved / "out" / "post.txt").read_text()
    assert not client.sent
    assert not (saved / "posted.json").exists()


def test_a_race_is_posted_once_with_a_clickable_link(saved):
    client = Client()
    run(saved, True, client)
    assert run(saved, True, client) == "Nothing to post."
    assert len(client.sent) == 1
    assert client.sent[0]["text"].parts[1] == ("formula-analyst.streamlit.app", POST["link"])
    assert client.sent[0]["image_alt"] == "Card"
    assert post_race.posted(saved) == ["2026/test-grand-prix"]


def test_a_failed_post_is_not_recorded(saved):
    with pytest.raises(ConnectionError):
        run(saved, True, Client(fails=True))
    assert post_race.next_race(saved, NOW) == (2026, EVENT)


def test_a_post_that_was_never_recorded_is_not_repeated(saved):
    client = Client(links=[POST["link"]])
    run(saved, True, client)
    assert not client.sent
    assert post_race.posted(saved) == ["2026/test-grand-prix"]


def test_an_old_race_is_skipped(saved):
    assert post_race.next_race(saved, NOW + pd.Timedelta(days=30)) is None


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (
            [("VER", "Max Verstappen", 1, 1, True), ("NOR", "Lando Norris", 0, 2, True)],
            "Max Verstappen won the 2026 Test Grand Prix from pole.\n\n"
            "Biggest mover: Norris, up 1 place from the pit lane to P2.",
        ),
        (
            [("VER", "Max Verstappen", 3, 1, True), ("NOR", "Lando Norris", 1, 2, True)],
            "Max Verstappen won the 2026 Test Grand Prix from P3.\n\n"
            "Nobody gained more: up 2 places.",
        ),
        (
            [("VER", "Max Verstappen", 1, 1, True), ("NOR", "Lando Norris", 3, 2, False)],
            "Max Verstappen won the 2026 Test Grand Prix from pole.",
        ),
    ],
)
def test_post_text(monkeypatch, rows, expected):
    # The third driver starts last, so a pit-lane start counts from P3.
    rows = [*rows, ("LEC", "Charles Leclerc", 2, 3, True)]
    monkeypatch.setattr(post_race, "tyre_fact", lambda laps, winner: "")
    race = SimpleNamespace(year=2026, event=EVENT, laps=pd.DataFrame())
    assert post_race.post_text(race, results(rows)) == expected


@pytest.mark.parametrize(
    ("stops", "compounds", "expected"),
    [
        ([14, 34], ("SOFT", "MEDIUM", "SOFT"), "2 stops (laps 14, 34), soft to medium to soft."),
        ([14], ("SOFT", "HARD"), "1 stop (lap 14), soft to hard."),
        ([], ("SOFT", "HARD"), "The winner's tyres: soft to hard."),
        ([14], ("SOFT", "UNKNOWN"), ""),
    ],
)
def test_tyre_fact(monkeypatch, stops, compounds, expected):
    table = pd.DataFrame({"Driver": ["VER"] * len(stops), "Lap": stops})
    monkeypatch.setattr(post_race.strategy, "pit_stops", lambda laps: table)
    monkeypatch.setattr(post_race.strategy, "driver_plan", lambda laps, driver: (compounds, ()))
    assert post_race.tyre_fact(pd.DataFrame(), "VER").endswith(expected)


def test_race_key_matches_the_app_link():
    assert post_race.race_key(2026, "São Paulo Grand Prix").endswith(
        races.slugify("São Paulo Grand Prix")
    )
