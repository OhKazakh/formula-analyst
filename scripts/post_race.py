"""Post the latest race's summary to Bluesky, once. A dry run unless BLUESKY_POST is 1."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from src import analysis, races, seasons, strategy
from src.trivia import PIT_LANE, from_grid
from views import summary_image
from views.race import podium
from views.text import plural, surname

APP = "https://formula-analyst.streamlit.app/"
RECORD = "posted.json"
# An older race is history, not news: this keeps the first run off the whole archive.
FRESH = pd.Timedelta(days=7)
MAX_TEXT = 300
MAX_IMAGE = 1_000_000


def posted(root: Path) -> list[str]:
    path = root / RECORD
    return json.loads(path.read_text()) if path.exists() else []


def race_key(year: int, event: str) -> str:
    return f"{year}/{races.slugify(event)}"


def next_race(root: Path, now: pd.Timestamp) -> tuple[int, str] | None:
    """The newest saved race, unless it's old, already posted or has no official result yet."""
    saved = races.saved_races(root)
    if saved.empty:
        return None
    latest = saved.sort_values(["Year", "Round"]).iloc[-1]
    year, event = int(latest["Year"]), str(latest["EventName"])
    if race_key(year, event) in posted(root) or year not in seasons.saved_seasons(root):
        return None
    season = seasons.load_season(year, root)
    if latest["Round"] not in season.completed_rounds:
        return None
    start = season.schedule.set_index("Round")["Date"][latest["Round"]]
    return (year, event) if now - start <= FRESH else None


def tyre_fact(laps: pd.DataFrame, winner: str) -> str:
    stops = strategy.pit_stops(laps)
    stop_laps = stops.loc[stops["Driver"] == winner, "Lap"].tolist()
    compounds = strategy.driver_plan(laps, winner)[0]
    if not compounds or analysis.UNKNOWN_COMPOUND in compounds:
        return ""
    tyres = " to ".join(compounds).lower()
    if stop_laps and len(stop_laps) == len(compounds) - 1:
        when = "lap" if len(stop_laps) == 1 else "laps"
        listed = ", ".join(map(str, stop_laps))
        return f"The winning strategy: {plural(len(stop_laps), 'stop')} ({when} {listed}), {tyres}."
    # Tyres changed under a red flag aren't a stop, so the count would mislead.
    return f"The winner's tyres: {tyres}."


def post_text(race: races.Race, results: pd.DataFrame) -> str:
    """The post without its link. `results` are this race's official ones."""
    finished = results[results["Classified"]].sort_values("Position")
    winner = finished.iloc[0]
    lines = [f"{winner['Name']} won the {race.year} {race.event} {from_grid(int(winner['Grid']))}."]
    # A pit-lane start is behind everyone.
    gained = finished["Grid"].replace(PIT_LANE, len(results)) - finished["Position"]
    if gained.max() > 0:
        mover = finished.loc[gained.idxmax()]
        climb = f"up {plural(int(gained.max()), 'place')}"
        if mover["Driver"] == winner["Driver"]:
            lines.append(f"Nobody gained more: {climb}.")
        else:
            start = from_grid(int(mover["Grid"]))
            lines.append(
                f"Biggest mover: {surname(mover['Name'])}, {climb} {start} to P{mover['Position']}."
            )
    lines.append(tyre_fact(race.laps, winner["Driver"]))
    return "\n\n".join(line for line in lines if line)


def alt_text(race: races.Race, summary, season, people) -> str:
    places = [
        f"{label} {name} ({team})"
        for label, (_, name, team) in zip(("Winner", "second", "third"), people, strict=False)
    ]
    text = f"Summary card for the {race.year} {race.event}. {', '.join(places)}."
    if summary.fastest:
        time = analysis.format_lap_time(summary.fastest.time)
        text += f" Fastest lap {time} by {summary.fastest.driver} on lap {summary.fastest.lap}."
    stat = " ".join(summary_image.key_stat(race, summary, season, people[0][0])).strip()
    return f"{text} Key stat: {stat}."


def build(year: int, event: str, root: Path = races.DATA_DIR) -> dict:
    race = races.load_race(year, event, root=root)
    season = seasons.load_season(year, root)
    results = season.results
    results = results[(results["Round"] == race.round_number) & (results["Session"] == races.RACE)]
    people = podium(race, season)
    summary = analysis.race_summary(race.laps, people[0][0])
    post = {
        "text": post_text(race, results),
        "link": f"{APP}?season={year}&race={races.slugify(event)}",
        "alt": alt_text(race, summary, season, people),
        "image": summary_image.render(race, summary, season, people),
    }
    if len(post["text"]) + 2 + len(shown(post["link"])) > MAX_TEXT:
        raise ValueError("the post is over Bluesky's 300 characters")
    if len(post["image"]) >= MAX_IMAGE:
        raise ValueError("the image is over Bluesky's 1 MB")
    return post


def shown(link: str) -> str:
    return link.removeprefix("https://").split("/")[0]


def publish(post: dict, client, rich_text) -> bool:
    """Send the post. False if the account already has it, from a run that died before recording."""
    feed = client.get_author_feed(client.me.did, limit=30).feed
    for item in feed:
        for facet in item.post.record.facets or []:
            if any(getattr(part, "uri", None) == post["link"] for part in facet.features):
                return False
    width, height = summary_image.SIZE
    client.send_image(
        text=rich_text.text(post["text"] + "\n\n").link(shown(post["link"]), post["link"]),
        image=post["image"],
        image_alt=post["alt"],
        image_aspect_ratio={"width": width, "height": height},
    )
    return True


def sign_in():
    from atproto import Client, client_utils  # only installed for a real post

    client = Client()
    client.login(os.environ["BLUESKY_HANDLE"], os.environ["BLUESKY_APP_PASSWORD"])
    return client, client_utils.TextBuilder()


def run(root: Path, out: Path, live: bool, now: pd.Timestamp, chosen=None, connect=sign_in) -> str:
    found = chosen or next_race(root, now)
    if found is None:
        return "Nothing to post."
    year, event = found
    post = build(year, event, root)
    out.mkdir(parents=True, exist_ok=True)
    (out / "post.png").write_bytes(post["image"])
    (out / "post.txt").write_text(
        f"{post['text']}\n\n{shown(post['link'])}\n\n"
        f"Link: {post['link']}\nAlt text: {post['alt']}\n"
    )
    if not live:
        return f"Dry run: {year} {event}, saved to {out}."
    sent = publish(post, *connect())
    record = [*posted(root), race_key(year, event)]
    (root / RECORD).write_text(json.dumps(record, indent=2) + "\n")
    return f"{'Posted' if sent else 'Already on Bluesky'}: {year} {event}."


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--race", nargs=2, metavar=("YEAR", "EVENT"), help="Dry-run any race.")
    parser.add_argument("--out", type=Path, default=Path("bluesky-post"))
    args = parser.parse_args()
    chosen = (int(args.race[0]), args.race[1]) if args.race else None
    live = os.environ.get("BLUESKY_POST") == "1" and chosen is None
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    print(run(races.DATA_DIR, args.out, live, now, chosen))
