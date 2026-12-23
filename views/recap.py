"""A season in one PNG for X and Bluesky posts, in the race summary image's design."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from src import analysis, championship, races, seasons
from src.charts import FALLBACK_COLOR
from src.trivia import PIT_LANE, from_grid, joined
from views.summary_image import (
    BACKGROUND,
    MARGIN,
    MUTED,
    RULE,
    SIZE,
    _text,
    footer,
    png,
)
from views.text import plural, surname


@dataclass(frozen=True)
class Stat:
    label: str
    headline: str
    detail: str


@dataclass(frozen=True)
class Recap:
    year: int
    races: int
    finished: bool
    driver: tuple[str, str, float]  # code, name, points
    team: tuple[str, float] | None  # name, points
    stats: list[Stat]


def _most(label: str, rows: pd.DataFrame, word: str) -> Stat:
    counts = rows["Name"].value_counts()
    if counts.empty:
        return Stat(label, "Not recorded", "")
    leaders = sorted(surname(name) for name in counts[counts == counts.iloc[0]].index)
    each = " each" if len(leaders) > 1 else ""
    return Stat(label, joined(leaders), plural(int(counts.iloc[0]), word) + each)


def margin(
    laps: pd.DataFrame, first: str, second: str, struck: Collection[str] = ()
) -> float | None:
    """Seconds between the winner and the runner-up at the line, or None if that says nothing.

    A finish behind the safety car or under a red flag isn't close racing, and after a
    penalty the gap on the road isn't the gap in the result.
    """
    # A disqualified car still crossed the line, but the gap is between those classified.
    timed = laps[~laps["Driver"].isin(list(struck))].dropna(subset=["Time"])
    if timed.empty:
        return None
    flag = timed[timed["LapNumber"] == timed["LapNumber"].max()].sort_values("Time")
    if flag["Driver"].head(2).tolist() != [first, second]:
        return None
    # The safety car peels off before the line, so the lap before the flag counts too.
    last = timed["LapNumber"].max()
    ending = timed[(timed["Driver"] == first) & (timed["LapNumber"] >= last - 1)]
    status = "".join(ending["TrackStatus"].astype(str))
    if analysis.SAFETY_CAR in status or analysis.RED_FLAG in status:
        return None
    return (flag["Time"].iloc[1] - flag["Time"].iloc[0]).total_seconds()


def closest_finish(season: seasons.Season, after: int, root: Path = races.DATA_DIR) -> Stat:
    label = "Closest finish"
    saved = races.saved_races(root)
    saved = saved[(saved["Year"] == season.year) & (saved["Round"] <= after)]
    results = season.results[season.results["Session"] == races.RACE]
    disqualified = results[results["Status"] == "Disqualified"]
    best = None
    for round_number, path in zip(saved["Round"], saved["Path"], strict=True):
        top = results[(results["Round"] == round_number) & results["Classified"]]
        top = top.sort_values("Position").head(2)
        laps_file = path / "laps.parquet"
        if len(top) < 2 or not laps_file.exists():
            continue
        laps = pd.read_parquet(laps_file, columns=["Driver", "LapNumber", "Time", "TrackStatus"])
        struck = disqualified.loc[disqualified["Round"] == round_number, "Driver"]
        gap = margin(laps, *top["Driver"], struck=struck)
        if gap is not None and (best is None or gap < best[0]):
            best = (gap, top["Name"].tolist(), season.event_name(int(round_number)))
    if best is None:
        return Stat(label, "Not recorded", "")
    gap, (winner, second), event = best
    where = event.removesuffix(" Grand Prix")
    # Lap timing is only good to a few hundredths, so one decimal is all it can claim.
    text = f"{gap:.1f} s"
    return Stat(label, text, f"{surname(winner)} from {surname(second)}, {where}")


def comeback(season: seasons.Season, wins: pd.DataFrame) -> Stat:
    label = "Biggest comeback win"
    if wins.empty:
        return Stat(label, "Not recorded", "")
    back = wins.assign(Back=wins["Grid"].replace(PIT_LANE, 99)).sort_values(
        ["Back", "Round"], ascending=[False, True]
    )
    win = back.iloc[0]
    if win["Grid"] == 1:
        return Stat(label, "None", "every race was won from pole")
    where = season.event_name(int(win["Round"])).removesuffix(" Grand Prix")
    start = from_grid(int(win["Grid"]))
    return Stat(label, f"{surname(win['Name'])}, {start}", where)


def season_recap(season: seasons.Season, after: int, root: Path = races.DATA_DIR) -> Recap:
    held = season.results[season.results["Round"] <= after]
    grand_prix = held[held["Session"] == races.RACE]
    wins = grand_prix[(grand_prix["Position"] == 1) & grand_prix["Classified"]]
    leader = championship.standings(season.results, after).iloc[0]
    teams = championship.team_standings(season.team_standings, after)
    return Recap(
        year=season.year,
        races=int(grand_prix["Round"].nunique()),
        finished=after == int(season.schedule["Round"].max()),
        driver=(str(leader["Driver"]), str(leader["Name"]), float(leader["Points"])),
        team=None if teams.empty else (str(teams["Team"].iloc[0]), float(teams["Points"].iloc[0])),
        stats=[
            _most("Most wins", wins, "win"),
            _most("Most poles", grand_prix[grand_prix["Grid"] == 1], "pole"),
            closest_finish(season, after, root),
            comeback(season, wins),
        ],
    )


def render(recap: Recap, after: int, colors: dict[str, str], driver_color: str) -> bytes:
    image = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)
    width = SIZE[0] - 2 * MARGIN
    when = plural(recap.races, "Grand Prix", "Grands Prix")
    if not recap.finished:
        when = f"After round {after}  ·  {when} so far"
    _text(draw, (MARGIN, 130), when, 34, width, fill=MUTED)
    _text(draw, (MARGIN, 215), f"The {recap.year} season", 82, width, "Bold")
    draw.line((MARGIN, 272, SIZE[0] - MARGIN, 272), fill=RULE, width=2)

    left = 660
    titles = [
        (
            "Drivers' champion" if recap.finished else "Drivers' leader",
            recap.driver[1],
            recap.driver[2],
            driver_color,
        )
    ]
    if recap.team:
        name, points = recap.team
        label = "Teams' champion" if recap.finished else "Teams' leader"
        titles.append((label, name, points, colors.get(name, FALLBACK_COLOR)))
    for (label, name, points, color), top in zip(titles, (350, 580), strict=False):
        draw.rounded_rectangle((MARGIN, top, MARGIN + 10, top + 160), 5, fill=color)
        x = MARGIN + 42
        _text(draw, (x, top + 26), label, 28, left, "SemiBold", MUTED)
        _text(draw, (x, top + 102), name, 68, left - 60, "SemiBold")
        _text(draw, (x, top + 154), f"{points:g} points", 32, left - 60, fill=MUTED)

    x = MARGIN + left + 90
    column = SIZE[0] - MARGIN - x
    draw.line((x - 50, 320, x - 50, 800), fill=RULE, width=2)
    for index, stat in enumerate(recap.stats):
        top = 336 + index * 122
        _text(draw, (x, top), stat.label, 24, column, "SemiBold", MUTED)
        _text(draw, (x, top + 50), stat.headline, 48, column, "SemiBold")
        if stat.detail:
            _text(draw, (x, top + 85), stat.detail, 26, column, fill=MUTED)

    footer(draw)
    return png(image)


def download_button(season: seasons.Season, after: int, colors: dict[str, str]) -> None:
    def build() -> bytes:
        recap = season_recap(season, after)
        style = season.driver_styles.get(recap.driver[0], {})
        return render(recap, after, colors, style.get("color", FALLBACK_COLOR))

    st.download_button(
        "Download season image",
        data=build,
        file_name=f"{season.year}-season.png"
        if after == int(season.schedule["Round"].max())
        else f"{season.year}-season-after-round-{after}.png",
        mime="image/png",
        icon=":material/download:",
        on_click=st.toast,
        args=("Downloading the season image",),
        kwargs={"icon": ":material/check:"},
    )
