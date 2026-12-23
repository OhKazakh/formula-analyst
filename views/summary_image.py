"""A race summary as a PNG for X and Bluesky posts."""

import io

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src import analysis, races, seasons
from src.charts import FALLBACK_COLOR
from views import logos
from views.text import plural, surname

SIZE = (1600, 900)  # 16:9, shown uncropped in both timelines
MARGIN = 80
WIDTH = SIZE[0] - 2 * MARGIN
NAME_WIDTH = 860
FACTS_TOP = 646
FONTS = races.ROOT / "static" / "fonts"
WEIGHTS = {"Regular": 400, "SemiBold": 600, "Bold": 700}


def _font(size: int, weight: str) -> ImageFont.FreeTypeFont:
    try:
        font = ImageFont.truetype(FONTS / "Archivo.woff", size)
        font.set_variation_by_axes([WEIGHTS[weight]])
        return font
    except (OSError, NotImplementedError):  # a FreeType built without WOFF or variable fonts
        return ImageFont.load_default(size)


def _fit(draw, texts: list[str], size: int, width: int, weight: str) -> int:
    """The largest size up to this one at which every text fits the width."""
    while size > 20 and any(
        draw.textlength(text, font=_font(size, weight)) > width for text in texts
    ):
        size -= 2
    return size


def _text(draw, xy, text: str, size: int, width: int, fill: str, weight="Regular") -> None:
    font = _font(_fit(draw, [text], size, width, weight), weight)
    draw.text(xy, text, font=font, fill=fill, anchor="ls")


def _ordinal(number: int) -> str:
    suffix = (
        "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    )
    return f"{number}{suffix}"


def key_stat(
    race: races.Race,
    summary: analysis.RaceSummary,
    season: seasons.Season | None,
    winner: str,
) -> tuple[str, str]:
    if season is not None:
        results = season.results
        row = results[
            (results["Round"] == race.round_number)
            & (results["Session"] == race.session)
            & (results["Driver"] == winner)
        ]
        grid = int(row["Grid"].iloc[0]) if not row.empty and "Grid" in row else 1
        if grid == 0:
            return "Won from the pit lane", ""
        if grid > 1:
            return f"Won from {_ordinal(grid)}", "on the grid"
    led = summary.laps_led.get(winner, 0)
    if led >= race.total_laps > 0:
        only = race.total_laps == 1
        return "Led the only lap" if only else f"Led all {race.total_laps} laps", ""
    if led:
        return f"Led {led} of {race.total_laps} laps", ""
    stops = summary.pit_stops
    return f"{stops} pit stop{'' if stops == 1 else 's'}", "across the field"


def canvas(color: str, title: str, details: str) -> tuple[Image.Image, ImageDraw.ImageDraw, str]:
    """A page in the team's colour with its heading and credit, and the ink that reads on it."""
    fill, ink = logos.tile(color)
    image = Image.new("RGB", SIZE, fill)
    draw = ImageDraw.Draw(image)
    _text(draw, (MARGIN, 102), title, 50, NAME_WIDTH, ink, "Bold")
    _text(draw, (MARGIN, 144), details, 28, NAME_WIDTH, ink)
    _text(draw, (MARGIN, 856), "Formula Analyst", 26, 400, ink, "Bold")
    credit = "Unofficial fan project  ·  Data: OpenF1 and Jolpica F1"
    draw.text((SIZE[0] - MARGIN, 856), credit, font=_font(24, "Regular"), fill=ink, anchor="rs")
    return image, draw, ink


def big_name(draw, label: str, name: str, ink: str) -> None:
    last = surname(name)
    lines = [line for line in (name.removesuffix(last).strip(), last) if line]
    size = _fit(draw, lines, 128, NAME_WIDTH, "Bold")
    _text(draw, (MARGIN, 208), label, 28, NAME_WIDTH, ink, "Bold")
    for index, line in enumerate(lines):
        baseline = 208 + round(size * (0.92 + 0.95 * index))
        # Letters such as V and M start at different distances from the margin.
        edge = _font(size, "Bold").getbbox(line, anchor="ls")[0]
        _text(draw, (MARGIN - edge, baseline), line, size, NAME_WIDTH, ink, "Bold")


def team_line(draw, xy: tuple[int, int], team: str, note: str, color: str, ink: str, width) -> None:
    x, y = xy
    fill, letters = logos.tile(color)
    draw.rounded_rectangle((x, y - 28, x + 38, y + 10), 9, fill=fill, outline=ink, width=2)
    font = _font(14, "Bold")
    draw.text((x + 19, y - 9), logos.initials(team), font=font, fill=letters, anchor="mm")
    _text(draw, (x + 50, y), note, 26, width - 50, ink)


def team_title(draw, label: str, team: str, note: str, color: str, ink: str) -> None:
    _text(draw, (MARGIN, 524), label, 26, NAME_WIDTH, ink, "Bold")
    team_line(draw, (MARGIN, 580), team, f"{team}, {note}", color, ink, NAME_WIDTH)


def total(draw, value: str, label: str, ink: str) -> None:
    right, width = SIZE[0] - MARGIN, 540
    font = _font(_fit(draw, [value], 300, width, "Bold"), "Bold")
    draw.text((right, 448), value, font=font, fill=ink, anchor="rs")
    draw.text((right, 502), label, font=_font(32, "Regular"), fill=ink, anchor="rs")


def facts(draw, found: list[tuple[str, str, str]], size: int, ink: str) -> None:
    """A label, a large value and a detail in equal columns under a rule."""
    draw.line((MARGIN, FACTS_TOP, SIZE[0] - MARGIN, FACTS_TOP), fill=ink, width=3)
    column = WIDTH // len(found)
    size = _fit(draw, [value for _, value, _ in found], size, column - 32, "Bold")
    small = _fit(draw, [detail for _, _, detail in found], 24, column - 32, "Regular")
    baseline = FACTS_TOP + 62 + round(size * 0.75)
    for index, (label, value, detail) in enumerate(found):
        x = MARGIN + index * column
        _text(draw, (x, FACTS_TOP + 40), label, 24, column - 32, ink)
        _text(draw, (x, baseline), value, size, column - 32, ink, "Bold")
        _text(draw, (x, baseline + 38), detail, small, column - 32, ink)


def draw_track(image: Image.Image, track: pd.DataFrame, ink: str) -> None:
    left, top, width, height = 1000, 90, SIZE[0] - MARGIN - 1000, 510
    points = track[["X", "Y"]].to_numpy(float) * [1, -1]
    points -= points.min(axis=0)
    span = np.maximum(points.max(axis=0), 1e-6)
    # Pillow's lines have hard edges, so the outline is drawn large and scaled down.
    fine, stroke = 4, 13
    points = points * min((width - stroke) / span[0], (height - stroke) / span[1]) * fine
    points += (np.array([width, height]) * fine - points.max(axis=0)) / 2
    mask = Image.new("L", (width * fine, height * fine))
    pen = ImageDraw.Draw(mask)
    pen.line([tuple(point) for point in points], fill=255, width=stroke * fine)
    # Round every bend and the start: the line's own joints leave hairline gaps.
    reach = stroke * fine / 2
    for x, y in points:
        pen.ellipse((x - reach, y - reach, x + reach, y + reach), fill=255)
    image.paste(ink, (left, top), mask.resize((width, height), Image.Resampling.LANCZOS))


def render(
    race: races.Race,
    summary: analysis.RaceSummary,
    season: seasons.Season | None,
    podium: list[tuple[str, str, str]],
) -> bytes:
    def color(driver: str) -> str:
        return race.driver_styles.get(driver, {}).get("color", FALLBACK_COLOR)

    winner = podium[0][0] if podium else ""
    kind = "" if race.session == races.RACE else f"{race.session}  ·  "
    image, draw, ink = canvas(
        color(winner),
        f"{race.year} {race.event}",
        f"{kind}Round {race.round_number}  ·  {plural(race.total_laps, 'lap')}",
    )
    if not race.track.empty:
        draw_track(image, race.track, ink)
    if podium:
        driver, name, team = podium[0]
        big_name(draw, "Winner", name, ink)
        team_line(draw, (MARGIN, 504), team, team, color(driver), ink, NAME_WIDTH)
    for place, (driver, name, team) in enumerate(podium[1:3], start=2):
        x = MARGIN + (place - 2) * 440
        _text(draw, (x, 566), f"P{place}", 26, 50, ink, "Bold")
        _text(draw, (x + 50, 566), name, 34, 370, ink, "SemiBold")
        team_line(draw, (x + 50, 612), team, team, color(driver), ink, 370)

    fastest = summary.fastest
    lap = ("Fastest lap", "Not recorded", "")
    if fastest is not None:
        time = analysis.format_lap_time(fastest.time)
        lap = ("Fastest lap", time, f"{fastest.driver}, lap {fastest.lap}")
    facts(draw, [lap, ("Key stat", *key_stat(race, summary, season, winner))], 64, ink)
    return png(image)


def png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG", optimize=True)
    return out.getvalue()
