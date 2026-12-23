"""A race summary as a PNG for X and Bluesky posts."""

import io

from PIL import Image, ImageDraw, ImageFont

from src import analysis, races, seasons
from src.charts import FALLBACK_COLOR

SIZE = (1600, 900)  # 16:9, shown uncropped in both timelines
MARGIN = 96
BACKGROUND = "#F7F4F1"
TEXT = "#15151E"
MUTED = "#63636B"
RULE = "#E0DEDC"
FONTS = races.ROOT / "static" / "fonts"
WEIGHTS = {"Regular": 400, "SemiBold": 600, "Bold": 700}


def _font(size: int, weight: str) -> ImageFont.FreeTypeFont:
    try:
        font = ImageFont.truetype(FONTS / "Archivo.woff", size)
        font.set_variation_by_axes([WEIGHTS[weight]])
        return font
    except (OSError, NotImplementedError):  # a FreeType built without WOFF or variable fonts
        return ImageFont.load_default(size)


def _text(draw, xy, text: str, size: int, width: int, weight="Regular", fill=TEXT) -> None:
    font = _font(size, weight)
    while draw.textlength(text, font=font) > width and size > 20:
        size -= 2
        font = _font(size, weight)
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


def render(
    race: races.Race,
    summary: analysis.RaceSummary,
    season: seasons.Season | None,
    podium: list[tuple[str, str, str]],
) -> bytes:
    image = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)
    width = SIZE[0] - 2 * MARGIN
    kind = "Grand Prix" if race.session == races.RACE else race.session
    _text(
        draw,
        (MARGIN, 130),
        f"{race.year}  ·  Round {race.round_number}  ·  {kind}",
        34,
        width,
        fill=MUTED,
    )
    _text(draw, (MARGIN, 215), race.event, 82, width, "Bold")
    draw.line((MARGIN, 272, SIZE[0] - MARGIN, 272), fill=RULE, width=2)

    left = 800
    for place, (driver, name, team) in enumerate(podium, start=1):
        top = [330, 530, 670][place - 1]
        height, size = (150, 68) if place == 1 else (110, 46)
        color = race.driver_styles.get(driver, {}).get("color", FALLBACK_COLOR)
        draw.rounded_rectangle((MARGIN, top, MARGIN + 10, top + height), 5, fill=color)
        x = MARGIN + 42
        label = "Winner" if place == 1 else f"P{place}"
        _text(draw, (x, top + 26), label, 28, left, "SemiBold", MUTED)
        _text(draw, (x, top + (98 if place == 1 else 72)), name, size, left - 60, "SemiBold")
        _text(draw, (x, top + (144 if place == 1 else 109)), team, 28, left - 60, fill=MUTED)

    x = MARGIN + left + 90
    column = SIZE[0] - MARGIN - x
    draw.line((x - 50, 330, x - 50, 770), fill=RULE, width=2)
    fastest = summary.fastest
    _text(draw, (x, 356), "Fastest lap", 28, column, "SemiBold", MUTED)
    if fastest is None:
        _text(draw, (x, 440), "Not recorded", 46, column, "SemiBold")
    else:
        _text(draw, (x, 448), analysis.format_lap_time(fastest.time), 80, column, "SemiBold")
        _text(draw, (x, 504), f"{fastest.driver}, lap {fastest.lap}", 32, column, fill=MUTED)

    headline, detail = key_stat(race, summary, season, podium[0][0] if podium else "")
    _text(draw, (x, 616), "Key stat", 28, column, "SemiBold", MUTED)
    _text(draw, (x, 690), headline, 58, column, "SemiBold")
    if detail:
        _text(draw, (x, 742), detail, 32, column, fill=MUTED)

    footer(draw)
    return png(image)


def footer(draw) -> None:
    _text(draw, (MARGIN, 852), "Formula Analyst", 26, 400, "SemiBold", MUTED)
    credit = "Unofficial fan project  ·  Data: OpenF1 and Jolpica F1"
    font = _font(26, "Regular")
    draw.text((SIZE[0] - MARGIN, 852), credit, font=font, fill=MUTED, anchor="rs")


def png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG", optimize=True)
    return out.getvalue()
