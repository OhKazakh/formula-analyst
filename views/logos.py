import base64

from src.charts import FALLBACK_COLOR, OUTLINE, contrast, hard_to_see, rgb

INITIALS = {
    "alfa romeo": "ALF",
    "alphatauri": "AT",
    "alpine": "ALP",
    "force india": "FI",
    "haas": "HAA",
    "mercedes": "MER",
    "racing bulls": "RB",
    "racing point": "RP",
    "rb f1": "RB",
    "sauber": "SAU",
    "toro rosso": "TR",
    "williams": "WIL",
}
LIGHT_INK = "#FFFFFF"
DARK_INK = "#15151E"
SIZE = 28


def initials(team: str) -> str:
    if team.strip().upper() == "RB":
        return "RB"
    name = team.lower()
    letters = next((value for key, value in INITIALS.items() if key in name), None)
    return letters or team.strip()[:3].upper()


def ink(color: str) -> str:
    return max((LIGHT_INK, DARK_INK), key=lambda candidate: contrast(color, candidate))


# Letters this small need 4.5:1. A few official reds and teals fall just short with either
# ink, so the tile is darkened until white text passes; it stays recognisably the same colour.
def tile(color: str) -> tuple[str, str]:
    fill = color
    while contrast(fill, ink(fill)) < 4.5 and fill != "#000000":
        red, green, blue = (round(channel * 0.95) for channel in rgb(fill))
        fill = f"#{red:02X}{green:02X}{blue:02X}"
    return fill, ink(fill)


def badge_svg(team: str, color: str | None) -> str:
    fill = color if color and color.startswith("#") else FALLBACK_COLOR
    fill, foreground = tile(fill)
    outline = f' stroke="{OUTLINE}" stroke-width="1.5"' if hard_to_see(fill) else ""
    square = (
        f'<rect x="0.75" y="0.75" width="{SIZE - 1.5}" height="{SIZE - 1.5}" rx="6" '
        f'fill="{fill}"{outline}/>'
    )
    letters = initials(team)
    font = 11 if len(letters) <= 2 else 9
    body = square + (
        f'<text x="14" y="{14 + font * 0.36:.1f}" text-anchor="middle" '
        f'font-family="Arial, Helvetica, sans-serif" font-size="{font}" font-weight="700" '
        f'fill="{foreground}">{letters}</text>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" '
        f'viewBox="0 0 {SIZE} {SIZE}">{body}</svg>'
    )


def badge(team: str, color: str | None) -> str:
    svg = badge_svg(team, color)
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
