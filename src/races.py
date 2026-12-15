from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd

from src.charts import Styles

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
DATA_DIR = ROOT / "data"

SAME_LAYOUT = 0.02  # lap lengths this close count as the same layout of a circuit
# FastF1 quietly falls back to the live timing index when its own schedule can't be fetched,
# and that index numbers rounds differently (it counts the cancelled 2023 Imola race).
SCHEDULE_BACKEND = "fastf1"

LAP_COLUMNS = [
    "Driver",
    "Team",
    "LapNumber",
    "LapTime",
    "LapTimeSeconds",
    "Stint",
    "Compound",
    "TyreLife",
    "PitInTime",
    "PitOutTime",
    "TrackStatus",
    "IsAccurate",
    "IsPersonalBest",
    "LapStartTime",
    "Time",
    "Sector1",
    "Sector2",
    "Sector3",
    "SpeedI1",
    "SpeedI2",
    "SpeedFL",
    "SpeedST",
]
TELEMETRY_COLUMNS = [
    "Driver",
    "Distance",
    "Speed",
    "Time",
    "RPM",
    "Gear",
    "Throttle",
    "Brake",
    "DRS",
]
WEATHER_COLUMNS = ["Time", "AirTemp", "TrackTemp", "Humidity", "Rainfall", "WindSpeed"]
MESSAGE_COLUMNS = ["Time", "Lap", "Category", "Flag", "Message"]
RADIO_COLUMNS = ["Time", "Driver", "Url"]
CORNER_COLUMNS = ["Number", "Letter", "Distance"]
TRACK_COLUMNS = ["X", "Y"]
MAP_CORNER_COLUMNS = ["Label", "X", "Y"]
SAVED_COLUMNS = ["Year", "Round", "EventName", "Path"]
SESSION_COLUMNS = ["Year", "Round", "EventName", "Session", "Path"]
RACE = "Race"
SESSIONS = [
    "Practice 1",
    "Practice 2",
    "Practice 3",
    "Sprint Shootout",
    "Sprint Qualifying",
    "Sprint",
    "Qualifying",
    RACE,
]
PRACTICE = {"Practice 1", "Practice 2", "Practice 3"}
QUALIFYING = {"Qualifying", "Sprint Qualifying", "Sprint Shootout"}
RACES = {RACE, "Sprint"}
LAST_FRIDAY_QUALIFYING = 2023
COMPOUND_PLACEHOLDERS = ["nan", "None", ""]
CORNER_LABEL_OFFSET = 50.0
DRS_OPEN = 10
FORMAT_VERSION = 2


class RaceDataUnavailable(RuntimeError):
    pass


@dataclass(frozen=True, eq=False)
class Race:
    year: int
    round_number: int
    event: str
    total_laps: int
    order: list[str]
    laps: pd.DataFrame
    telemetry: pd.DataFrame
    corners: pd.DataFrame
    driver_styles: Styles
    compound_colors: dict[str, str]
    track: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=TRACK_COLUMNS))
    map_corners: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=MAP_CORNER_COLUMNS)
    )
    weather: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=WEATHER_COLUMNS))
    messages: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=MESSAGE_COLUMNS))
    radio: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=RADIO_COLUMNS))
    session: str = RACE

    @property
    def drivers(self) -> list[str]:
        raced = set(self.laps["Driver"])
        return [driver for driver in self.order if driver in raced]

    def trace(self, driver: str) -> pd.DataFrame:
        return self.telemetry[self.telemetry["Driver"] == driver]


def clean_compounds(compounds: pd.Series) -> pd.Series:
    return compounds.mask(compounds.isin(COMPOUND_PLACEHOLDERS))


def enable_cache(cache_dir: Path = CACHE_DIR) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))


def event_schedule(year: int) -> pd.DataFrame:
    return fastf1.get_event_schedule(year, include_testing=False, backend=SCHEDULE_BACKEND)


def race_calendar(year: int) -> pd.DataFrame:
    schedule = event_schedule(year)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    finished = schedule[schedule["Session5DateUtc"] < now]
    return finished[["RoundNumber", "EventName", "Country", "EventDate"]].reset_index(drop=True)


def load_race(year: int, event: str, session: str = RACE, root: Path = DATA_DIR) -> Race:
    saved = saved_sessions(root)
    weekend = saved[(saved["Year"] == year) & (saved["EventName"] == event)]
    match = weekend[weekend["Session"] == session]
    if match.empty:
        raise RaceDataUnavailable(
            f"There's no saved data for the {year} {event} {session.lower()}."
        )
    race = read_race(match["Path"].iloc[0])
    main = weekend[weekend["Session"] == RACE]
    if session != RACE and race.track.empty and not main.empty:
        # Other sessions borrow the circuit from the race, and its colours for anyone missing.
        circuit = read_race(main["Path"].iloc[0])
        race = replace(
            race,
            corners=circuit.corners,
            track=circuit.track,
            map_corners=circuit.map_corners,
            driver_styles=circuit.driver_styles | race.driver_styles,
        )
    if race.track.empty or race.corners.empty:
        # The race hasn't been run yet, or its data came without the circuit.
        circuit = circuit_from_another_year(saved, year, event, lap_length(race.telemetry))
        if circuit is not None:
            race = replace(
                race,
                corners=circuit.corners,
                track=circuit.track,
                map_corners=circuit.map_corners,
            )
    return race


def lap_length(telemetry: pd.DataFrame) -> float:
    if telemetry.empty:
        return float("nan")
    return float(telemetry.groupby("Driver")["Distance"].max().median())


def circuit_from_another_year(
    saved: pd.DataFrame, year: int, event: str, length: float
) -> Race | None:
    """The same Grand Prix's race in the nearest year with a circuit, if the layout matches.

    A lap length within 2% keeps out a changed layout or a new venue under an old name.
    """
    if math.isnan(length):
        return None
    others = saved[(saved["EventName"] == event) & (saved["Session"] == RACE)]
    others = others[others["Year"] != year]
    for path in others.sort_values("Year", key=lambda years: (years - year).abs())["Path"]:
        circuit = read_race(path)
        if circuit.track.empty or circuit.corners.empty:
            continue
        if abs(lap_length(circuit.telemetry) / length - 1) <= SAME_LAYOUT:
            return circuit
    return None


# FastF1 has no classification for practice and lists drivers by car number instead.
def fastest_first(order: list[str], laps: pd.DataFrame) -> list[str]:
    best = laps[laps["IsPersonalBest"]].groupby("Driver")["LapTimeSeconds"].min()
    timed = best.dropna().sort_values(kind="stable").index.tolist()
    return timed + [driver for driver in order if driver not in timed]


# Driving through the pit lane without new tyres, behind the safety car or for a penalty,
# starts a new stint in the timing data. Stints here follow tyre sets instead.
def tyre_stints(laps: pd.DataFrame) -> pd.DataFrame:
    ordered = laps.sort_values(["Driver", "LapNumber"])
    by_driver = ordered.groupby("Driver")
    previous = by_driver[["Stint", "Compound", "TyreLife"]].shift()
    continued = (ordered["Compound"] == previous["Compound"]) & (
        ordered["TyreLife"] == previous["TyreLife"] + 1
    )
    new_set = previous["Stint"].isna() | ((ordered["Stint"] != previous["Stint"]) & ~continued)
    stints = new_set.astype(int).groupby(ordered["Driver"]).cumsum().astype(float)
    return laps.assign(Stint=stints.where(ordered["Stint"].notna()).reindex(laps.index))


def _rotation(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    return np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])


def track_map(circuit: dict, corners: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rotation = _rotation(float(circuit.get("rotation", 0.0)))
    outline = np.column_stack([circuit["x"], circuit["y"]]).astype(float) / 10
    if np.allclose(outline[0], outline[-1]):
        outline = outline[:-1]

    segments = np.hypot(*(np.roll(outline, -1, axis=0) - outline).T)
    starts = np.concatenate([[0.0], np.cumsum(segments)[:-1]])
    outline_lengths = {
        f"{c['number']}{c.get('letter', '')}": c["length"] / 10 for c in circuit.get("corners", [])
    }
    offsets = [
        outline_lengths[label] - distance
        for label, distance in zip(
            corners["Number"].astype(int).astype(str) + corners["Letter"].fillna(""),
            corners["Distance"],
            strict=True,
        )
        if label in outline_lengths
    ]
    if offsets:
        timing_line = float(np.median(offsets)) % segments.sum()
        outline = np.roll(outline, -int(np.searchsorted(starts, timing_line)), axis=0)

    track = pd.DataFrame(np.vstack([outline, outline[:1]]) @ rotation, columns=TRACK_COLUMNS)

    labels = []
    for corner in circuit.get("corners", []):
        position = np.array([corner["trackPosition"]["x"], corner["trackPosition"]["y"]]) / 10
        direction = np.array([1.0, 0.0]) @ _rotation(float(corner.get("angle", 0.0)))
        x, y = (position + CORNER_LABEL_OFFSET * direction) @ rotation
        labels.append((f"{corner['number']}{corner.get('letter', '')}", x, y))
    return track, pd.DataFrame(labels, columns=MAP_CORNER_COLUMNS)


def slugify(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name.lower()).strip("-")


def race_dir(root: Path, year: int, round_number: int, event: str) -> Path:
    return root / str(year) / f"{round_number:02d}-{slugify(event)}"


# Until 2023, sprint weekends held qualifying on the Friday, straight after first practice.
def weekend_order(names: list[str], year: int) -> list[str]:
    order = list(SESSIONS)
    if "Sprint" in names and year <= LAST_FRIDAY_QUALIFYING:
        order.remove("Qualifying")
        order.insert(order.index("Practice 1") + 1, "Qualifying")
    return [name for name in order if name in names]


def session_dir(root: Path, year: int, round_number: int, event: str, session: str) -> Path:
    path = race_dir(root, year, round_number, event)
    return path if session == RACE else path / slugify(session)


def save_race(race: Race, root: Path = DATA_DIR) -> Path:
    path = session_dir(root, race.year, race.round_number, race.event, race.session)
    path.mkdir(parents=True, exist_ok=True)
    race.laps.to_parquet(path / "laps.parquet", index=False)
    race.telemetry.to_parquet(path / "telemetry.parquet", index=False)
    race.track.astype("float32").to_parquet(path / "track.parquet", index=False)
    race.weather.to_parquet(path / "weather.parquet", index=False)
    race.messages.to_parquet(path / "messages.parquet", index=False)
    race.radio.to_parquet(path / "radio.parquet", index=False)
    meta = {
        "format": FORMAT_VERSION,
        "year": race.year,
        "round": race.round_number,
        "event": race.event,
        "session": race.session,
        "total_laps": race.total_laps,
        "order": race.order,
        "corners": race.corners.to_dict(orient="records"),
        "map_corners": race.map_corners.round(1).to_dict(orient="records"),
        "driver_styles": race.driver_styles,
        "compound_colors": race.compound_colors,
    }
    (path / "race.json").write_text(json.dumps(meta, indent=2) + "\n")
    return path


def read_optional(path: Path, columns: list[str]) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=columns)


def read_race(path: Path) -> Race:
    meta = json.loads((path / "race.json").read_text())
    track = read_optional(path / "track.parquet", TRACK_COLUMNS)
    return Race(
        year=meta["year"],
        round_number=meta["round"],
        event=meta["event"],
        total_laps=meta["total_laps"],
        order=meta["order"],
        laps=tyre_stints(pd.read_parquet(path / "laps.parquet")),
        telemetry=pd.read_parquet(path / "telemetry.parquet"),
        corners=pd.DataFrame(meta["corners"], columns=CORNER_COLUMNS),
        driver_styles=meta["driver_styles"],
        compound_colors=meta["compound_colors"],
        track=track,
        map_corners=pd.DataFrame(meta.get("map_corners", []), columns=MAP_CORNER_COLUMNS),
        weather=read_optional(path / "weather.parquet", WEATHER_COLUMNS),
        messages=read_optional(path / "messages.parquet", MESSAGE_COLUMNS),
        radio=read_optional(path / "radio.parquet", RADIO_COLUMNS),
        session=meta.get("session", RACE),
    )


# Streamlit Cloud reloads code after a push but keeps st.cache_data, so caches key on this.
def bundle_version(root: Path = DATA_DIR) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        stat = path.stat()
        digest.update(f"{path.relative_to(root)}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def saved_races(root: Path = DATA_DIR) -> pd.DataFrame:
    rows = []
    for meta_path in root.glob("*/*/race.json"):
        meta = json.loads(meta_path.read_text())
        rows.append(
            {
                "Year": meta["year"],
                "Round": meta["round"],
                "EventName": meta["event"],
                "Path": meta_path.parent,
            }
        )
    saved = pd.DataFrame(rows, columns=SAVED_COLUMNS)
    return saved.sort_values(["Year", "Round"], ignore_index=True)


def saved_sessions(root: Path = DATA_DIR) -> pd.DataFrame:
    rows = []
    for meta_path in [*root.glob("*/*/race.json"), *root.glob("*/*/*/race.json")]:
        meta = json.loads(meta_path.read_text())
        rows.append(
            {
                "Year": meta["year"],
                "Round": meta["round"],
                "EventName": meta["event"],
                "Session": meta.get("session", RACE),
                "Path": meta_path.parent,
            }
        )
    saved = pd.DataFrame(rows, columns=SESSION_COLUMNS)
    order = saved["Session"].map({name: index for index, name in enumerate(SESSIONS)})
    return (
        saved.assign(Order=order)
        .sort_values(["Year", "Round", "Order"])
        .drop(columns="Order")
        .reset_index(drop=True)
    )
