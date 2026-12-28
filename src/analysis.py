from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.charts import (
    FALLBACK_COLOR,
    LABEL_OPACITY,
    NEUTRAL,
    OUTLINE,
    TEAMMATE_SYMBOLS,
    Styles,
    add_line,
    compound_order,
    corner_labels,
    driver_style,
    edge,
    finish,
    line_style,
    marker_style,
    rgb,
    rgba,
    track_figure,
    track_points,
)

GREEN_FLAG = "1"
SAFETY_CAR = "4"
RED_FLAG = "5"
VIRTUAL_SAFETY_CAR = ("6", "7")
PHASE_NAMES = {"SC": "Safety car", "VSC": "Virtual safety car", "RED": "Red flag"}
DEFAULT_FUEL_EFFECT = 0.055
UNKNOWN_COMPOUND = "UNKNOWN"
REPLAY_PROFILE_POINTS = 101
LINEAR_PROFILE = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
QUICK_LAP_THRESHOLD = 1.07
MINI_SECTORS = 25
MAP_POINTS = 1200
TIME_LABELS = {"FuelCorrected": "Fuel-corrected lap time (s)"}


def representative_laps(laps: pd.DataFrame) -> pd.DataFrame:
    return laps[
        laps["PitInTime"].isna()
        & laps["PitOutTime"].isna()
        & (laps["TrackStatus"] == GREEN_FLAG)
        & laps["IsAccurate"]
    ]


def fuel_corrected(
    laps: pd.DataFrame, total_laps: int, fuel_effect: float = DEFAULT_FUEL_EFFECT
) -> pd.Series:
    laps_remaining = total_laps - laps["LapNumber"]
    return laps["LapTimeSeconds"] - fuel_effect * laps_remaining


def stint_compound(compounds: pd.Series) -> str:
    known = compounds.dropna()
    return str(known.mode().iat[0]) if not known.empty else UNKNOWN_COMPOUND


def stint_summary(laps: pd.DataFrame) -> pd.DataFrame:
    return (
        laps.dropna(subset=["Stint"])
        .groupby(["Driver", "Stint"], as_index=False)
        .agg(
            Compound=("Compound", stint_compound),
            StartLap=("LapNumber", "min"),
            EndLap=("LapNumber", "max"),
            Laps=("LapNumber", "count"),
        )
        .astype({"Stint": int, "StartLap": int, "EndLap": int})
    )


@dataclass(frozen=True)
class LinearFit:
    slope: float
    intercept: float


def linear_fit(x: pd.Series, y: pd.Series) -> LinearFit:
    slope, intercept = np.polyfit(x.to_numpy(dtype=float), y.to_numpy(dtype=float), 1)
    return LinearFit(float(slope), float(intercept))


def degradation(
    laps: pd.DataFrame, time_column: str = "LapTimeSeconds", min_laps: int = 8
) -> pd.DataFrame:
    columns = ["Driver", "Stint", "Compound", "Laps", "DegPerLap"]
    timed = laps.dropna(subset=["Stint", "TyreLife", time_column])
    rows = []
    for (driver, stint), stint_laps in timed.groupby(["Driver", "Stint"]):
        # A flat tyre age has no slope; polyfit would return noise.
        if len(stint_laps) < min_laps or stint_laps["TyreLife"].nunique() < 2:
            continue
        fit = linear_fit(stint_laps["TyreLife"], stint_laps[time_column])
        rows.append(
            {
                "Driver": driver,
                "Stint": int(stint),
                "Compound": stint_compound(stint_laps["Compound"]),
                "Laps": len(stint_laps),
                "DegPerLap": fit.slope,
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values("DegPerLap", ignore_index=True)


def degradation_by_compound(deg: pd.DataFrame) -> pd.DataFrame:
    return deg.groupby("Compound")["DegPerLap"].agg(["count", "mean", "median"]).round(3)


def fastest_lap(laps: pd.DataFrame, driver: str) -> pd.Series | None:
    candidates = laps[(laps["Driver"] == driver) & laps["IsPersonalBest"]]
    if candidates["LapTime"].isna().all():
        return None
    return candidates.loc[candidates["LapTime"].idxmin()]


def format_seconds(value: float) -> str:
    if pd.isna(value):
        return ""
    # Rounded first, or 119.9996 prints as 1:60.000.
    minutes, seconds = divmod(round(value, 3), 60)
    return f"{int(minutes)}:{seconds:06.3f}"


def format_lap_time(value: pd.Timedelta) -> str:
    return "" if pd.isna(value) else format_seconds(value.total_seconds())


def _tyre_labels(laps: pd.DataFrame) -> list[str]:
    labels = []
    for compound, age in zip(laps["Compound"], laps["TyreLife"], strict=True):
        name = compound if isinstance(compound, str) else UNKNOWN_COMPOUND
        labels.append(f"{name}, {int(age)} laps old" if pd.notna(age) else name)
    return labels


def pace_figure(
    laps: pd.DataFrame,
    drivers: list[str],
    styles: Styles,
    time_column: str = "LapTimeSeconds",
) -> go.Figure:
    figure = go.Figure()
    for driver in drivers:
        driver_laps = laps[laps["Driver"] == driver].sort_values("LapNumber")
        if driver_laps.empty:
            continue
        add_line(
            figure,
            line_style(styles, driver),
            x=driver_laps["LapNumber"],
            y=driver_laps[time_column],
            name=driver,
            mode="lines+markers",
            marker=marker_style(styles, driver),
            customdata=np.column_stack(
                [driver_laps[time_column].map(format_seconds), _tyre_labels(driver_laps)]
            ),
            hovertemplate=(
                f"<b>{driver}</b> · lap %{{x}}<br>%{{customdata[0]}} · %{{customdata[1]}}"
                "<extra></extra>"
            ),
        )
    figure.update_xaxes(title="Lap")
    figure.update_yaxes(title=TIME_LABELS.get(time_column, "Lap time (s)"))
    return finish(figure, 460)


def strategy_figure(
    stints: pd.DataFrame, order: list[str], compound_colors: dict[str, str]
) -> go.Figure:
    figure = go.Figure()
    for compound in compound_order(stints["Compound"].unique().tolist(), compound_colors):
        rows = stints[stints["Compound"] == compound]
        figure.add_trace(
            go.Bar(
                orientation="h",
                y=rows["Driver"],
                x=rows["Laps"],
                base=rows["StartLap"] - 1,
                name=compound,
                marker={
                    "color": compound_colors.get(compound, FALLBACK_COLOR),
                    "line": {"color": OUTLINE, "width": 1},
                },
                customdata=rows[["Stint", "StartLap", "EndLap"]].to_numpy(),
                hovertemplate=(
                    f"<b>%{{y}}</b> · stint %{{customdata[0]}}<br>{compound} · "
                    "laps %{customdata[1]}–%{customdata[2]} (%{x} laps)<extra></extra>"
                ),
            )
        )
    figure.update_yaxes(
        type="category", categoryorder="array", categoryarray=order, autorange="reversed"
    )
    figure.update_xaxes(title="Lap")
    if not stints.empty:
        figure.update_xaxes(range=[0, int(stints["EndLap"].max()) + 1])
    return finish(
        figure,
        max(320, 26 * len(order) + 100),
        barmode="overlay",
        bargap=0.3,
        legend_title_text="Compound",
    )


def stint_fit_figure(
    stint_laps: pd.DataFrame, time_column: str = "LapTimeSeconds", color: str = FALLBACK_COLOR
) -> go.Figure:
    x, y = stint_laps["TyreLife"], stint_laps[time_column]
    figure = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            name="Laps",
            mode="markers",
            marker={"color": color, "size": 9, "line": {"color": OUTLINE, "width": 1}},
            hovertemplate="Tyre age %{x} laps<br>%{y:.3f} s<extra></extra>",
        )
    )
    if len(stint_laps) >= 2:
        fit = linear_fit(x, y)
        ends = np.array([x.min(), x.max()], dtype=float)
        add_line(
            figure,
            {"color": color, "dash": "dash", "width": 2},
            x=ends,
            y=fit.slope * ends + fit.intercept,
            name=f"Fit: {fit.slope:+.3f} s/lap",
            mode="lines",
            hoverinfo="skip",
        )
    figure.update_xaxes(title="Tyre age (laps)")
    figure.update_yaxes(title=TIME_LABELS.get(time_column, "Lap time (s)"))
    return finish(figure, 380)


def tyre_model_figure(
    curves: pd.DataFrame, losses: pd.DataFrame, compound_colors: dict[str, str]
) -> go.Figure:
    figure = go.Figure()
    present = list(dict.fromkeys([*curves["Compound"], *losses["Compound"]]))
    for compound in compound_order(present, compound_colors):
        color = compound_colors.get(compound, FALLBACK_COLOR)
        laps = losses[losses["Compound"] == compound]
        if not laps.empty:
            figure.add_trace(
                go.Scatter(
                    x=laps["TyreLife"],
                    y=laps["Loss"],
                    mode="markers",
                    name=compound,
                    legendgroup=compound,
                    showlegend=False,
                    marker={
                        "color": color,
                        "size": 6,
                        "opacity": 0.5,
                        "line": {"color": OUTLINE, "width": 0.5},
                    },
                    customdata=laps["Driver"],
                    hovertemplate=(
                        "<b>%{customdata}</b> · tyre age %{x}<br>%{y:+.2f} s<extra></extra>"
                    ),
                )
            )
        curve = curves[curves["Compound"] == compound]
        if not curve.empty:
            add_line(
                figure,
                {"color": color, "dash": "solid", "width": 3},
                x=curve["TyreLife"],
                y=curve["Predicted"],
                name=compound,
                legendgroup=compound,
                mode="lines",
                hovertemplate=(
                    f"{compound} · tyre age %{{x}}<br>predicted %{{y:+.2f}} s<extra></extra>"
                ),
            )
    measured = losses["Loss"].astype(float)
    lows = np.array([curves["Predicted"].min(), measured.quantile(0.02)], dtype=float)
    highs = np.array([curves["Predicted"].max(), measured.quantile(0.98)], dtype=float)
    if not np.isnan(lows).all():
        figure.update_yaxes(range=[np.nanmin(lows) - 0.25, np.nanmax(highs) + 0.25])
    figure.update_xaxes(title="Tyre age (laps)")
    figure.update_yaxes(title="Time lost since the stint began (s)", zeroline=True)
    return finish(figure, 440, legend_title_text="Model")


def _elapsed(trace: pd.DataFrame) -> np.ndarray:
    distance = trace["Distance"].to_numpy(dtype=float)
    speed = np.maximum(trace["Speed"].to_numpy(dtype=float) / 3.6, 1.0)
    return np.cumsum(np.diff(distance, prepend=distance[0]) / speed)


def lap_profile(trace: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    distance = trace["Distance"].to_numpy(dtype=float)
    if len(distance) < 2 or distance[-1] <= distance[0]:
        return LINEAR_PROFILE
    elapsed = _elapsed(trace)
    return elapsed / elapsed[-1], (distance - distance[0]) / (distance[-1] - distance[0])


def neutral_phases(messages: pd.DataFrame) -> list[tuple[str, float, float | None, int]]:
    """Each safety car, virtual safety car and red flag: its start, its end and its lap."""
    phases, kind, since, on_lap = [], None, 0.0, 0
    ordered = messages.sort_values("Time", kind="stable")
    for time, lap, flag, message in zip(
        ordered["Time"], ordered["Lap"], ordered["Flag"], ordered["Message"], strict=True
    ):
        text = message.upper()
        if text.startswith("SAFETY CAR DEPLOYED"):
            following = "SC"
        elif text.startswith(("VIRTUAL SAFETY CAR DEPLOYED", "VSC DEPLOYED")):
            following = "VSC"
        elif flag == "RED":
            following = "RED"
        elif text.startswith("TRACK CLEAR") or flag == "CHEQUERED":
            following = None
        else:
            continue
        if following == kind:
            continue
        if kind:
            phases.append((kind, since, float(time), on_lap))
        kind, since, on_lap = following, float(time), int(lap)
    if kind:
        phases.append((kind, since, None, on_lap))
    return phases


def restore_missed_lines(timed: pd.DataFrame) -> pd.DataFrame:
    """When the timing misses a car at the line, one lap lasts two and the next lasts no time.
    The end of the pair is right, so start the second lap a usual lap before it."""
    if "LapTimeSeconds" not in timed:
        return timed
    length = (timed["Time"] - timed["LapStartTime"]).dt.total_seconds()
    usual = length.groupby(timed["LapNumber"]).transform("median")
    line = timed["Time"] - pd.to_timedelta(usual, unit="s")
    drivers = timed.groupby("Driver")
    missed = (
        timed["LapTimeSeconds"].isna()
        & (length < usual / 10)
        & (drivers["LapNumber"].shift() == timed["LapNumber"] - 1)
        & (drivers["LapStartTime"].shift() < line)
    )
    before = missed.groupby(timed["Driver"]).shift(-1, fill_value=False)
    return timed.assign(
        LapStartTime=timed["LapStartTime"].mask(missed, line),
        Time=timed["Time"].mask(before, line.groupby(timed["Driver"]).shift(-1)),
    )


def end_unfinished_laps(timed: pd.DataFrame, retired: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """A lap cut short by a crash is timed to when the car was given up on, seconds or many minutes
    later. End it no later than a usual lap would, and say how long that usual lap is."""
    usual = pd.Series(dtype=float)
    if "LapTimeSeconds" not in timed:
        return timed, usual
    last = timed["LapNumber"] == timed.groupby("Driver")["LapNumber"].transform("max")
    short = last & timed["Driver"].isin(retired) & timed["LapTimeSeconds"].isna()
    length = (timed["Time"] - timed["LapStartTime"]).dt.total_seconds()
    typical = timed["LapNumber"].map(length[~short].groupby(timed["LapNumber"]).median())
    usual = typical[short].fillna(length[short])
    ends = timed["LapStartTime"] + pd.to_timedelta(usual.reindex(timed.index), unit="s")
    return timed.assign(Time=timed["Time"].where(~(ends < timed["Time"]), ends)), usual


def lead_changes(timed: pd.DataFrame) -> list[tuple[float, int, str, str]]:
    changes, leader = [], None
    for number, rows in timed.groupby("LapNumber"):
        first = rows.loc[rows["Time"].idxmin()]
        # A leader whose lap has no time hasn't lost the lead.
        if leader and leader != first["Driver"] and leader in set(rows["Driver"]):
            changes.append((first["Time"].total_seconds(), int(number), first["Driver"], leader))
        elif leader in set(timed.loc[timed["LapNumber"] > number, "Driver"]) - set(rows["Driver"]):
            continue
        leader = first["Driver"]
    return changes


def replay_moments(
    timed: pd.DataFrame,
    phases: list[tuple[str, float, float | None, int]],
    retired: list[str],
    unfinished: pd.Index,
) -> list[dict]:
    completed = timed.drop(index=unfinished)
    moments = [
        {"t": time, "lap": lap, "kind": "lead", "text": f"{driver} takes the lead from {previous}"}
        for time, lap, driver, previous in lead_changes(completed)
    ]
    moments += [
        {"t": start, "lap": lap, "kind": kind, "text": PHASE_NAMES[kind]}
        for kind, start, _, lap in phases
    ]
    for driver in retired:
        last = timed[timed["Driver"] == driver].iloc[-1]
        moments.append(
            {
                "t": last["Time"].total_seconds(),
                "lap": int(last["LapNumber"]),
                "kind": "out",
                "text": f"{driver} is out",
            }
        )
    if "LapTimeSeconds" in timed and timed["LapTimeSeconds"].notna().any():
        best = timed.loc[timed["LapTimeSeconds"].idxmin()]
        minutes, seconds = divmod(best["LapTimeSeconds"], 60)
        moments.append(
            {
                "t": best["Time"].total_seconds(),
                "lap": int(best["LapNumber"]),
                "kind": "fastest",
                "text": f"{best['Driver']} sets the fastest lap, {int(minutes)}:{seconds:06.3f}",
            }
        )
    return sorted(moments, key=lambda moment: moment["t"])


def _pit_visits(rows: pd.DataFrame, start: float) -> list[list[float]]:
    if "PitInTime" not in rows:
        return []
    visits = zip(rows["PitInTime"], rows["PitOutTime"].shift(-1), strict=True)
    return [
        [round(entry.total_seconds() - start, 1), round(leave.total_seconds() - start, 1)]
        for entry, leave in visits
        if pd.notna(entry) and pd.notna(leave)
    ]


def _replay_map(track: pd.DataFrame, map_corners: pd.DataFrame) -> dict:
    return {
        "track": np.round(track[["X", "Y"]].to_numpy(dtype=float)).astype(int).tolist(),
        "corners": [
            [round(float(x)), round(float(y)), str(label)]
            for x, y, label in zip(
                map_corners["X"], map_corners["Y"], map_corners["Label"], strict=True
            )
        ],
    }


def _padded(channel: pd.Series) -> list[int]:
    return np.pad(channel.to_numpy(dtype=int), 1, mode="edge").tolist()


def traced_laps(
    laps: pd.DataFrame, telemetry: pd.DataFrame, drivers: list[str]
) -> dict[str, pd.Series]:
    """Each driver's fastest lap, if the speed trace on file is of that lap."""
    best = {}
    for driver in drivers:
        own = laps[laps["Driver"] == driver].dropna(subset=["LapTimeSeconds"])
        lasted = telemetry.loc[telemetry["Driver"] == driver, "Time"].max()
        if own.empty or pd.isna(lasted):
            continue
        lap = own.loc[own["LapTimeSeconds"].idxmin()]
        # A few traces are of a quicker lap that was deleted, or stop partway round.
        if -0.05 < lap["LapTimeSeconds"] - lasted < 0.6:
            best[driver] = lap
    return best


def lap_duel(
    laps: pd.DataFrame,
    telemetry: pd.DataFrame,
    track: pd.DataFrame,
    map_corners: pd.DataFrame,
    drivers: list[str],
    styles: Styles,
) -> dict:
    """The replay's data for the drivers' fastest laps, all started at the same moment.

    Each car follows its own speed trace, so the gap between them changes corner by corner.
    """
    cars = []
    for driver, best in traced_laps(laps, telemetry, drivers).items():
        trace = telemetry[telemetry["Driver"] == driver]
        seconds, compound = float(best["LapTimeSeconds"]), best.get("Compound")
        age = best.get("TyreLife")
        color, dash = driver_style(styles, driver)
        # The trace starts and stops a few metres either side of the timing line.
        times = trace["Time"].to_numpy(dtype=float)
        speeds = trace["Speed"].to_numpy(dtype=float)
        distances = trace["Distance"].to_numpy(dtype=float)
        finish = distances[-1] + max(seconds - times[-1], 0) * speeds[-1] / 3.6
        times = np.clip(np.concatenate([[0], times, [seconds]]) / seconds, 0, 1)
        distances = np.concatenate([[0], distances, [finish]]) / finish
        cars.append(
            {
                "code": driver,
                "color": color,
                "shape": TEAMMATE_SYMBOLS.get(dash, "circle"),
                "out": False,
                "unfinished": None,
                "stops": [],
                "laps": [
                    [
                        1,
                        0,
                        round(seconds, 3),
                        compound if isinstance(compound, str) else None,
                        int(age) if pd.notna(age) else None,
                    ]
                ],
                "profile": [times.round(5).tolist(), distances.round(5).tolist()],
                "speeds": _padded(trace["Speed"]),
                "brakes": _padded(trace["Brake"]),
                "throttles": _padded(trace["Throttle"]),
            }
        )
    if not cars:
        return {}
    return {
        "duel": True,
        "laps": 1,
        "end": max(car["laps"][0][2] for car in cars),
        "phases": [],
        "moments": [],
        "radio": [],
        **_replay_map(track, map_corners),
        "profile": [[0, 1], [0, 1]],
        "cars": cars,
        "grid": [],
    }


def replay_data(
    laps: pd.DataFrame,
    track: pd.DataFrame,
    map_corners: pd.DataFrame,
    drivers: list[str],
    styles: Styles,
    profile: tuple[np.ndarray, np.ndarray] = LINEAR_PROFILE,
    total_laps: int = 0,
    grid: list[str] | None = None,
    messages: pd.DataFrame | None = None,
    radio: pd.DataFrame | None = None,
) -> dict:
    """What the browser needs to replay a race: every lap's start and end, the tyres, the pit
    visits, the key moments, the team radio, the track outline, and how a lap's time spreads
    over its distance.

    Times are seconds from the start. The browser places each car within its lap from the
    speed profile, so it can draw any moment, and works out gaps from the same numbers.
    """
    timed = laps.dropna(subset=["LapStartTime", "Time"]).sort_values(["Driver", "LapNumber"])
    if timed.empty:
        return {}
    start = timed.loc[timed["LapNumber"] == timed["LapNumber"].min(), "LapStartTime"].min()
    start = start.total_seconds()
    ends = timed.groupby("Driver")["Time"].max().dt.total_seconds() - start
    finished = timed.groupby("Driver")["LapNumber"].max() >= total_laps
    # The winner takes the flag first; anyone whose last lap ended before that retired.
    flag = ends[finished].min() if finished.any() else ends.max()
    retired = [driver for driver in drivers if driver in ends and ends[driver] < flag - 1]
    timed, usual = end_unfinished_laps(restore_missed_lines(timed), retired)
    compounds = timed["Compound"] if "Compound" in timed else pd.Series(None, index=timed.index)
    # Some laps miss their compound, but every lap of a stint is on the same set.
    if "Stint" in timed:
        compounds = compounds.groupby([timed["Driver"], timed["Stint"]]).transform("first")
    ages = timed["TyreLife"] if "TyreLife" in timed else pd.Series(np.nan, index=timed.index)
    end = float(ends.max())
    phases = [
        phase
        for phase in (neutral_phases(messages) if messages is not None else [])
        if 0 <= phase[1] - start < end
    ]
    cars = []
    for driver in drivers:
        rows = timed[timed["Driver"] == driver]
        if rows.empty:
            continue
        color, dash = driver_style(styles, driver)
        cars.append(
            {
                "code": driver,
                "color": color,
                "shape": TEAMMATE_SYMBOLS.get(dash, "circle"),
                "out": driver in retired,
                # How long its last lap would have taken, if it stopped partway round.
                "unfinished": next(iter(usual[usual.index.isin(rows.index)].round(3)), None),
                "stops": _pit_visits(rows, start),
                "laps": [
                    [
                        int(number),
                        round(lap_start.total_seconds() - start, 3),
                        round(lap_end.total_seconds() - start, 3),
                        compound if isinstance(compound, str) else None,
                        int(age) if pd.notna(age) else None,
                    ]
                    for number, lap_start, lap_end, compound, age in zip(
                        rows["LapNumber"],
                        rows["LapStartTime"],
                        rows["Time"],
                        compounds[rows.index],
                        ages[rows.index],
                        strict=True,
                    )
                ],
            }
        )
    moments = replay_moments(timed, phases, retired, usual.index)
    steps = np.linspace(0.0, 1.0, REPLAY_PROFILE_POINTS)
    return {
        "laps": total_laps,
        "end": round(end, 3),
        "phases": [
            [kind, round(since - start, 1), round(min(until - start, end) if until else end, 1)]
            for kind, since, until, _ in phases
        ],
        "moments": [moment | {"t": round(moment["t"] - start, 1)} for moment in moments],
        "radio": [
            [round(clip.Time - start, 1), clip.Driver, clip.Url]
            for clip in (radio.sort_values("Time").itertuples() if radio is not None else [])
            if 0 <= clip.Time - start <= end
        ],
        **_replay_map(track, map_corners),
        "profile": [steps.round(4).tolist(), np.interp(steps, *profile).round(4).tolist()],
        "cars": cars,
        # Everyone is level at the start, so the tower opens in grid order.
        "grid": grid or [],
    }


def lap_positions(laps: pd.DataFrame) -> pd.DataFrame:
    timed = laps.dropna(subset=["Time"])
    if "LapTimeSeconds" in timed:
        # The untimed last lap of a car that stopped short was never completed.
        last = timed["LapNumber"] == timed.groupby("Driver")["LapNumber"].transform("max")
        short = timed["LapNumber"] < timed["LapNumber"].max()
        timed = timed[~(last & short & timed["LapTimeSeconds"].isna())]
    timed = timed[["Driver", "LapNumber", "Time"]]
    ranks = timed.groupby("LapNumber")["Time"].rank(method="first").astype(int)
    return (
        timed.assign(Position=ranks)[["Driver", "LapNumber", "Position"]]
        .sort_values(["Driver", "LapNumber"])
        .reset_index(drop=True)
    )


def position_figure(
    positions: pd.DataFrame,
    drivers: list[str],
    styles: Styles,
    highlight: list[str] | None = None,
) -> go.Figure:
    highlighted = set(highlight or [])
    figure = go.Figure()
    labels = []
    for driver in sorted(drivers, key=lambda driver: not highlighted or driver in highlighted):
        driver_positions = positions[positions["Driver"] == driver]
        if driver_positions.empty:
            continue
        emphasis = not highlighted or driver in highlighted
        bold = bool(highlighted) and emphasis
        line = line_style(styles, driver, width=2.5 if bold else 1.5)
        if not emphasis:
            line["color"] = NEUTRAL
            line["dash"] = "solid"
        add_line(
            figure,
            line,
            x=driver_positions["LapNumber"],
            y=driver_positions["Position"],
            name=driver,
            mode="lines",
            hovertemplate=f"<b>{driver}</b> · lap %{{x}} · P%{{y}}<extra></extra>",
        )
        last = driver_positions.iloc[-1]
        labels.append(
            {
                "x": last["LapNumber"],
                "y": last["Position"],
                "text": f"<b>{driver}</b>" if bold else driver,
                "xanchor": "left",
                "xshift": 6,
                "showarrow": False,
                "font": {"size": 11},
            }
        )
    places = int(positions["Position"].max()) if not positions.empty else 1
    figure.update_yaxes(title="Position", range=[places + 0.5, 0.5], tick0=1, dtick=1)
    figure.update_xaxes(title="Lap")
    return finish(
        figure,
        max(420, 26 * places + 80),
        showlegend=False,
        annotations=labels,
        margin={"l": 10, "r": 50, "t": 20, "b": 10},
    )


def gap_to_leader(laps: pd.DataFrame) -> pd.DataFrame:
    timed = laps.dropna(subset=["Time"])[["Driver", "LapNumber", "Time"]]
    seconds = timed["Time"].dt.total_seconds()
    leader = seconds.groupby(timed["LapNumber"]).transform("min")
    return (
        timed.assign(Gap=seconds - leader)[["Driver", "LapNumber", "Gap"]]
        .sort_values(["Driver", "LapNumber"])
        .reset_index(drop=True)
    )


def neutralised_laps(laps: pd.DataFrame) -> dict[str, list[int]]:
    timed = laps.dropna(subset=["Time"])
    leaders = timed.loc[timed.groupby("LapNumber")["Time"].idxmin()]
    status = leaders.set_index("LapNumber")["TrackStatus"].fillna("").astype(str)
    safety_car = status[status.str.contains(SAFETY_CAR)].index
    virtual = status[
        status.apply(lambda codes: any(code in codes for code in VIRTUAL_SAFETY_CAR))
    ].index.difference(safety_car)
    return {"SC": [int(lap) for lap in safety_car], "VSC": [int(lap) for lap in virtual]}


def shade_neutralised(figure: go.Figure, neutralised: dict[str, list[int]]) -> None:
    for label, laps in neutralised.items():
        for lap in laps:
            figure.add_vrect(
                x0=lap - 0.5, x1=lap + 0.5, fillcolor=NEUTRAL, line_width=0, layer="below"
            )
        if laps:
            figure.add_annotation(
                x=laps[0],
                y=0,
                yref="paper",
                yanchor="bottom",
                text=label,
                showarrow=False,
                font={"size": 10},
                opacity=LABEL_OPACITY,
            )


def win_chance_figure(
    chances: pd.DataFrame, drivers: list[str], styles: Styles, neutralised: dict[str, list[int]]
) -> go.Figure:
    figure = go.Figure()
    shade_neutralised(figure, neutralised)
    for driver in drivers:
        rows = chances[chances["Driver"] == driver]
        add_line(
            figure,
            line_style(styles, driver, width=2.5),
            x=rows["Lap"],
            y=rows["Chance"] * 100,
            name=driver,
            mode="lines",
            showlegend=True,
            hovertemplate=f"<b>{driver}</b> · lap %{{x}} · %{{y:.0f}}%<extra></extra>",
        )
    figure.update_yaxes(title="Chance to win", range=[0, 101], ticksuffix="%")
    figure.update_xaxes(title="Lap (0 is before the start)")
    return finish(figure, 400)


def gap_figure(
    gaps: pd.DataFrame,
    drivers: list[str],
    styles: Styles,
    highlight: list[str] | None = None,
    neutralised: dict[str, list[int]] | None = None,
) -> go.Figure:
    highlighted = set(highlight or [])
    figure = go.Figure()
    shade_neutralised(figure, neutralised or {})
    for driver in sorted(drivers, key=lambda driver: not highlighted or driver in highlighted):
        driver_gaps = gaps[gaps["Driver"] == driver]
        if driver_gaps.empty:
            continue
        emphasis = not highlighted or driver in highlighted
        line = line_style(styles, driver, width=2.5 if highlighted and emphasis else 1.5)
        if not emphasis:
            line["color"] = NEUTRAL
            line["dash"] = "solid"
        add_line(
            figure,
            line,
            x=driver_gaps["LapNumber"],
            y=driver_gaps["Gap"],
            name=driver,
            mode="lines",
            showlegend=bool(highlighted) and emphasis,
            hovertemplate=f"<b>{driver}</b> · lap %{{x}} · +%{{y:.1f}} s<extra></extra>",
        )
    figure.update_yaxes(title="Gap to the leader (s)", autorange="reversed", rangemode="tozero")
    figure.update_xaxes(title="Lap")
    return finish(figure, 460)


def quick_laps(laps: pd.DataFrame, threshold: float = QUICK_LAP_THRESHOLD) -> pd.DataFrame:
    representative = representative_laps(laps)
    fastest = representative["LapTimeSeconds"].min()
    return representative[representative["LapTimeSeconds"] <= threshold * fastest]


def team_colors(laps: pd.DataFrame, styles: Styles) -> dict[str, str]:
    first_driver = laps.drop_duplicates("Team").set_index("Team")["Driver"]
    return {
        team: styles.get(driver, {}).get("color", FALLBACK_COLOR)
        for team, driver in first_driver.items()
    }


def team_pace(laps: pd.DataFrame) -> pd.DataFrame:
    median = quick_laps(laps).groupby("Team")["LapTimeSeconds"].median().sort_values()
    return pd.DataFrame(
        {"Team": median.index, "Median": median.to_numpy(), "Gap": median.to_numpy() - median.min()}
    )


def team_pace_figure(laps: pd.DataFrame, styles: Styles) -> go.Figure:
    quick = quick_laps(laps)
    colors = team_colors(quick, styles)
    figure = go.Figure()
    for team in team_pace(laps)["Team"]:
        figure.add_trace(
            go.Box(
                y=quick.loc[quick["Team"] == team, "LapTimeSeconds"],
                name=team,
                fillcolor=rgba(colors[team], 0.55),
                line={"color": edge(colors[team]), "width": 1.5},
                boxpoints=False,
                yhoverformat=".3f",
            )
        )
    figure.update_xaxes(tickangle=-30)
    figure.update_yaxes(title="Lap time (s)")
    return finish(figure, 440, showlegend=False)


def lap_distribution_figure(
    laps: pd.DataFrame,
    drivers: list[str],
    styles: Styles,
    compound_colors: dict[str, str],
) -> go.Figure:
    groups = [(driver, laps[laps["Driver"] == driver]) for driver in drivers]
    groups = [(driver, rows) for driver, rows in groups if rows["LapTimeSeconds"].nunique() > 1]
    figure = go.Figure()
    rng = np.random.default_rng(0)
    scattered = []
    for position, (driver, driver_laps) in enumerate(groups):
        color = driver_style(styles, driver)[0]
        figure.add_trace(
            go.Violin(
                x=np.full(len(driver_laps), position),
                y=driver_laps["LapTimeSeconds"],
                name=driver,
                width=0.8,
                points=False,
                fillcolor=rgba(color, 0.3),
                line={"color": edge(color), "width": 1},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        jitter = position + rng.uniform(-0.15, 0.15, len(driver_laps))
        scattered.append(driver_laps.assign(Position=jitter))

    if scattered:
        points = pd.concat(scattered)
        compounds = points["Compound"].fillna(UNKNOWN_COMPOUND)
        for compound in compound_order(compounds.unique().tolist(), compound_colors):
            rows = points[compounds == compound]
            figure.add_trace(
                go.Scatter(
                    x=rows["Position"],
                    y=rows["LapTimeSeconds"],
                    name=compound,
                    mode="markers",
                    marker={
                        "color": compound_colors.get(compound, FALLBACK_COLOR),
                        "size": 6,
                        "line": {"color": OUTLINE, "width": 0.5},
                    },
                    customdata=np.column_stack(
                        [
                            rows["Driver"],
                            rows["LapNumber"].astype(int),
                            rows["LapTimeSeconds"].map(format_seconds),
                        ]
                    ),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> · lap %{customdata[1]}<br>"
                        f"%{{customdata[2]}} · {compound}<extra></extra>"
                    ),
                )
            )
    figure.update_xaxes(
        tickmode="array",
        tickvals=list(range(len(groups))),
        ticktext=[driver for driver, _ in groups],
        range=[-0.6, len(groups) - 0.4],
    )
    figure.update_yaxes(title="Lap time (s)")
    return finish(figure, 460, violinmode="overlay", legend_title_text="Compound")


def speed_map_figure(
    track: pd.DataFrame, map_corners: pd.DataFrame, trace: pd.DataFrame
) -> go.Figure:
    fractions = np.linspace(0.0, 1.0, MAP_POINTS)
    x, y = track_points(track, fractions)
    distance = trace["Distance"].to_numpy(dtype=float)
    speed = np.interp(fractions * distance[-1], distance, trace["Speed"].to_numpy(dtype=float))
    figure = track_figure(track)
    figure.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker={
                "color": speed,
                "colorscale": "Plasma",
                "size": 7,
                "colorbar": {
                    "title": {"text": "Speed (km/h)", "side": "top"},
                    "orientation": "h",
                    "x": 0.5,
                    "xanchor": "center",
                    "y": -0.02,
                    "yanchor": "top",
                    "len": 0.6,
                    "thickness": 12,
                },
            },
            hovertemplate="%{marker.color:.0f} km/h<extra></extra>",
            showlegend=False,
        )
    )
    figure.add_trace(corner_labels(map_corners))
    return finish(figure, 520)


def mini_sector_times(trace: pd.DataFrame, sectors: int = MINI_SECTORS) -> np.ndarray:
    distance = trace["Distance"].to_numpy(dtype=float)
    boundaries = np.linspace(0.0, 1.0, sectors + 1) * distance[-1]
    return np.diff(np.interp(boundaries, distance, _elapsed(trace)))


def faster_by_sector(traces: dict[str, pd.DataFrame], sectors: int = MINI_SECTORS) -> np.ndarray:
    drivers = list(traces)
    times = np.vstack([mini_sector_times(traces[driver], sectors) for driver in drivers])
    return np.array(drivers)[times.argmin(axis=0)]


def _shade(color: str, factor: float) -> str:
    return "#" + "".join(f"{round(channel * factor):02x}" for channel in rgb(color))


def distinct_colors(drivers: list[str], styles: Styles) -> dict[str, str]:
    colors: dict[str, str] = {}
    for driver in drivers:
        color = styles.get(driver, {}).get("color", FALLBACK_COLOR)
        colors[driver] = _shade(color, 0.55) if color in colors.values() else color
    return colors


def dominance_map_figure(
    track: pd.DataFrame,
    map_corners: pd.DataFrame,
    traces: dict[str, pd.DataFrame],
    styles: Styles,
    sectors: int = MINI_SECTORS,
) -> go.Figure:
    drivers = list(traces)
    winners = faster_by_sector(traces, sectors)
    colors = distinct_colors(drivers, styles)
    fractions = np.linspace(0.0, 1.0, MAP_POINTS)
    x, y = track_points(track, fractions)
    sector = np.minimum((fractions * sectors).astype(int), sectors - 1)
    figure = track_figure(track)
    shown: set[str] = set()
    for number in range(sectors):
        inside = np.flatnonzero(sector == number)
        points = np.append(inside, min(inside[-1] + 1, len(fractions) - 1))
        driver = str(winners[number])
        figure.add_trace(
            go.Scatter(
                x=x[points],
                y=y[points],
                mode="lines",
                line={"color": colors[driver], "width": 6},
                name=f"{driver} ({(winners == driver).sum()} of {sectors})",
                legendgroup=driver,
                legendrank=drivers.index(driver),
                showlegend=driver not in shown,
                hovertemplate=f"Mini-sector {number + 1}: {driver} faster<extra></extra>",
            )
        )
        shown.add(driver)
    figure.add_trace(corner_labels(map_corners))
    return finish(figure, 520, legend_title_text="Faster in")


@dataclass(frozen=True)
class FastestLap:
    driver: str
    lap: int
    time: pd.Timedelta


@dataclass(frozen=True)
class RaceSummary:
    fastest: FastestLap | None
    pit_stops: int
    safety_car_laps: int
    virtual_safety_car_laps: int
    red_flag: bool
    laps_led: dict[str, int]
    lead_changes: int


def race_summary(laps: pd.DataFrame, winner: str) -> RaceSummary:
    personal_bests = laps[laps["IsPersonalBest"]].dropna(subset=["LapTime"])
    fastest = None
    if not personal_bests.empty:
        best = personal_bests.loc[personal_bests["LapTime"].idxmin()]
        fastest = FastestLap(str(best["Driver"]), int(best["LapNumber"]), best["LapTime"])

    status = laps["TrackStatus"].fillna("").astype(str)
    red_flag = status.str.contains(RED_FLAG)
    winner_status = status[laps["Driver"] == winner]
    safety_car = winner_status.str.contains(SAFETY_CAR)
    virtual = winner_status.apply(lambda codes: any(code in codes for code in VIRTUAL_SAFETY_CAR))

    leaders = pd.Series(dtype=str)
    if "Time" in laps.columns:
        positions = lap_positions(laps)
        top = positions[positions["Position"] == 1].set_index("LapNumber")["Driver"].sort_index()
        if not top.empty:
            # A lap missing from the timing went to whoever led both before and after it.
            every = top.reindex(np.arange(top.index.min(), top.index.max() + 1))
            leaders = every.ffill().where(every.ffill() == every.bfill()).dropna()
    led = leaders.value_counts()

    ordered = laps.sort_values(["Driver", "LapNumber"])
    next_stint = ordered.groupby("Driver")["Stint"].shift(-1)
    stops = (
        ordered["PitInTime"].notna()
        & next_stint.notna()
        & (next_stint != ordered["Stint"])
        & ~red_flag.loc[ordered.index]
    )

    return RaceSummary(
        fastest=fastest,
        pit_stops=int(stops.sum()),
        safety_car_laps=int(safety_car.sum()),
        virtual_safety_car_laps=int((virtual & ~safety_car).sum()),
        red_flag=bool(red_flag.any()),
        laps_led={str(driver): int(count) for driver, count in led.items()},
        lead_changes=max(int((leaders != leaders.shift()).sum()) - 1, 0),
    )
