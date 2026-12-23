"""Write the models' answers as static JSON, for the Raycast extension to read."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src import (
    analysis,
    championship,
    degradation,
    ideal_lap,
    predictions,
    races,
    seasons,
    strategy,
)

SCHEMA_VERSION = 1
STINTS = (10, 20, 30)
PLANS_SHOWN = 3
# Shorter runs are retirements, whose plan says nothing.
TIMED_SHARE = 0.9
# From scripts/backtest.py in formula-analyst-mcp, December 2026: this repo has no backtest for it.
TITLE_ERROR = {
    "favorite_average_chance": 0.915,
    "favorite_won_title": 0.833,
    "method": (
        "The favorite after each of 84 rounds in 2018 to 2026 with the title still open. That "
        "is only nine titles, and it was overconfident: in 2025 a favorite given up to 99% lost."
    ),
}


def write(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # NaN isn't valid JSON, so fail here and not in the reader.
    text = json.dumps({"schema_version": SCHEMA_VERSION} | content, allow_nan=False)
    path.write_text(text + "\n")


def prediction(
    table: pd.DataFrame, metrics: dict, year: int, round_number: int, names: dict[str, str]
) -> dict[str, Any] | None:
    rows = table[(table["Year"] == year) & (table["Round"] == round_number)]
    if rows.empty or not metrics:
        return None
    record = predictions.season_record(table, year)
    return {
        "order": [
            {
                "predicted": int(row.Predicted),
                "driver": row.Driver,
                "name": names.get(row.Driver, row.Driver),
                "team": row.Team,
                "qualified": None if pd.isna(row.QualiPosition) else int(row.QualiPosition),
                "finished": None if pd.isna(row.Position) else int(row.Position),
            }
            for row in rows.sort_values("Predicted").itertuples()
        ],
        "season_record": {
            "races": len(record),
            "winners_called": int(record["Called"].sum()),
            "winners_from_pole": int((record["WinnerFrom"] == 1).sum()),
            "podium_places_called": int(record["Podium"].sum()),
            "average_places_off": round(float(record["ModelError"].mean()), 2),
            "qualifying_order_places_off": round(float(record["GridError"].mean()), 2),
        }
        if len(record)
        else None,
        "model_error": {
            "model": metrics["model"],
            "qualifying_order": metrics["qualifying"],
            "method": f"{metrics['folds']}-fold cross-validation grouped by race, "
            f"over {metrics['races']} races",
        },
    }


def tyre_error(metrics: dict) -> dict[str, Any]:
    return {
        "mean_abs_error_seconds_per_lap": metrics["mae"]["model"],
        "straight_line_per_compound": metrics["mae"]["baseline"],
        "assuming_no_wear": metrics["mae"]["no_wear"],
        "method": f"{metrics['folds']}-fold cross-validation grouped by race, "
        f"over {metrics['races']} races and {metrics['laps']} laps",
    }


def stint_loss(curves: pd.DataFrame, laps: int) -> dict[str, dict[str, float]]:
    """Seconds lost to wear, on the last lap and over the stint, against a set that stays fresh."""
    last = degradation.loss_after(curves, laps)
    total = dict.fromkeys(last, 0.0)
    for lap in range(1, laps + 1):
        loss = degradation.loss_after(curves, lap)
        total = {compound: total[compound] + loss[compound] for compound in total}
    return {
        compound: {"last_lap": round(last[compound], 2), "stint_total": round(total[compound], 1)}
        for compound in last
    }


def tyres(curves: pd.DataFrame, metrics: dict) -> dict[str, Any]:
    longest = curves.groupby("Compound")["TyreLife"].max() - degradation.FRESH_TYRE_AGE
    return {
        "seconds_lost": {str(laps): stint_loss(curves, laps) for laps in STINTS},
        # Past this the model has too few real stints to go on, so it gives no number.
        "longest_predicted_laps": {compound: int(most) for compound, most in longest.items()},
        "model_error": tyre_error(metrics),
    }


def strategies(
    race: races.Race, curves: pd.DataFrame, metrics: dict, names: dict[str, str]
) -> dict[str, Any] | None:
    """Every driver's real plan against the model's best. None if the race can't be modelled."""
    laps, total = race.laps, race.total_laps
    offsets = strategy.compound_offsets(laps, total, list(degradation.DRY_COMPOUNDS))
    loss = strategy.pit_loss(strategy.pit_stops(laps))
    ranked = strategy.plans(curves, offsets, total, loss) if loss and len(offsets) > 1 else []
    if not ranked:
        return None
    longest = curves.groupby("Compound")["TyreLife"].max()

    def timed(compounds: tuple[str, ...], pit_laps: tuple[int, ...]) -> dict[str, Any]:
        time = strategy.plan_time((compounds, pit_laps), curves, offsets, total, loss)
        row = {
            "tyres": list(compounds),
            "pit_laps": list(pit_laps),
            "gap_seconds": None if time is None else round(time - ranked[0].time, 1),
            "note": None,
        }
        if time is None:
            return row | {"note": "Uses a tire the model can't time in this race."}
        bounds = (0, *pit_laps, total)
        too_long = {
            compound.lower()
            for compound, start, end in zip(compounds, bounds, bounds[1:], strict=False)
            if end - start > longest[compound]
        }
        if too_long:
            # Wear is held flat past the end of the curve, which flatters the plan.
            tyre = " and ".join(sorted(too_long))
            row["note"] = f"Runs the {tyre} past the model's range, so the time is optimistic."
        return row

    def real(code: str) -> dict[str, Any]:
        done = laps.loc[(laps["Driver"] == code) & laps["Time"].notna(), "LapNumber"].max()
        done = 0 if pd.isna(done) else int(done)
        plan = strategy.driver_plan(laps, code)
        row = {
            "driver": code,
            "name": names.get(code, code),
            "finished": race.order.index(code) + 1,
            "laps_completed": done,
        }
        if done < TIMED_SHARE * total:
            note = f"Completed {done} of {total} laps, so the plan isn't timed."
            return row | {
                "tyres": list(plan[0]),
                "pit_laps": list(plan[1]),
                "gap_seconds": None,
                "note": note,
            }
        return row | timed(*plan)

    def best(stops: int) -> list[dict[str, Any]]:
        options = [option for option in ranked if len(option.pit_laps) == stops]
        return [timed(option.compounds, option.pit_laps) for option in options[:PLANS_SHOWN]]

    warnings = []
    if laps["Compound"].isin(ideal_lap.WET_TYRES).any():
        warnings.append("Wet tires were used, but every plan here assumes a dry race throughout.")
    if laps["TrackStatus"].fillna("").astype(str).str.contains(analysis.RED_FLAG).any():
        warnings.append("The race was red-flagged, when tires can be changed without a pit stop.")
    return {
        "laps": total,
        "pit_loss_seconds": round(loss, 1),
        "drivers": [real(code) for code in race.drivers],
        "one_stop_plans": best(1),
        "two_stop_plans": best(2),
        "warnings": warnings,
        "model_error": tyre_error(metrics)
        | {"note": "This is the tire model's error. The gaps between plans have no backtest."},
    }


def title(season: seasons.Season, after_round: int) -> dict[str, Any]:
    year, schedule, results = season.year, season.schedule, season.results
    tables = {
        number: championship.standings(results, number)
        for number in season.completed_rounds
        if number <= after_round
    }
    outlook = championship.title_outlook(tables, schedule, year, after_round, "Driver")
    is_open = outlook["Status"].iloc[0] == "Leader"
    chances = pd.Series(dtype=float)
    if is_open:
        chances = championship.title_chances(
            results, outlook, schedule, year, after_round, "Driver"
        )

    def contender(row: Any) -> dict[str, Any]:
        fighting = row.Status == "In the fight"
        chance = chances.get(row.Driver)
        return {
            "driver": row.Driver,
            "name": row.Name,
            "team": row.Team,
            "points": float(row.Points),
            "status": row.Status,
            # The maths still allows either, so never a flat 0 or 100.
            "chance_percent": None
            if chance is None
            else round(min(max(float(chance) * 100, 0.01), 99.99), 2),
            "must_outscore_leader_by": float(row.Needed) if fighting else None,
            "leader_may_score_up_to": float(row.Allowed) if fighting else None,
            "champion_by_winning_everything": bool(row.InControl) if fighting else None,
            "clinch_round": None if fighting or pd.isna(row.Clinch) else int(row.Clinch),
        }

    alive = outlook[outlook["Status"].isin(["Leader", "Champion", "In the fight"])]
    return {
        "year": year,
        "after_round": after_round,
        "event": season.event_name(after_round),
        "decided": not is_open,
        "races_left": int((schedule["Round"] > after_round).sum()),
        "points_left": int(championship.remaining_points(schedule, year, after_round)),
        "contenders": [contender(row) for row in alive.itertuples(index=False)],
        "model_error": TITLE_ERROR,
    }


def next_race(index: list[dict[str, Any]], now: pd.Timestamp) -> dict[str, Any] | None:
    """The first race still to start. None in winter, until the new calendar is saved."""
    ahead = [
        {"year": season["year"], "round": race["round"]}
        for season in index
        for race in season["rounds"]
        if pd.Timestamp(race["date"]) > now.tz_localize("UTC")
    ]
    return min(ahead, key=lambda race: (race["year"], race["round"]), default=None)


def export(root: Path, out: Path, now: pd.Timestamp) -> int:
    """Write every file and return how many. `now` is in UTC, without a zone."""
    race_metrics, table = predictions.load_metrics(root), predictions.load_predictions(root)
    tyre_metrics, all_curves = degradation.load_metrics(root), degradation.load_curves(root)
    saved = races.saved_races(root)
    paths = {(int(row.Year), int(row.Round)): row.Path for row in saved.itertuples()}
    index, files = [], 0
    for year in sorted(seasons.saved_seasons(root), reverse=True):
        season = seasons.load_season(year, root)
        done = season.completed_rounds
        # Early in a season a new driver has no result yet, so their code stands in.
        names = dict(zip(season.results["Driver"], season.results["Name"], strict=True))
        rounds = []
        for weekend in season.schedule.sort_values("Round").itertuples():
            number = int(weekend.Round)
            curves = degradation.race_curves(all_curves, year, number)
            has_curves = bool(tyre_metrics) and not curves.empty
            path = paths.get((year, number))
            found = {
                "prediction": prediction(table, race_metrics, year, number, names),
                "tyres": tyres(curves, tyre_metrics) if has_curves else None,
                "strategy": strategies(races.read_race(path), curves, tyre_metrics, names)
                if has_curves and path
                else None,
            }
            about = {"year": year, "round": number, "event": weekend.EventName}
            for name, content in found.items():
                if content:
                    write(out / str(year) / str(number) / f"{name}.json", about | content)
                    files += 1
            rounds.append(
                {
                    "round": number,
                    "event": weekend.EventName,
                    "country": weekend.Country,
                    "date": f"{weekend.Date:%Y-%m-%dT%H:%M:%SZ}",
                    "raced": number in done,
                }
                | {name: content is not None for name, content in found.items()}
            )
        if done:
            write(out / str(year) / "title.json", title(season, done[-1]))
            files += 1
        index.append({"year": year, "title": bool(done), "rounds": rounds})
    write(
        out / "index.json",
        {
            "generated_at": f"{now:%Y-%m-%dT%H:%M:%SZ}",
            "seasons": index,
            "next": next_race(index, now),
        },
    )
    return files + 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=races.DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("site/v1"))
    args = parser.parse_args()
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    print(f"Wrote {export(args.data, args.out, now)} files to {args.out}.")
