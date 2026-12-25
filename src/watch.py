"""How good past races were to watch, without saying who did what."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import analysis

NEUTRALISED = "4567"  # safety car, red flag and virtual safety car in TrackStatus
CLOSE_FINISH = 1.5  # seconds


def race_stats(laps: pd.DataFrame, total_laps: int) -> dict[str, float]:
    """On-track overtakes and lead changes, and the gap at the flag (NaN behind a safety car).

    Lap 1, laps with a safety car or red flag and the one after a red flag, cars pitting on
    that lap and a retiring car's last lap don't count.
    """
    timed = laps.dropna(subset=["Time"])
    times = timed.pivot_table(index="LapNumber", columns="Driver", values="Time", aggfunc="first")
    times = times.apply(lambda column: column.dt.total_seconds())
    status = timed.groupby("LapNumber")["TrackStatus"].agg(lambda codes: "".join(codes.fillna("")))
    stopped = timed[timed["PitInTime"].notna() | timed["PitOutTime"].notna()]
    stopped = set(zip(stopped["LapNumber"], stopped["Driver"], strict=True))
    last = timed.groupby("Driver")["LapNumber"].max()
    retired = {(lap, driver) for driver, lap in last.items() if lap < total_laps - 2}

    passes = set()
    for lap in times.index[1:]:
        before = lap - 1
        if before not in times.index or set(status[lap]) & set(NEUTRALISED):
            continue
        if "5" in status[before]:
            continue
        pair = times.loc[[before, lap]].dropna(axis=1)
        drivers = [d for d in pair.columns if (lap, d) not in stopped | retired]
        old, new = pair[drivers].to_numpy()
        passed = (old[:, None] > old[None, :]) & (new[:, None] < new[None, :])
        passes |= {(int(lap), drivers[a], drivers[b]) for a, b in np.argwhere(passed)}

    leads = sum(
        (lap, driver, previous) in passes
        for _, lap, driver, previous in analysis.lead_changes(timed)
    )
    final = times.iloc[-1].dropna().nsmallest(2)
    under_caution = set(status.iloc[-1]) & set(NEUTRALISED)
    gap = np.nan if len(final) < 2 or under_caution else final.iloc[1] - final.iloc[0]
    return {"Overtakes": len(passes), "LeadChanges": leads, "Gap": float(gap)}


def rank(stats: pd.DataFrame) -> pd.DataFrame:
    """Best first, with plain reasons."""
    overtaking = stats["Overtakes"].rank(pct=True)
    leading = stats["LeadChanges"].rank(pct=True)
    closeness = stats["Gap"].rank(pct=True, ascending=False).fillna(0)
    reasons = []
    for row, share in zip(stats.itertuples(), overtaking, strict=True):
        why = []
        if share >= 0.8:
            why.append("lots of overtaking")
        elif share >= 0.6:
            why.append("plenty of overtaking")
        if row.LeadChanges >= 3:
            why.append("many lead changes")
        elif row.LeadChanges:
            why.append("the lead changed on track")
        if row.Gap <= CLOSE_FINISH:
            why.append("close finish")
        reasons.append(", ".join(why).capitalize() or "A quieter race")
    ranked = stats.assign(Score=overtaking + leading + closeness, Why=reasons)
    return ranked.sort_values("Score", ascending=False, kind="stable")
