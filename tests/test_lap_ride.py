import numpy as np
import pandas as pd
import pytest

from src import telemetry
from views import lap_ride


def trace(speed: float, start: float) -> pd.DataFrame:
    distance = np.linspace(start, 1000.0, 200)
    return pd.DataFrame(
        {
            "Distance": distance,
            "Speed": np.full(200, speed * 3.6),
            "Time": distance / speed,
            "Throttle": np.full(200, 100),
        }
    )


def test_cars_sampled_at_different_points_start_level():
    traces = {"VER": trace(50.0, 25.0), "PIA": trace(40.0, 10.0)}
    times = {"VER": 20.0, "PIA": 25.0}
    angle = np.linspace(0, 2 * np.pi, 100)
    track = pd.DataFrame({"X": np.cos(angle), "Y": np.sin(angle)})

    data = lap_ride.ride_data(track, traces, times, {"VER": "#0000FF", "PIA": "#FF8000"})

    first, second = data["cars"]
    assert first["points"][0] == second["points"][0]
    assert data["gap"][0] == pytest.approx(0.125, abs=0.01)
    assert data["gap"][-1] == pytest.approx(5.0, abs=0.05)
    assert first["throttle"][0] == 100
    assert len(second["points"]) > len(first["points"])


def test_the_first_sample_is_timed_from_the_line():
    assert telemetry.elapsed(trace(50.0, 25.0))[0] == pytest.approx(0.5)
