import numpy as np
import pandas as pd
import pytest

from lisnoise.airport import FEET, RunwayEnd
from lisnoise.anp import load_aircraft
from lisnoise.motion import TOUCHDOWN_M, arrival_path, fit_lines, simplify, start_of_roll
from lisnoise.thrust import Air

NORTH = RunwayEnd("36", x=0.0, y=0.0, heading=0.0, elevation_m=0.0, displaced_m=0.0)


def test_simplify_keeps_the_corner():
    x = np.array([0.0, 100, 200, 200, 200])
    y = np.array([0.0, 2, 0, 100, 200])  # 2 m off a straight line, then a corner
    assert simplify(x, y).tolist() == [0, 2, 4]


def test_fit_lines_gives_the_value_and_the_slope():
    s = np.arange(0, 10000, 100.0)
    fit = fit_lines(s, 1000 - 0.05 * s, [2000, 5000])
    assert fit.value == pytest.approx([900, 750])
    assert fit.slope == pytest.approx([-0.05, -0.05])


def test_fit_lines_ignores_missing_values():
    s = np.arange(0, 10000, 100.0)
    values = 0.1 * s
    values[::3] = np.nan
    assert fit_lines(s, values, [4000]).value == pytest.approx([400])


def test_a_made_up_landing():
    before = np.arange(20000, 0, -200.0)
    flight = pd.DataFrame({
        "x": 0.0, "y": -before,  # straight in from the south
        "alt_baro": (15.24 + before * np.tan(np.radians(3))) / FEET,
        "metar_qnh": 1013.25, "gs": 140.0, "ias": 138.0, "roll": 0.0,
    })
    profile, track_s, x, y = arrival_path(flight, NORTH, load_aircraft("A320-211"), Air(15.0, 1013.25, 0.0))
    points = pd.DataFrame(profile)
    slope = (points["z"].diff() / points["s"].diff()).to_numpy()[1:15]
    assert slope == pytest.approx(-np.tan(np.radians(3)), abs=1e-4)
    touchdown = points[points["s"] == 0].iloc[0]
    assert touchdown["z"] == 0
    assert np.interp(0, track_s, y) == pytest.approx(TOUCHDOWN_M)  # 291 m past the threshold


def test_start_of_roll():
    ground = pd.DataFrame({"x": [-50.0, 0, 1, 0], "y": [0.0, 60, 70, 400], "gs": [10.0, 2, 8, 80]})
    assert start_of_roll(ground, NORTH) == pytest.approx(70)  # the last slow position on the centre line
    assert start_of_roll(ground.iloc[:0], NORTH) == 0
