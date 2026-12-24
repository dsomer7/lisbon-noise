import numpy as np
import pandas as pd
import pytest

from lisnoise.measured import closest_approach, match_passes, measure_event

START = pd.Timestamp("2026-12-02 12:00", tz="UTC")


def flying_north(x=0.0):
    """Two positions only, 20 s apart: from 1000 m south of the origin to 400 m north of it."""
    return pd.DataFrame({"time": [START, START + pd.Timedelta(seconds=20)], "x": [x, x], "y": [-1000.0, 400.0]})


def test_closest_approach_lies_between_the_positions():
    time, distance = closest_approach(flying_north(x=30.0), 0, 0)
    assert distance == pytest.approx(30)
    assert time - START.timestamp() == pytest.approx(20 * 1000 / 1400)


def test_closest_approach_at_the_end_of_a_track():
    time, distance = closest_approach(flying_north(), 0, 700)
    assert distance == pytest.approx(300)
    assert time == START.timestamp() + 20


def test_match_needs_the_same_aircraft_and_time():
    ours = pd.DataFrame({"flight": [1, 2, 3], "icao": ["aaaaaa", "aaaaaa", "bbbbbb"], "time": [100.0, 5000.0, 102.0]})
    heard = pd.DataFrame({"icao": ["aaaaaa", "bbbbbb", "aaaaaa", "cccccc"], "time": [104.0, 200.0, 4998.0, 100.0]})
    matched = match_passes(ours, heard).set_index(["icao", "time"])["flight"]
    assert matched["aaaaaa", 104.0] == 1
    assert matched["aaaaaa", 4998.0] == 2
    assert np.isnan(matched["bbbbbb", 200.0])  # the right aircraft, but a minute and a half off
    assert np.isnan(matched["cccccc", 100.0])  # the right time, but another aircraft


def readings(level, seconds=60):
    return pd.DataFrame({"time": np.arange(seconds, dtype=float), "level": np.full(seconds, float(level))})


def test_a_steady_sound():
    event = measure_event(readings(70), 30)
    # 29 intervals of a second at 70 dB: 14.6 dB more than one second of it.
    assert event.sel == pytest.approx(70 + 10 * np.log10(29))
    assert (event.highest, event.gap_s) == (70, 1)


def test_a_hole_in_the_readings():
    levels = readings(70).drop([28, 29, 30])
    assert measure_event(levels, 30).gap_s == 4
    assert np.isnan(measure_event(levels, 500).sel)  # nothing at all there
