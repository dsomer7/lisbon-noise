import pandas as pd
import pytest

from lisnoise.airport import RunwayEnd
from lisnoise.quality import (
    add_qnh,
    altitude_above_sea,
    distance_to_threshold,
    emitter_categories,
    glide_path_ft,
    go_arounds,
    offset_from_centre_line,
    time_steps,
)

NORTH = RunwayEnd(name="36", x=0, y=-1000, heading=0.0, elevation_m=100, displaced_m=200)


def test_standard_pressure_needs_no_correction():
    assert altitude_above_sea(3000, 1013.25) == 3000


def test_high_pressure_means_higher_than_it_says():
    assert altitude_above_sea(3000, 1028) == pytest.approx(3000 + 14.75 * 27.3)


def test_distance_to_threshold():
    # The threshold is 200 m up the runway from its end, at y = -800.
    assert distance_to_threshold(0, -800, NORTH) == pytest.approx(0)
    assert distance_to_threshold(0, -3800, NORTH) == pytest.approx(3000)
    assert distance_to_threshold(500, -800, NORTH) == pytest.approx(0)  # beside it: still 0
    assert distance_to_threshold(0, 0, NORTH) == pytest.approx(-800)


def test_offset_from_centre_line():
    assert offset_from_centre_line(0, -3800, NORTH) == pytest.approx(0)
    assert offset_from_centre_line(300, -3800, NORTH) == pytest.approx(300)  # east: right of a northbound landing
    assert offset_from_centre_line(-300, -3800, NORTH) == pytest.approx(-300)


def test_glide_path():
    at_threshold = 100 / 0.3048 + 50
    assert glide_path_ft(0, NORTH) == pytest.approx(at_threshold)
    # 3° is about 52 m per kilometre, roughly 300 ft per nautical mile.
    assert glide_path_ft(1852, NORTH) - at_threshold == pytest.approx(318, abs=1)


def test_time_steps_restart_at_each_flight():
    air = pd.DataFrame({
        "flight": [0, 0, 0, 1, 1],
        "time": pd.to_datetime(["2026-12-02 12:00:00", "2026-12-02 12:00:02", "2026-12-02 12:00:07",
                                "2026-12-02 12:00:08", "2026-12-02 12:00:09"]),
    })
    assert time_steps(air).tolist()[1:3] == [2, 5]
    assert time_steps(air).isna().tolist() == [True, False, False, True, False]


def test_add_qnh_takes_the_latest_report():
    air = pd.DataFrame({"flight": [0, 0], "time": pd.to_datetime(["2026-12-02 10:10", "2026-12-02 10:40"])})
    metars = pd.DataFrame({"time": pd.to_datetime(["2026-12-02 10:00", "2026-12-02 10:30"]),
                           "qnh": [1027, 1029]})
    assert add_qnh(air, metars)["metar_qnh"].tolist() == [1027, 1029]


def test_emitter_categories():
    data = {"trace": [
        [0, 38.7, -9.1, 1000, 120, 0, 0, 0, {"category": "A7", "nic": 8}, "adsb_icao"],
        [1, 38.7, -9.1, 1000, 120, 0, 0, 0, None, "adsb_icao"],
        [2, 38.7, -9.1, 1000, 120, 0, 0, 0, {"nic": 8}, "adsb_icao"],
    ]}
    assert emitter_categories(data) == {"A7"}


def test_go_around():
    # Flight 0 descends and lands. Flight 1 descends to 600 ft, climbs to 3000, comes back and lands.
    altitudes = {0: [3000, 2000, 1000, 400], 1: [3000, 2000, 600, 1500, 3000, 2000, 1000, 400]}
    rows = [{"flight": f, "x": 0, "y": -5000, "alt_baro": alt} for f, alts in altitudes.items() for alt in alts]
    assert go_arounds(pd.DataFrame(rows)) == [1]


def test_climbs_far_away_dont_count():
    rows = [{"flight": 0, "x": 0, "y": -30_000, "alt_baro": alt} for alt in [3000, 2000, 4000]]
    assert go_arounds(pd.DataFrame(rows)) == []