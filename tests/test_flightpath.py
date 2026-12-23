import numpy as np
import pytest

from lisnoise.flightpath import Point, between, build_segments, cut_by_height, cut_by_speed, subdivide

ROLL = [Point(0, 0, 0, 20000), Point(1600, 0, 75, 16000)]


def test_take_off_roll_like_doc_29s_example():
    # Volume 2, figure 3-5: 1600 m to reach 75 m/s gives 8 segments ending at these distances.
    points = subdivide(ROLL)
    assert [p.s for p in points] == pytest.approx([0, 25, 100, 225, 400, 625, 900, 1225, 1600])
    assert [p.p for p in points[:3]] == pytest.approx([20000, 19500, 19000])  # equal steps of power


def test_initial_climb_like_doc_29s_example():
    # Volume 2, §3.6.4: a climb to 304.8 m is cut at 17.2 m, 37.8 m and so on: 6 cuts in all.
    cuts = cut_by_height(Point(0, 0, 80, 20000), Point(3000, 304.8, 80, 20000))
    assert len(cuts) == 6
    assert [p.z for p in cuts[:2]] == pytest.approx([17.2, 37.7], abs=0.1)


def test_level_or_steady_flight_is_not_cut():
    a, b = Point(0, 500, 80, 1000), Point(5000, 500, 85, 1000)
    assert cut_by_height(a, b) == []
    assert cut_by_speed(a, b) == []


def test_between():
    middle = between(Point(0, 0, 60, 3000), Point(1000, 100, 80, 4000), 0.5)
    assert (middle.s, middle.z) == (500, 50)
    assert middle.v == pytest.approx(np.sqrt((60**2 + 80**2) / 2))  # 70.7, not 70
    assert middle.p == pytest.approx(np.sqrt((3000**2 + 4000**2) / 2))


def test_merging_profile_and_track():
    # 1 km north, then east. The turn, at s = 1000, becomes a new point of the path.
    profile = [Point(0, 0, 50, 100), Point(500, 0, 50, 100), Point(2000, 150, 50, 100)]
    segments = build_segments(profile, np.array([0.0, 1000, 3000]), np.array([0.0, 0, 2000]),
                              np.array([0.0, 1000, 1000]))
    assert segments["s2"].tolist() == [500, 1000, 2000]
    assert segments[["x2", "y2"]].iloc[1].tolist() == [0, 1000]
    assert segments["z2"].tolist() == pytest.approx([0, 50, 150])
    assert segments["on_ground"].tolist() == [True, False, False]


def test_a_corner_where_the_profile_has_a_point():
    # Almost the same distance, but for rounding: there must be no segment of zero length.
    profile = [Point(0, 100, 50, 100), Point(1000, 100, 50, 100), Point(2000, 100, 50, 100)]
    segments = build_segments(profile, np.array([0.0, 1000 + 1e-10, 2000]), np.array([0.0, 0, 1000]),
                              np.array([0.0, 1000, 1000]))
    assert len(segments) == 2
