import numpy as np
import pytest

from lisnoise.anp import load_aircraft
from lisnoise.event import (
    V_REF,
    event_levels,
    impedance_adjustment,
    installation_effect,
    lateral_attenuation,
    segment_terms,
    start_of_roll_directivity,
)
from lisnoise.flightpath import Point, build_segments

A320 = load_aircraft("A320-211")
POWER = 19000.0


def straight(s, z=304.8, v=V_REF):
    """Level flight along the x axis, cut at the given distances."""
    s = np.array(s, dtype=float)
    return build_segments([Point(d, z, v, POWER) for d in s], s, s, np.zeros(len(s)))


def levels(segments, x, y, kind="departure"):
    return event_levels(segment_terms(segments, A320.curves(kind), A320.mounting, kind, x, y))


def test_a_flight_like_the_ones_behind_the_curves():
    # Straight, level, "endless", at 160 kt, right above: the table's own values, plus 0.074 dB of
    # standard air.
    sel, lamax = levels(straight([-1e6, 1e6]), 0, 0)
    assert sel == pytest.approx(A320.departure.level("SEL", POWER, 304.8) + 0.074, abs=0.002)
    assert lamax == pytest.approx(A320.departure.level("LAmax", POWER, 304.8) + 0.074, abs=0.002)


def test_cutting_a_segment_changes_nothing():
    whole = levels(straight([-4000, 3000]), 200, 150)
    in_pieces = levels(straight([-4000, -1500, 100, 700, 3000]), 200, 150)
    assert in_pieces == pytest.approx(whole)


def test_half_the_path_is_half_the_energy():
    whole, _ = levels(straight([-1e6, 1e6]), 0, 0)
    half, _ = levels(straight([0, 1e6]), 0, 0)
    assert whole - half == pytest.approx(3.01, abs=0.01)


def test_twice_the_speed():
    slow, fast = levels(straight([-5000, 5000]), 0, 0), levels(straight([-5000, 5000], v=2 * V_REF), 0, 0)
    assert slow[0] - fast[0] == pytest.approx(3.01, abs=0.01)  # half the time
    assert slow[1] == fast[1]


def test_lateral_attenuation():
    assert lateral_attenuation(60, 1000) == 0
    assert lateral_attenuation(0, 1000) == pytest.approx(1.137 + 9.72)
    assert lateral_attenuation(0, 100) < 3  # close by, little ground to cross


def test_installation_effect():
    assert installation_effect(np.array([90.0]), "Wing") == pytest.approx(0)
    assert installation_effect(np.array([0.0, 45.0]), "Prop") == pytest.approx(0)
    assert installation_effect(np.array([0.0]), "Fuselage") < installation_effect(np.array([0.0]), "Wing")


def test_start_of_roll():
    assert start_of_roll_directivity(90, 500, "Wing") == pytest.approx(0, abs=0.5)
    assert start_of_roll_directivity(180, 500, "Wing") < -10
    # Beyond 762 m it fades in proportion to the distance.
    near, far = start_of_roll_directivity(150, 700, "Wing"), start_of_roll_directivity(150, 1524, "Wing")
    assert far == pytest.approx(near / 2)


def test_impedance():
    assert impedance_adjustment(15, 1013.25) == pytest.approx(0.074, abs=0.001)


def test_the_right_wing_is_on_the_right():
    # A left bank turns the engines' view: the same on the left as a right bank on the right.
    segments = straight([-3000, 3000])
    left_down = segments.assign(bank1=25.0, bank2=25.0)
    right_down = segments.assign(bank1=-25.0, bank2=-25.0)
    assert levels(left_down, 0, 600) == pytest.approx(levels(right_down, 0, -600))
    assert levels(left_down, 0, 600)[0] != pytest.approx(levels(left_down, 0, -600)[0], abs=0.01)


def test_many_listeners_at_once():
    x, y = np.meshgrid([-500.0, 0, 500], [0.0, 1000])
    sel, _ = levels(straight([-5000, -100, 5000]), x, y)
    assert sel.shape == (2, 3)
    assert sel[1, 2] == pytest.approx(levels(straight([-5000, -100, 5000]), 500, 1000)[0])