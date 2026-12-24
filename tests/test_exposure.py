import numpy as np
import pytest

from lisnoise.exposure import DAY_S, average_level, number_above


def test_one_event_spread_over_a_period():
    # An SEL is the level of one second. Spread over 10 seconds, that's 10 dB less.
    assert average_level([85.0], 10) == pytest.approx(75)


def test_ten_times_the_flights():
    one, ten = average_level([85.0], DAY_S), average_level([85.0] * 10, DAY_S)
    assert ten - one == pytest.approx(10)
    assert average_level([85.0], DAY_S, weights=[10]) == pytest.approx(ten)


def test_a_constant_sound():
    # 60 dB all day long is 86 400 seconds of 60 dB each.
    assert average_level(np.full(DAY_S, 60.0), DAY_S) == pytest.approx(60)


def test_silence():
    assert average_level([85.0, 80.0], DAY_S, weights=[0, 0]) == -np.inf


def test_a_map_of_events():
    sel = np.array([[[80.0, -np.inf]], [[80.0, 70.0]]])  # two events, one row, two columns
    level = average_level(sel, 1)
    assert level.shape == (1, 2)
    assert level[0] == pytest.approx([83.01, 70], abs=0.01)


def test_number_above():
    lamax = np.array([[71.0, 60], [70.0, 75], [90.0, 80]])  # three events at two places
    assert number_above(lamax, 70).tolist() == [2, 2]
    assert number_above(lamax, 70, weights=[1, 1, 0]).tolist() == [1, 1]
