import pytest

from lisnoise.geo import distance_m


def test_distance_to_itself_is_zero():
    assert distance_m(38.78, -9.14, 38.78, -9.14) == 0


def test_one_degree_of_latitude_is_111_km():
    assert distance_m(38.0, -9.0, 39.0, -9.0) == pytest.approx(111_195, abs=1)


def test_a_degree_of_longitude_shrinks_with_latitude():
    at_equator = distance_m(0.0, 0.0, 0.0, 1.0)
    at_lisbon = distance_m(38.78, 0.0, 38.78, 1.0)
    assert at_equator == pytest.approx(111_195, abs=1)
    assert at_lisbon == pytest.approx(86_680, abs=10)


def test_lisbon_to_porto():
    # Lisbon (LPPT) and Porto (LPPR) airport reference points, from OurAirports
    assert distance_m(38.7813, -9.13592, 41.2481, -8.68139) == pytest.approx(277_000, abs=100)