import numpy as np
import pytest

from lisnoise.anp import NPD_DISTANCES_M, NoiseCurves, Proxy, find_proxy, load_aircraft, load_proxies

SEL = np.array([
    [96.6, 90.5, 87.5, 84.2, 78.9, 72.8, 68.2, 62.9, 56.8, 50.3],
    [97.4, 91.6, 88.2, 84.8, 79.3, 73.1, 68.5, 63.3, 57.1, 50.6],
])  # two real rows: the A320-211's approach curves (CFM565)
CURVES = NoiseCurves(np.array([2700.0, 6000.0]), {"SEL": SEL})


def test_at_the_points_of_the_table():
    assert CURVES.level("SEL", 2700, NPD_DISTANCES_M) == pytest.approx(SEL[0])
    assert CURVES.level("SEL", 6000, NPD_DISTANCES_M) == pytest.approx(SEL[1])


def test_linear_in_power():
    assert CURVES.level("SEL", 4350, 304.8) == pytest.approx((84.2 + 84.8) / 2)


def test_linear_in_the_logarithm_of_distance():
    # Halfway between 1000 and 2000 ft on a logarithmic scale is 1000 x sqrt(2), not 1500.
    assert CURVES.level("SEL", 2700, 304.8 * np.sqrt(2)) == pytest.approx((84.2 + 78.9) / 2)


def test_beyond_the_table():
    slope = (50.3 - 56.8) / np.log10(25000 / 16000)  # the last two distances, dB per factor of ten
    assert CURVES.level("SEL", 2700, 50000 * 0.3048) == pytest.approx(50.3 + slope * np.log10(2))
    assert CURVES.level("SEL", 9300, 304.8) == pytest.approx(84.8 + 0.6)


def test_limits():
    assert CURVES.level("SEL", 2700, 1.0) == CURVES.level("SEL", 2700, 30.0)
    assert CURVES.level("SEL", -500, 304.8) == CURVES.level("SEL", 1, 304.8)


def test_works_on_arrays():
    power, distance = np.meshgrid([2700, 4000, 6000], [100, 1000], indexing="ij")
    levels = CURVES.level("SEL", power, distance)
    assert levels.shape == (3, 2)
    assert levels[1, 1] == pytest.approx(CURVES.level("SEL", 4000, 1000))


# These read the real files in data/anp.
def test_a320_from_the_database():
    a320 = load_aircraft("A320-211")
    assert (a320.engines, a320.mounting) == (2, "Wing")
    assert a320.curves("arrival").level("SEL", 2700, 304.8) == pytest.approx(84.2)
    assert a320.curves("departure").powers == pytest.approx([12000, 15500, 19000, 22500])


def test_proxies():
    proxies = load_proxies()
    assert proxies["A320"] == Proxy("A320-232", 2.3, 2.2, "EASA")  # the larger of its two variants
    assert proxies["A339"].source == "ours"
    assert find_proxy("4403a7", "C172") == proxies["A20N"]  # the easyJet "Cessna"
    assert find_proxy("abcdef", float("nan")) is None