import numpy as np
import pytest

from lisnoise.anp import load_aircraft
from lisnoise.thrust import Air, approach_thrust, as_npd_power, departure_thrust, rated_thrust

STANDARD = Air(15.0, 1013.25, 0.0)
A320 = load_aircraft("A320-211")


def test_standard_atmosphere():
    assert STANDARD.sigma(0) == pytest.approx(1)
    assert STANDARD.delta(10000) == pytest.approx(0.688, abs=0.001)
    assert STANDARD.theta(10000) == pytest.approx(0.931, abs=0.001)
    assert STANDARD.pressure_altitude(5000) == pytest.approx(5000)


def test_high_pressure_is_a_low_pressure_altitude():
    assert Air(15.0, 1027.0, 331.0).pressure_altitude(331) == pytest.approx(-41, abs=5)


def test_rated_thrust_of_a_jet():
    # Equation B-9 by hand: E + F V + Ga h + Gb h^2, with the A320-211's MaxTakeoff coefficients.
    by_hand = 23652.9 - 22.93379 * 160 + 0.295879 * 1000 - 5.46e-6 * 1000**2
    assert rated_thrust(A320, "MaxTakeoff", 160, 1000, STANDARD) == pytest.approx(by_hand, rel=1e-6)


def test_engines_weaken_on_a_hot_day():
    a320 = load_aircraft("A320-232")  # it has coefficients for hot air
    mild, warm, hot = (rated_thrust(a320, "MaxTakeoff", 160, 0, Air(t, 1013.25, 0.0)) for t in (10, 20, 45))
    assert mild == pytest.approx(warm)
    assert hot < 0.95 * mild


def test_cutback():
    low, high = departure_thrust(A320, np.array([160, 160]), np.array([1499, 1501]), STANDARD)
    assert low > 1.2 * high


def test_approach_is_a_balance_of_forces():
    # On a 3 degree glide at the landing speed: weight x (R - sin 3) shared by two engines.
    weight = 0.9 * 142198
    speed = 0.37052 * np.sqrt(weight)  # equation B-75: about 133 kt, with R = 0.11586
    glide = np.radians(3)
    thrust = approach_thrust(A320, speed, 0, -np.tan(glide), 0, 0, STANDARD)
    assert thrust == pytest.approx(weight / 2 * (0.11586 * np.cos(glide) - np.sin(glide)), rel=1e-6)


def test_never_less_than_idle():
    idle = rated_thrust(A320, "IdleApproach", 170, 3000, STANDARD)
    assert approach_thrust(A320, 170, 3000, -0.1, -0.1, 0, STANDARD) == pytest.approx(idle)


def test_a_turboprops_power_is_a_percentage():
    hs748 = load_aircraft("HS748A")
    assert as_npd_power(hs748, hs748.static_thrust_lb / 2) == pytest.approx(50)
    assert as_npd_power(A320, 5000) == 5000
