import numpy as np
import pandas as pd
import pytest

from lisnoise.comparison import average_pass, by_type, sampling_error, seen_from, smooth_pass, within_groups
from lisnoise.event import movement_levels
from lisnoise.measured import measure_event
from test_grid import take_off


def test_within_groups():
    values = pd.Series([1.0, 3.0, 11.0, 13.0])
    assert within_groups(values, pd.Series(["a", "a", "b", "b"])) == pytest.approx(np.sqrt(2))
    assert within_groups(values, pd.Series(["a"] * 4)) == pytest.approx(values.std())


def test_by_type():
    table = pd.DataFrame({"type": ["A20N"] * 4 + ["B738"], "proxy": ["X"] * 4 + ["Y"], "predicted": [90.0] * 5,
                          "measured": [91.0, 93, 91, 93, 97]})
    result = by_type(table.assign(residual=table["predicted"] - table["measured"]))
    assert result.loc["A20N", "residual"] == -2
    assert result.loc["B738", "residual"] == -7
    # The single 737 borrows its spread from the A320neos, and is twice as uncertain as the mean of four.
    assert result.loc["B738", "uncertainty"] == pytest.approx(2 * result.loc["A20N", "uncertainty"])


def fluctuating(seconds=4000, spread=3.0):
    """Readings that jump up and down by 3 dB at random around 80 dB."""
    noise = np.random.default_rng(1).normal(0, spread, seconds)
    return pd.DataFrame({"time": np.arange(seconds, dtype=float), "level": 80 + noise})


def test_sampling_error():
    times = pd.Series(np.arange(50.0, 3950, 50))
    assert sampling_error(fluctuating(spread=0.0), times) == pytest.approx(0, abs=0.1)
    # What it says is what you get: the real scatter of the SELs of a sound that's always the same.
    levels = fluctuating()
    scatter = np.std([measure_event(levels, t).sel for t in times])
    assert sampling_error(levels, times) == pytest.approx(scatter, rel=0.25)


def test_average_pass_of_a_steady_sound():
    seconds = np.linspace(-10, 10, 41)
    shape = average_pass(fluctuating(spread=0.0), pd.Series([100.0, 200.0]), seconds)
    assert shape == pytest.approx(np.full(41, 1 / 20))


def test_fast_and_slow():
    fast, sel = smooth_pass(100, 70, 0.125)
    slow, same_sel = smooth_pass(100, 70, 1.0)
    assert sel == same_sel
    assert fast == pytest.approx(-40, abs=0.05)  # 100 m away, nearly the true maximum
    assert 0.5 < fast - slow < 1.5
    # The integral of 1 / (h² + v²t²) over all times is π / (h v).
    assert sel == pytest.approx(10 * np.log10(np.pi / (100 * 70)), abs=0.1)


def test_further_down_is_further_away():
    flight = take_off()
    level, _ = movement_levels(flight, 0, 3000)
    below, _ = movement_levels(seen_from(flight, 50), 0, 3000)
    assert below < level
    assert (seen_from(flight, 50).segments["z2"] - flight.segments["z2"]).tolist() == pytest.approx([50] * len(flight.segments))
