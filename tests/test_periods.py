import numpy as np
import pandas as pd
import pytest

from lisnoise.exposure import DAY_S, average_level
from lisnoise.periods import PERIODS, hours_of, lden, penalty_weights, period_of


def times(*texts):
    return pd.Series(pd.to_datetime(list(texts), utc=True))


def test_boundaries_in_winter():
    # In winter, Lisbon's clock is on UTC.
    got = period_of(times("2026-12-02 06:59", "2026-12-02 07:00", "2026-12-02 19:59",
                          "2026-12-02 20:00", "2026-12-02 22:59", "2026-12-02 23:00"))
    assert got.tolist() == ["night", "day", "day", "evening", "evening", "night"]


def test_summer_time():
    # In summer, Lisbon's clock is an hour ahead of UTC: 06:30 UTC is 07:30 in Lisbon.
    assert period_of(times("2026-07-02 06:30")).tolist() == ["day"]


def test_hours_add_up_to_a_day():
    assert [hours_of(name) for name in PERIODS] == [13, 3, 8]


def test_a_constant_level():
    # The same level all day long: the penalties lift it by 6.3 dB with Portugal's hours.
    expected = 10 * np.log10((13 + 3 * 10**0.5 + 8 * 10) / 24)
    assert lden(60, 60, 60) == pytest.approx(60 + expected)
    assert expected == pytest.approx(6.30, abs=0.01)


def test_only_nights():
    assert lden(-np.inf, -np.inf, 50) == pytest.approx(50 + 10 + 10 * np.log10(8 / 24))
    assert lden(-np.inf, -np.inf, -np.inf) == -np.inf


def test_both_roads_lead_to_the_same_lden():
    when = times("2026-12-02 03:00", "2026-12-02 08:00", "2026-12-02 12:00", "2026-12-02 21:00")
    sel = np.array([88.0, 91.0, 85.0, 90.0])
    periods = period_of(when)
    levels = [average_level(sel, hours_of(name) * 3600, periods == name) for name in ("day", "evening", "night")]
    assert average_level(sel, DAY_S, penalty_weights(periods)) == pytest.approx(lden(*levels))
