import pandas as pd

from lisnoise.periods import period_of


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