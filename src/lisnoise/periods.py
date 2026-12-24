"""The day, evening and night periods of Portuguese noise law."""

import numpy as np
import pandas as pd

LOCAL_TIME = "Europe/Lisbon"

# Regulamento Geral do Ruído (Decree-Law 9/2007) : day 07h-20h, evening 20h-23h, night 23h-07h
PERIODS = {"day": (7, 20), "evening": (20, 23), "night": (23, 7)}


def period_of(times: pd.Series) -> pd.Series:
    """"day", "evening" or "night" for each time, judged by the local clock in Lisbon."""
    hour = times.dt.tz_convert(LOCAL_TIME).dt.hour
    period = pd.Series("night", index=times.index)
    for name, (start, end) in PERIODS.items():
        if start < end:
            period[(hour >= start) & (hour < end)] = name
    return period


# How much one flight counts in Lden: +5 dB in the evening and +10 dB at night, as energy factors.
PENALTY_DB = {"day": 0, "evening": 5, "night": 10}


def hours_of(period: str) -> int:
    """How long a period lasts: 13, 3 and 8 hours in Portugal."""
    start, end = PERIODS[period]
    return (end - start) % 24


def lden(l_day, l_evening, l_night):
    """The day-evening-night level from the levels of the three periods: the law's own formula."""
    levels = {"day": l_day, "evening": l_evening, "night": l_night}
    energy = sum(hours_of(name) * 10 ** ((np.asarray(level) + PENALTY_DB[name]) / 10)
                 for name, level in levels.items())
    with np.errstate(divide="ignore"):
        return 10 * np.log10(energy / 24)


def penalty_weights(periods: pd.Series) -> np.ndarray:
    """The same thing seen from a flight: how many daytime flights it counts as (1, 3.16 or 10)."""
    return 10 ** (periods.map(PENALTY_DB).to_numpy(dtype=float) / 10)
