"""The day, evening and night periods of Portuguese noise law."""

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