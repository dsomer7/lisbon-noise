"""Splitting the positions into flights, and telling arrivals from departures."""

import numpy as np
import pandas as pd

from lisnoise.airport import RunwayEnd, to_local

NEW_FLIGHT_GAP = pd.Timedelta(minutes=30)  # this long without a position: a new flight
MIN_DURATION = pd.Timedelta(seconds=60)  # airborne for less than this: a glitch, not a flight
NEAR_M = 4000  # "at the airport": within this distance of its reference point...
LOW_FT = 2000  # ...and below this barometric altitude
MAX_TRACK_ERROR = 30  # degrees between an aircraft's track and the runway's heading


def number_flights(points: pd.DataFrame) -> pd.DataFrame:
    """The airborne positions, each with its flight number and its x, y in metres.
    
    A new flight starts whenever the aircraft changes, after any position on the ground, and after a gap of more than NEW_FLIGHT_GAP.
    """
    
    points = points.sort_values(["icao", "time"], ignore_index=True)
    new_aircraft = points["icao"] != points["icao"].shift()
    after_ground = points["on_ground"].shift(fill_value=True)
    after_gap = points["time"].diff() > NEW_FLIGHT_GAP
    starts = new_aircraft | after_ground | after_gap
    
    points["flight"] = starts.cumsum()
    air = points[~points["on_ground"]].copy()
    air["flight"] = air.groupby("flight").ngroup() # renumber 0, 1, 2... without gaps
    air["x"], air["y"] = to_local(air["lat"], air["lon"])
    return air


def angle_between(a, b):
    """The smallest angle between two directions, in degrees (0 to 180)."""
    return np.abs((a - b + 180) % 360 - 180)


def at_airport(rows: pd.DataFrame) -> pd.Series:
    """Near the airport and low. A missing altitude counts as low."""
    return (rows["distance"] < NEAR_M) & ~(rows["alt_baro"] >= LOW_FT)


def classify_flights(air: pd.DataFrame, runway_ends: list[RunwayEnd]) -> pd.DataFrame:
    """One row per flight: who, when, and whether it's an arrival, a departure or neither."""
    air = air.assign(distance=np.hypot(air["x"], air["y"]))
    by_flight = air.groupby("flight")
    flights = by_flight.agg(
        icao=("icao", "first"),
        registration=("registration", "first"),
        type=("type", "first"),
        callsign=("callsign", "first"),
        start=("time", "first"),
        end=("time", "last"),
        positions=("time", "size"),
    )
    starts_here = at_airport(by_flight.head(1).set_index("flight"))
    ends_here = at_airport(by_flight.tail(1).set_index("flight"))
    long_enough = flights["end"] - flights["start"] >= MIN_DURATION

    flights["kind"] = "other"
    flights.loc[starts_here & ~ends_here, "kind"] = "departure"
    flights.loc[ends_here & ~starts_here, "kind"] = "arrival"
    flights.loc[~long_enough, "kind"] = "glitch"

    # The runway: whichever runway heading the aircraft's track matches while low near the airport.
    track = air[at_airport(air)].groupby("flight")["track"].median()
    flights["runway"] = None
    for end in runway_ends:
        matches = track[angle_between(track, end.heading) < MAX_TRACK_ERROR].index
        flights.loc[flights.index.isin(matches), "runway"] = end.name
    flights.loc[~flights["kind"].isin(["arrival", "departure"]), "runway"] = None
    return flights