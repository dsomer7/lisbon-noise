"""Checking the data: how often positions arrive, and what the altitudes really mean."""

import numpy as np 
import pandas as pd 

from lisnoise.airport import FEET, RunwayEnd

STANDARD_PRESSURE = 1013.25  # hPa: the pressure every barometric altitude is measured from
FT_PER_HPA = 27.3  # near sea level, 1 hPa less pressure is about 27 ft higher up
GLIDE_SLOPE = 3.0  # degrees: the usual angle of the final approach
THRESHOLD_CROSSING_FT = 50  # the glide path's height over the landing threshold


def time_steps(air: pd.DataFrame) -> pd.Series:
    """Seconds since the previous position of the same flight (NaN for each flight's first)."""
    return air.groupby("flight")["time"].diff().dt.total_seconds()


def add_qnh(air: pd.DataFrame, metars: pd.DataFrame) -> pd.DataFrame:
    """Each position with the QNH of the latest weather report before it."""
    reports = metars[["time", "qnh"]].rename(columns={"qnh": "metar_qnh"})
    reports["time"] = reports["time"].astype(air["time"].dtype)  # same clock resolution on both sides
    merged = pd.merge_asof(air.sort_values("time"), reports, on="time")
    return merged.sort_values(["flight", "time"], ignore_index=True)


def altitude_above_sea(alt_baro, qnh):
    """Barometric altitude (ft, on 1013.25 hPa) corrected to height above sea level (ft) with the QNH."""
    return alt_baro + (qnh - STANDARD_PRESSURE) * FT_PER_HPA


def distance_to_threshold(x, y, end: RunwayEnd):
    """Metres before the landing threshold, along the runway's centre line (negative: past it)."""
    heading = np.radians(end.heading)
    tx, ty = end.threshold
    return -((x - tx) * np.sin(heading) + (y - ty) * np.cos(heading))


def offset_from_centre_line(x, y, end: RunwayEnd):
    """Metres to the right of the runway's extended centre line, for an aircraft landing on it."""
    heading = np.radians(end.heading)
    tx, ty = end.threshold
    return (x - tx) * np.cos(heading) - (y - ty) * np.sin(heading)


def glide_path_ft(distance_m, end: RunwayEnd):
    """Height above sea level (ft) of the ideal glide path, distance_m before the threshold."""
    rise_m = np.tan(np.radians(GLIDE_SLOPE)) * distance_m
    return end.elevation_m / FEET + THRESHOLD_CROSSING_FT + rise_m / FEET


GO_AROUND_RADIUS_M = 10_000  # look for climbs this close to the airport's reference point
GO_AROUND_CLIMB_FT = 500  # climbing this much above the lowest altitude so far: a go-around


def go_arounds(arrivals: pd.DataFrame) -> list[int]:
    """The arrivals that climbed again near the airport: a missed approach, then another try."""
    near = np.hypot(arrivals["x"], arrivals["y"]) < GO_AROUND_RADIUS_M
    altitude = arrivals["alt_baro"].where(near)
    climb = altitude - altitude.groupby(arrivals["flight"]).cummin()
    return arrivals.loc[climb > GO_AROUND_CLIMB_FT, "flight"].unique().tolist()


# What the transponder says the aircraft is (the "emitter category"), by maximum take-off mass.
CATEGORIES = {
    "A1": "light (under 7 t)",
    "A2": "small (7 to 34 t)",
    "A3": "large (34 to 136 t)",
    "A4": "high-vortex large (a Boeing 757)",
    "A5": "heavy (over 136 t)",
    "A7": "rotorcraft",
}


def emitter_categories(data: dict) -> set[str]:
    """The emitter categories found in a raw trace's details (normally just one)."""
    return {point[8]["category"] for point in data["trace"] if point[8] and "category" in point[8]}