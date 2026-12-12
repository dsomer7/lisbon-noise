import pandas as pd

from lisnoise.airport import ARP_LAT, ARP_LON, RunwayEnd
from lisnoise.flights import angle_between, classify_flights, number_flights

RUNWAYS = [
    RunwayEnd(name="02", x=-700, y=-1700, heading=22.7, elevation_m=100, displaced_m=0),
    RunwayEnd(name="20", x=700, y=1700, heading=202.7, elevation_m=105, displaced_m=0),
]


def make_points():
    """One aircraft: on the ground, takes off north-north-east, comes back two hours later from the south lands, then reports one bogus 'airborne' positions while taxiing."""
    rows = []
    
    def add(minute, dlat, alt, track=22.0):
        rows.append({
            "icao": "4952ce", "registration": "CS-TEST", "type": "A20N", "callsign": "TAP1",
            "time": pd.Timestamp("2026-12-02 08:00Z") + pd.Timedelta(minutes=minute),
            "lat": ARP_LAT + dlat, "lon": ARP_LON,
            "alt_baro": None if alt == "ground" else alt, "on_ground": alt == "ground", "track": track,
        })

    add(0, 0.0, "ground")
    for i in range(10):  # departure: climbing away to the north
        add(1 + i * 0.5, 0.01 * i, 300 + 800 * i)
    for i in range(10):  # arrival, two hours later: descending from the south
        add(120 + i * 0.5, -0.1 + 0.01 * i, 4000 - 400 * i)
    add(126, 0.0, "ground")
    add(127, 0.0, 50)  # the glitch
    add(128, 0.0, "ground")
    return pd.DataFrame(rows)


def test_flights_are_split_at_the_ground_and_at_gaps():
    air = number_flights(make_points())
    assert air["flight"].nunique() == 3
    assert air.groupby("flight").size().tolist() == [10, 10, 1]


def test_ground_positions_are_left_out():
    air = number_flights(make_points())
    assert not air["on_ground"].any()


def test_kinds():
    flights = classify_flights(number_flights(make_points()), RUNWAYS)
    assert flights["kind"].tolist() == ["departure", "arrival", "glitch"]


def test_runway_from_the_track():
    flights = classify_flights(number_flights(make_points()), RUNWAYS)
    assert flights["runway"].tolist() == ["02", "02", None]


def test_angle_between_wraps_around_north():
    assert angle_between(350, 10) == 20
    assert angle_between(10, 350) == 20
    assert angle_between(22, 202) == 180