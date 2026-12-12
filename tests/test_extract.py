from lisnoise.extract import near_points, passes_near


def point(seconds, lat, lon, alt):
    """One trace point in readsb's format, with only the values we need filled in."""
    return [seconds, lat, lon, alt, 150.0, 20.0, 0, 0, None, "adsb_icao", None, None, None, None]


def make_trace():
    """A fake aircraft that flies from far away to the airport, then lands."""
    return {
        "icao": "4952ce",
        "r": "CS-TEST",
        "t": "A20N",
        "timestamp": 1796169600.0,  # 2 December 2026, 00:00 UTC
        "trace": [
            point(0, 40.0, -8.0, 30000),  # near Coimbra: far away
            point(60, 38.9, -9.0, 5000),  # about 17 km from the airport
            point(120, 38.78, -9.14, 300),  # at the airport
            point(180, 38.78, -9.14, "ground"),
        ],
    }


def test_far_away_aircraft_is_rejected_quickly():
    trace = make_trace()["trace"][:1]
    assert not passes_near(trace, 30_000)


def test_aircraft_coming_close_passes():
    assert passes_near(make_trace()["trace"], 30_000)


def test_only_near_points_are_kept():
    points = near_points(make_trace(), 30_000)
    assert len(points) == 3
    assert points["alt_baro"].iloc[0] == 5000


def test_rows_say_which_aircraft():
    points = near_points(make_trace(), 30_000)
    assert (points["icao"] == "4952ce").all()
    assert (points["type"] == "A20N").all()


def test_ground_points_are_marked():
    points = near_points(make_trace(), 30_000)
    assert points["on_ground"].tolist() == [False, False, True]