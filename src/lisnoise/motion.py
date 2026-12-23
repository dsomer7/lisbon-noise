"""From the positions of one flight to its profile and ground track: Doc 29's "flight path analysis"."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from lisnoise.airport import FEET, RunwayEnd
from lisnoise.anp import Aircraft, read_table
from lisnoise.flightpath import Point, track_distance
from lisnoise.quality import altitude_above_sea, distance_to_threshold, offset_from_centre_line
from lisnoise.thrust import Air, approach_thrust, as_npd_power, departure_thrust

KNOT = 1852 / 3600  # m/s
G = 9.80665  # m/s²
NODE_SPACING_M = 1000  # one point of the profile per kilometre
REACH_M = 1500  # each fitted to the positions within this distance of it
TRACK_TOLERANCE_M = 15  # the simplified ground track stays this close to the positions
TOUCHDOWN_M = 50 * FEET / np.tan(np.radians(3))  # past the threshold: 50 ft high there, coming down at 3°


class Fit(NamedTuple):
    """Straight lines through the positions near some distances: the values there, and the slopes."""
    value: np.ndarray
    slope: np.ndarray  # per metre


def fit_lines(s, values, at) -> Fit:
    """The best straight line through the (s, values) near each distance in `at`."""
    known = ~np.isnan(values)
    s, values = s[known], values[known]
    result = []
    for here in at:
        reach = REACH_M
        while (near := np.abs(s - here) < reach).sum() < 5 and reach < 50_000:
            reach *= 2  # a hole in the data: look further
        slope, value = np.polyfit(s[near] - here, values[near], 1)
        value = np.clip(value, values[near].min(), values[near].max())  # no wild guesses across holes
        result.append((value, slope))
    return Fit(*np.array(result).T)


def simplify(x, y, tolerance: float = TRACK_TOLERANCE_M) -> np.ndarray:
    """The positions of the points to keep, so that no point is further than tolerance from the line.

    The Ramer-Douglas-Peucker algorithm: join the ends; if some point is too far from that line, keep
    the furthest one and do the same on both sides of it.
    """
    keep = {0, len(x) - 1}
    todo = [(0, len(x) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        dx, dy = x[b] - x[a], y[b] - y[a]
        px, py = x[a + 1:b] - x[a], y[a + 1:b] - y[a]
        t = np.clip((px * dx + py * dy) / max(dx**2 + dy**2, 1e-9), 0, 1)
        far = np.hypot(px - t * dx, py - t * dy)
        if far.max() > tolerance:
            middle = a + 1 + int(far.argmax())
            keep.add(middle)
            todo += [(a, middle), (middle, b)]
    return np.array(sorted(keep))


def on_runway(end: RunwayEnd, past_threshold_m) -> tuple:
    """x, y of points on the centre line, so many metres past the landing threshold."""
    angle = np.radians(end.heading)
    tx, ty = end.threshold
    return tx + past_threshold_m * np.sin(angle), ty + past_threshold_m * np.cos(angle)


def heights(flight: pd.DataFrame, end: RunwayEnd) -> np.ndarray:
    """Metres above the runway, from the pressure altitude and the QNH."""
    above_sea_m = altitude_above_sea(flight["alt_baro"], flight["metar_qnh"]) * FEET
    return (above_sea_m - end.elevation_m).to_numpy(dtype=float)


def airspeeds(flight: pd.DataFrame, air: Air) -> np.ndarray:
    """Calibrated airspeeds (kt): what the pilots read, or the ground speed if it isn't transmitted."""
    if flight["ias"].notna().sum() >= 5:
        return flight["ias"].to_numpy(dtype=float)
    altitude_ft = altitude_above_sea(flight["alt_baro"], flight["metar_qnh"]).to_numpy(dtype=float)
    return flight["gs"].to_numpy(dtype=float) * np.sqrt(air.sigma(altitude_ft))


def bank_angles(flight: pd.DataFrame) -> np.ndarray:
    """Doc 29's bank angle, positive with the left wing down: the opposite sign of the transponder's roll."""
    if flight["roll"].notna().sum() < 5:
        return np.zeros(len(flight))
    return -flight["roll"].to_numpy(dtype=float)


def arrival_path(flight: pd.DataFrame, end: RunwayEnd, aircraft: Aircraft, air: Air):
    """The profile and track of a landing: s is 0 where the wheels touch down."""
    before = distance_to_threshold(flight["x"], flight["y"], end).to_numpy()
    flight = flight.iloc[: np.flatnonzero(before > 0)[-1] + 1]  # up to the threshold
    kept = flight.iloc[simplify(flight["x"].to_numpy(), flight["y"].to_numpy())]
    roll_out_x, roll_out_y = on_runway(end, np.array([0.0, 5000.0]))
    x = np.concatenate([kept["x"], roll_out_x])
    y = np.concatenate([kept["y"], roll_out_y])
    track_s = track_distance(x, y)
    threshold_s = track_s[-2]
    zero = threshold_s + TOUCHDOWN_M  # the touchdown point
    track_s -= zero

    s = track_distance(flight["x"].to_numpy(), flight["y"].to_numpy())
    s *= (threshold_s - np.hypot(kept["x"].iloc[-1] - x[-2], kept["y"].iloc[-1] - y[-2])) / s[-1]
    s -= zero
    at = np.arange(-TOUCHDOWN_M - NODE_SPACING_M, s[0], -NODE_SPACING_M)[::-1]
    z = fit_lines(s, heights(flight, end), at)
    v = fit_lines(s, flight["gs"].to_numpy(dtype=float) * KNOT, at)
    cas = fit_lines(s, airspeeds(flight, air), at).value
    bank = fit_lines(s, bank_angles(flight), at).value
    power = as_npd_power(aircraft, approach_thrust(
        aircraft, cas, air.elevation_ft + z.value / FEET, z.slope, v.value * v.slope / G, bank, air))

    above_ground = np.maximum(z.value, 1.0)
    profile = [Point(*row) for row in zip(at, above_ground, v.value, power, bank)]
    last = profile[-1]
    profile += [last._replace(s=-TOUCHDOWN_M, z=50 * FEET, bank=0.0), last._replace(s=0.0, z=0.0, bank=0.0)]
    return profile + landing_roll(aircraft, last.v), track_s, x, y


def landing_roll(aircraft: Aircraft, touchdown_v: float) -> list[Point]:
    """ANP's own landing roll: a short free roll, then braking with some reverse thrust, down to 30 kt."""
    steps = read_table("Default_approach_procedural_steps")
    steps = steps[steps["ACFT_ID"] == aircraft.acft_id]
    if steps.empty:  # the 767-400 and 777-200 have a table of points instead: take its last two
        points = read_table("Default_fixed_point_profiles")
        points = points[(points["ACFT_ID"] == aircraft.acft_id) & (points["Op Type"] == "A")].tail(2)
        free, stopped = points["Distance (ft)"] * FEET
        start, stop = points["Power Setting"]
    else:
        brake = steps[steps["Step Type"] == "Decelerate"]
        free = steps.loc[steps["Step Type"] == "Land", "Touchdown Roll (ft)"].iloc[0] * FEET
        stopped = free + brake["Distance (ft)"].iloc[0] * FEET
        percents = brake["Start Thrust"].to_numpy()  # of the maximum static thrust
        start, stop = as_npd_power(aircraft, percents / 100 * aircraft.static_thrust_lb)
    return [Point(free, 0.0, touchdown_v, start), Point(stopped, 0.0, 30 * KNOT, stop)]


def start_of_roll(ground: pd.DataFrame, end: RunwayEnd) -> float:
    """Where the take-off began, in metres past the landing threshold (negative before a displaced one).

    `ground` holds the aircraft's positions on the ground in the two minutes before the flight.
    """
    past = -distance_to_threshold(ground["x"], ground["y"], end)
    lined_up = offset_from_centre_line(ground["x"], ground["y"], end).abs() < 20
    waiting = past[lined_up & (ground["gs"] < 30)]
    return max(waiting.iloc[-1], -end.displaced_m) if len(waiting) else -end.displaced_m


def departure_path(flight: pd.DataFrame, ground: pd.DataFrame, end: RunwayEnd, aircraft: Aircraft, air: Air):
    """The profile and track of a take-off: s is 0 where the aircraft starts rolling."""
    begin = start_of_roll(ground, end)
    past = -distance_to_threshold(flight["x"], flight["y"], end).to_numpy() - begin
    z = heights(flight, end)
    flown = track_distance(flight["x"].to_numpy(), flight["y"].to_numpy())
    # The first 2.5 km above 45 m: any lower, the rotation and the ground disturb the altimeter.
    climbing = (z > 45) & (flown < flown[z > 45][0] + 2500)
    slope, height_at_0 = np.polyfit(past[climbing], z[climbing], 1)
    lift_off = float(np.clip(-height_at_0 / slope, 500, 3500))  # the climb, extended down to the ground

    airborne = flight.iloc[np.argmax(past > lift_off + 200):]  # from there on, even if it turns back
    kept = airborne.iloc[simplify(airborne["x"].to_numpy(), airborne["y"].to_numpy())]
    runway_x, runway_y = on_runway(end, begin + np.array([0.0, lift_off]))
    x = np.concatenate([runway_x, kept["x"]])
    y = np.concatenate([runway_y, kept["y"]])
    track_s = track_distance(x, y)

    s = track_distance(airborne["x"].to_numpy(), airborne["y"].to_numpy())
    s = track_s[2] + s * (track_s[-1] - track_s[2]) / s[-1]
    at = np.arange(lift_off + NODE_SPACING_M, s[-1], NODE_SPACING_M)
    z = fit_lines(np.append(lift_off, s), np.append(0.0, heights(airborne, end)), at)
    v = fit_lines(s, airborne["gs"].to_numpy(dtype=float) * KNOT, at)
    cas = fit_lines(s, airspeeds(airborne, air), at)
    bank = fit_lines(s, bank_angles(airborne), at).value
    # At lift-off: the speeds of the first kilometre, extended back.
    v_lift = v.value[0] - v.slope[0] * NODE_SPACING_M
    cas_lift = cas.value[0] - cas.slope[0] * NODE_SPACING_M

    altitude = air.elevation_ft + np.concatenate([[0, 0], z.value / FEET])
    standing = cas_lift if aircraft.mounting == "Prop" else 0.0  # §B4.2: propellers' formula needs a speed
    power = as_npd_power(aircraft, departure_thrust(
        aircraft, np.concatenate([[standing, cas_lift], cas.value]), altitude, air))
    profile = [Point(*row) for row in zip(
        np.concatenate([[0.0, lift_off], at]), np.concatenate([[0.0, 0.0], z.value]),
        np.concatenate([[0.0, v_lift], v.value]), power, np.concatenate([[0.0, 0.0], bank]))]
    return profile, track_s, x, y
