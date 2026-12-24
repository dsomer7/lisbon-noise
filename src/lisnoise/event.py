"""The noise of one flight at one or many listeners: Doc 29 Volume 2, chapter 4."""

import numpy as np 
import pandas as pd 

from lisnoise.anp import NoiseCurves
from lisnoise.day import Movement
from lisnoise.motion import KNOT
from lisnoise.sound import add_levels

V_REF = 160 * KNOT  # the speed the SEL curves are given for
D0 = 2 / np.pi * V_REF * 1.0  # §4.5.6: (2/pi) V_ref t0, with t0 = 1 s; about 52.4 m
MIN_HEIGHT_M = 1.0  # §3.5: the engines are never lower than this
SOR_DISTANCE_M = 762.0  # §4.5.7: beyond this, start-of-roll directivity fades

INSTALLATION = {"Wing": (0.0039, 0.062, 0.8786), "Fuselage": (0.1225, 0.329, 1.0)}  # a, b, c of 4-15


def impedance_adjustment(temperature_c: float, pressure_hpa: float) -> float:
    """dB to add for the air at the airport (equations 4-6 and 4-7): 0.074 on a standard day."""
    delta = pressure_hpa / 1013.25
    theta = (temperature_c + 273.15) / 288.15
    return 10 * np.log10(416.86 * delta / np.sqrt(theta) / 409.81)


def installation_effect(depression_deg, mounting: str):
    """How the engines' position shapes the sound to the side: equations 4-15 and 4-16."""
    if mounting == "Prop":
        return np.zeros_like(depression_deg)
    a, b, c = INSTALLATION[mounting]
    phi = np.radians(np.maximum(depression_deg, 0))
    return 10 * np.log10((a * np.cos(phi) ** 2 + np.sin(phi) ** 2) ** b
                         / (c * np.sin(2 * phi) ** 2 + np.cos(2 * phi) ** 2))


def lateral_attenuation(elevation_deg, sideways_m):
    """dB lost by sound arriving at a low angle over the ground: equations 4-18 and 4-19."""
    with_distance = np.where(sideways_m <= 914, 1.089 * (1 - np.exp(-0.00274 * sideways_m)), 1.0)
    with_angle = np.where(elevation_deg <= 50,
                          1.137 - 0.0229 * elevation_deg + 9.72 * np.exp(-0.142 * elevation_deg), 0.0)
    return with_distance * np.where(elevation_deg < 0, 10.857, with_angle)


def energy_fraction(alpha):
    """The share of an infinite path's energy that comes from before alpha, but for a constant (4-20)."""
    return (alpha / (1 + alpha**2) + np.arctan(alpha)) / np.pi


def start_of_roll_directivity(angle_deg, distance_m, mounting: str):
    """dB to add behind an aircraft starting its take-off roll: equations 4-24 and 4-25."""
    psi = np.clip(angle_deg, 90, 180)
    if mounting == "Prop":
        db = (-34643.898 + 30722162 / psi - 11491573931 / psi**2 + 2.34928567e12 / psi**3
              - 2.83584442e14 / psi**4 + 2.02271504e16 / psi**5 - 7.90084471e17 / psi**6
              + 1.30506872e19 / psi**7)
    else:
        r = np.radians(psi)
        db = (2329.44 - 8.0573 * psi + 11.51 * np.exp(r) - 3.4601 * psi / np.log(r)
              - 17403338.3 * np.log(r) / psi**2)
    return db * np.minimum(1.0, SOR_DISTANCE_M / distance_m)


def segment_terms(segments: pd.DataFrame, curves: NoiseCurves, mounting: str, kind: str,
                  x, y, impedance_db: float = 0.074) -> dict[str, np.ndarray]:
    """Every term of equations 4-8 and 4-9, for every segment.

    `x` and `y` (m) can be one listener or an array of them; the results have one more axis at the
    end, along the segments.
    """
    x = np.asarray(x, dtype=float)[..., np.newaxis]
    y = np.asarray(y, dtype=float)[..., np.newaxis]
    col = {name: segments[name].to_numpy() for name in segments.columns}
    x1, y1, x2, y2 = col["x1"], col["y1"], col["x2"], col["y2"]
    z1, z2 = np.maximum(col["z1"], MIN_HEIGHT_M), np.maximum(col["z2"], MIN_HEIGHT_M)
    on_ground = col["on_ground"]

    # The triangle of the listener O and the segment S1-S2 (§4.4.1).
    level_length = np.hypot(x2 - x1, y2 - y1)
    length = np.hypot(level_length, z2 - z1)
    cos_climb = level_length / length
    q = ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1) - z1 * (z2 - z1)) / length
    d1 = np.sqrt((x - x1) ** 2 + (y - y1) ** 2 + z1**2)
    d2 = np.sqrt((x - x2) ** 2 + (y - y2) ** 2 + z2**2)
    dp = np.sqrt(np.maximum(d1**2 - q**2, 0))  # to the infinite line through the segment
    behind, ahead = q < 0, q > length
    ds = np.where(behind, d1, np.where(ahead, d2, dp))  # to the segment itself

    # The two cases on the runway with rules of their own.
    behind_takeoff = on_ground & behind & (kind == "departure")
    ahead_landing = on_ground & ahead & (kind == "arrival")
    special = behind_takeoff | ahead_landing

    # What the aircraft is doing at the segment's closest point: 4-12 and 4-13.
    f = np.clip(q / length, 0, 1)
    power = np.sqrt(col["p1"] ** 2 + f * (col["p2"] ** 2 - col["p1"] ** 2))
    speed = np.sqrt(col["v1"] ** 2 + f * (col["v2"] ** 2 - col["v1"] ** 2))
    speed = np.where(on_ground, (col["v1"] + col["v2"]) / 2, speed)
    bank = col["bank1"] + f * (col["bank2"] - col["bank1"])
    z_closest = z1 + f * (z2 - z1)

    # Angles. `side` is positive to the left of the track.
    side = ((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)) / level_length
    bank_seen = np.where(side > 0, -bank, bank)
    sideways_line = np.abs(side)
    elevation_line = np.degrees(np.arctan2(z_closest / cos_climb, sideways_line))
    z_on_line = z1 + q / length * (z2 - z1)  # below the ground, on some extended segments
    depression_line = np.degrees(np.arctan2(z_on_line / cos_climb, sideways_line)) + bank_seen
    sideways_point = np.sqrt(np.maximum(ds**2 - z_closest**2, 0))
    elevation_point = np.degrees(np.arctan2(z_closest, sideways_point))

    # SEL (4-8b, 4-9b).
    d_sel = np.where(special, ds, dp)
    elevation = np.where(special, elevation_point, elevation_line)
    sideways = np.where(special, sideways_point, sideways_line)
    depression = np.where(special, elevation_point + bank_seen, depression_line)
    base = curves.level("SEL", power, d_sel)
    scale = D0 * 10 ** ((base - curves.level("LAmax", power, d_sel)) / 10)  # d_lambda
    alpha1 = np.where(behind_takeoff, 0, np.where(ahead_landing, -length, -q)) / scale
    alpha2 = np.where(behind_takeoff, length, np.where(ahead_landing, 0, length - q)) / scale
    fraction = np.maximum(energy_fraction(alpha2) - energy_fraction(alpha1), 1e-15)  # -150 dB
    # The angle behind the start of roll is an azimuth, so it's measured on the map (4-22, figure 4-8).
    d_sor = np.maximum(np.hypot(x - x1, y - y1), 1.0)
    psi = np.degrees(np.arccos(np.clip(q / d_sor, -1, 1)))
    terms = {
        "distance": d_sel, "power": power, "elevation": elevation, "depression": depression,
        "baseline": base + impedance_db,
        "speed": 10 * np.log10(V_REF / speed) + np.zeros_like(q),
        "installation": installation_effect(depression, mounting),
        "lateral": -lateral_attenuation(elevation, sideways),
        "fraction": 10 * np.log10(fraction),
        "start_of_roll": np.where(behind_takeoff, start_of_roll_directivity(psi, d_sor, mounting), 0.0),
    }
    terms["SEL"] = sum(terms[name] for name in
                       ("baseline", "speed", "installation", "lateral", "fraction", "start_of_roll"))

    # LAmax (4-8a, 4-9a): the segment's closest point, no speed and no fraction.
    alongside = ~behind & ~ahead
    elevation = np.where(alongside, elevation_line, elevation_point)
    sideways = np.where(alongside, sideways_line, sideways_point)
    depression = np.where(alongside, depression_line, elevation_point + bank_seen)
    terms["LAmax"] = (curves.level("LAmax", power, ds) + impedance_db + terms["start_of_roll"]
                      + installation_effect(depression, mounting) - lateral_attenuation(elevation, sideways))
    return terms


def event_levels(terms: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The whole flight's SEL (the decibel sum of the segments, 4-11) and LAmax (the loudest, 4-10)."""
    return add_levels(terms["SEL"], axis=-1), terms["LAmax"].max(axis=-1)


def movement_levels(movement: Movement, x, y) -> tuple[np.ndarray, np.ndarray]:
    """SEL and LAmax of one real arrival or departure at the listeners x, y (m).

    With the day's air, and the correction of the aircraft's stand-in.
    """
    aircraft, air = movement.aircraft, movement.air
    pressure_hpa = air.delta(air.elevation_ft) * 1013.25  # at the airport, not at sea level
    terms = segment_terms(movement.segments, aircraft.curves(movement.kind), aircraft.mounting, movement.kind,
                          x, y, impedance_adjustment(air.temperature_c, pressure_hpa))
    sel, lamax = event_levels(terms)
    delta = movement.proxy.delta(movement.kind)
    return sel + delta, lamax + delta