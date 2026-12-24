"""The reference cases of Doc 29 Volume 3, Part 1: the same calculation, done by ECAC."""

import warnings
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from lisnoise.airport import FEET
from lisnoise.anp import NPD_DISTANCES_FT, NoiseCurves
from lisnoise.event import event_levels, segment_terms
from lisnoise.flightpath import Point, build_segments, subdivide, track_distance

WORKBOOK = Path("data/doc29/Doc29-5th_Edition-Volume_3_Part_1-Workbook.xlsx")
MOUNTING = {"JETF": "Fuselage", "JETW": "Wing", "PROP": "Prop"}

# What the document doesn't say, but its segments (table B-2) show. See the lesson.
ROUNDED_MILE = 6076 * FEET / 1852  # routes and receptors were converted with 6076 ft to the nautical mile
TOUCHDOWN_M = {"JETF": 290.2, "JETW": 290.2, "PROP": 328.104}  # past the threshold, which is at x = 0


@cache
def read_sheet(name: str) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # openpyxl again
        table = pd.read_excel(WORKBOOK, sheet_name=name).dropna(how="all")
    text = table.select_dtypes("str").columns
    table[text] = table[text].apply(lambda column: column.str.strip())
    return table


def all_cases() -> list[str]:
    """JETFAC, JETFAS, ...: aircraft (4 letters), arrival or departure, curved or straight route."""
    return sorted(read_sheet("B-1_SEL_Results")["case_ID"].unique())


def kind_of(case: str) -> str:
    return "arrival" if case[4] == "A" else "departure"


@cache
def reference_curves(case: str) -> NoiseCurves:
    """The NPD curves of a case's aircraft (table A-7)."""
    npd = read_sheet("A-7_NPD_Curves")
    npd = npd[(npd["Aircraft Identifier"] == case[:4]) & (npd["Operation Mode"] == case[4])]
    npd = npd.sort_values("Power Setting (lb)")
    columns = [f"L_{d} (ft)" for d in NPD_DISTANCES_FT]
    levels = {metric: npd.loc[npd["Noise Descriptor"] == metric, columns].to_numpy(dtype=float)
              for metric in ("SEL", "LAmax")}
    powers = npd.loc[npd["Noise Descriptor"] == "SEL", "Power Setting (lb)"].to_numpy(dtype=float)
    return NoiseCurves(powers, levels)


def reference_profile(case: str) -> list[Point]:
    """The flight profile (table A-6)."""
    table = read_sheet("A-6_Fixed_Point_Profiles")
    table = table[(table["Aircraft Identifier"] == case[:4]) & (table["Operation mode"] == case[4])]
    return [Point(*map(float, row)) for row in table.iloc[:, 5:9].to_numpy()]


def longer(profile: list[Point], start: float, end: float) -> list[Point]:
    """The profile, with its first or last airborne segment prolonged so that it covers start to end."""
    a, b = profile[:2]
    if start < a.s:  # an approach from further away
        profile = [a._replace(s=start, z=a.z + (b.z - a.z) / (b.s - a.s) * (start - a.s)), *profile]
    a, b = profile[-2:]
    if end > b.s and b.z > 0:  # a climb that goes on
        profile = [*profile, b._replace(s=end, z=b.z + (b.z - a.z) / (b.s - a.s) * (end - b.s))]
    return profile


@cache
def reference_segments(case: str) -> pd.DataFrame:
    """A case's segments, made by our own flightpath.py from its profile and its route (table A-11)."""
    route = read_sheet("A-11_Routes")
    route = route[route["route_ID"] == case[4:]]
    x = route["X coordinate (m)"].to_numpy(dtype=float) * ROUNDED_MILE
    y = route["Y coordinate (m)"].to_numpy(dtype=float) * ROUNDED_MILE
    track_s = track_distance(x, y)
    if kind_of(case) == "arrival":
        # s = 0 is the touchdown. The routes end at x = 1300 m, too early for some of the landing rolls.
        track_s = track_s - track_s[-1] + x[-1] - TOUCHDOWN_M[case[:4]]
        x[-1] += 1000
        track_s[-1] += 1000
    return build_segments(subdivide(longer(reference_profile(case), track_s[0], track_s[-1])), track_s, x, y)


def our_terms(case: str, x, y) -> dict[str, np.ndarray]:
    """Our calculation of a case, for listeners at x, y (m)."""
    return segment_terms(reference_segments(case), reference_curves(case), MOUNTING[case[:4]], kind_of(case), x, y)


def receptors() -> pd.DataFrame:
    """The 18 listeners (table A-12): x and y in metres, by receptor_ID."""
    table = read_sheet("A-12_Receptors").set_index("receptor_ID")
    return table[["X coordinate (m)", "Y coordinate (m)"]].set_axis(["x", "y"], axis=1) * ROUNDED_MILE


def compare_receptors(case: str) -> pd.DataFrame:
    """Our SEL and the reference's, at each of the case's receptors (table B-1)."""
    table = read_sheet("B-1_SEL_Results")
    table = table[table["case_ID"] == case].set_index("receptor_ID")
    at = receptors().loc[table.index]
    ours, _ = event_levels(our_terms(case, at["x"], at["y"]))
    return pd.DataFrame({"ours": ours, "reference": table["SEL(dB)"].astype(float)}, index=table.index)


def compare_grid(case: str) -> pd.DataFrame:
    """The same at each point of the case's grid (table B-3)."""
    grid = read_sheet("B-3_Grid_Results")
    grid = grid[grid["case_ID"] == case]
    x, y = grid["grid_x(m)"].to_numpy(dtype=float), grid["grid_y(m)"].to_numpy(dtype=float)
    ours, _ = event_levels(our_terms(case, x, y))
    return pd.DataFrame({"x": x, "y": y, "ours": ours, "reference": grid["SEL(dB)"].to_numpy(dtype=float)})


def rms(differences) -> float:
    """Volume 3's equation 4-1: the root of the mean square of the differences."""
    return float(np.sqrt(np.mean(np.square(differences))))


# Our name of a term -> its column in table B-2, and what to multiply that by.
B2_COLUMNS = {
    "distance": ("NPD_interpolation_distance(ft)", FEET),
    "power": ("NPD_interpolation_thrust(lb/e)", 1),
    "elevation": ("angle_beta(°)", 1),
    "baseline": ("baseline_SEL(dB)", 1),
    "speed": ("speed_corr(dB)", 1),
    "installation": ("engine_Install_correction(dB)", 1),
    "lateral": ("lateral_attenuation(dB)", -1),
    "fraction": ("noise_fraction", 1),
    "start_of_roll": ("start_of_roll_correction(dB)", 1),
    "SEL": ("segment_SEL(dB)", 1),
}


def compare_segments(case: str, receptor: str) -> pd.DataFrame:
    """Every term of every segment, ours minus the reference's (table B-2)."""
    table = read_sheet("B-2_Segment_Results")
    table = table[(table["case_ID"] == case) & (table["receptor_ID"] == receptor)]
    at = receptors().loc[receptor]
    terms = our_terms(case, at["x"], at["y"])
    if len(table) != len(terms["SEL"]):
        raise ValueError(f"{case}: {len(terms['SEL'])} segments, the reference has {len(table)}")
    differences = pd.DataFrame({
        name: terms[name] - factor * table[column].to_numpy(dtype=float)
        for name, (column, factor) in B2_COLUMNS.items()
    })
    # The reference lists the air's impedance separately; our baseline includes it.
    differences["baseline"] -= table["acoustic_impedance_adjustment(dB)"].to_numpy(dtype=float)
    return differences
