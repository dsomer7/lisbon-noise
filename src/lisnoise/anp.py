"""EASA's ANP database: how loud an aircraft type is, by engine power and distance."""

import warnings
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np 
import pandas as pd 

from lisnoise.airport import FEET

ANP_DIR = Path("data/anp")
SUBSTITUTIONS_FILE = "anp_aircraft_substitutions_-_jets_heavy_props_22022018_.xlsx"
NPD_DISTANCES_FT = np.array([200, 400, 630, 1000, 2000, 4000, 6300, 10000, 16000, 25000])
NPD_DISTANCES_M = NPD_DISTANCES_FT * FEET
MIN_DISTANCE_M = 30.0  # Doc 29 Volume 2, §4.2: never read the curves closer than this


@cache
def read_table(name: str, folder: Path = ANP_DIR) -> pd.DataFrame:
    """One of the ANP table, e.g. "Aircraft". The files are separated by semicolons,"""
    table = pd.read_csv(folder / f"ANP2.3_{name}.csv", sep=";")
    text = table.select_dtypes("str").columns
    table[text] = table[text].apply(lambda column: column.str.strip())  # some names end in spaces
    return table


@dataclass(frozen=True)
class NoiseCurves:
    """The NPD curves of one aircraft in one operating mode: a row power, a column per distance."""
    powers: np.ndarray  # ascending, in the unit of the aircraft's power parameter
    levels: dict[str, np.ndarray]   # "SEL" and "LAmex", each of shape (powers, 10 distances)
    
    def level(self, metric: str, power, distance_m):
        """The level (dB) at any power and distance: Doc 29 Volume 2, §4.2, equations 4-3 to 4-5.
        
        Linear in power, linear in the logarithm of the distance. Outside the table, the first or last 
        two rows (or columns) are extended in a straight line. Works on numbers and arrays.
        """
        table = self.levels[metric]
        power = np.maximum(power, 1.0)  # a negative thrust counts as 1 lb
        log_d = np.log10(np.maximum(distance_m, MIN_DISTANCE_M))
        log_table = np.log10(NPD_DISTANCES_M)

        # Which two rows and which two columns to use: i and i + 1, j and j + 1.
        i = np.clip(np.searchsorted(self.powers, power, side="right") - 1, 0, len(self.powers) - 2)
        j = np.clip(np.searchsorted(log_table, log_d, side="right") - 1, 0, len(log_table) - 2)
        # How far along we are between the two: 0 to 1 inside the table, outside that range beyond it.
        f = (power - self.powers[i]) / (self.powers[i + 1] - self.powers[i])
        g = (log_d - log_table[j]) / (log_table[j + 1] - log_table[j])

        near = table[i, j] + f * (table[i + 1, j] - table[i, j])
        far = table[i, j + 1] + f * (table[i + 1, j + 1] - table[i, j + 1])
        return near + g * (far - near)
    
    
@dataclass(frozen=True)
class Aircraft:
    """One aircraft of the ANP database, with what the noise calculation needs."""
    acft_id: str
    engines: int
    mounting: str  # where the engines are: "Wing", "Fuselage" or "Prop"
    power_unit: str
    static_thrust_lb: float  # one engine, at sea level, standing still
    max_landing_weight_lb: float
    approach: NoiseCurves
    departure: NoiseCurves

    def curves(self, kind: str) -> NoiseCurves:
        """The curves for an "arrival" or a "departure"."""
        return self.approach if kind == "arrival" else self.departure


def load_curves(npd_id: str, mode: str) -> NoiseCurves:
    """The SEL and LAmax curves of an NPD_ID, in mode "A" (approach) or "D" (departure)."""
    npd = read_table("NPD_data")
    npd = npd[(npd["NPD_ID"] == npd_id) & (npd["Op Mode"] == mode)].sort_values("Power Setting")
    columns = [f"L_{d}ft" for d in NPD_DISTANCES_FT]
    levels = {metric: npd.loc[npd["Noise Metric"] == metric, columns].to_numpy(dtype=float)
              for metric in ("SEL", "LAmax")}
    powers = npd.loc[npd["Noise Metric"] == "SEL", "Power Setting"].to_numpy(dtype=float)
    return NoiseCurves(powers, levels)


@cache
def load_aircraft(acft_id: str) -> Aircraft:
    table = read_table("Aircraft").set_index("ACFT_ID")
    row = table.loc[acft_id]
    return Aircraft(
        acft_id=acft_id,
        engines=int(row["Number Of Engines"]),
        mounting=row["Lateral Directivity Identifier"],
        power_unit=row["Power Parameter"],
        static_thrust_lb=float(row["Max Sea Level Static Thrust (lb)"]),
        max_landing_weight_lb=float(row["Max Gross Landing Weight (lb)"]),
        approach=load_curves(row["NPD_ID"], "A"),
        departure=load_curves(row["NPD_ID"], "D"),
    )


@dataclass(frozen=True)
class Proxy:
    """The ANP aircraft that stands in for an ICAO type, and how many dB to add to its curves."""
    acft_id: str
    departure_db: float
    arrival_db: float
    source: str  # "EASA" (the substitutions table) or "ours"

    def delta(self, kind: str) -> float:
        return self.arrival_db if kind == "arrival" else self.departure_db


# What EASA's table doesn't have. These are this project's guesses, NOT EASA's recommendations.
OUR_PROXIES = {
    "A339": Proxy("A330-343", 0.0, 0.0, "ours"),  # the A330neo: the same wing and body, newer engines
    "B78X": Proxy("7878R", 3.2, 2.8, "ours"),  # a longer 787-9: that type's proxy and corrections
    "LJ75": Proxy("LEAR35", -4.6, 1.2, "ours"),  # a newer LJ45: the same
    "C68A": Proxy("CNA680", 1.1, 0.0, "ours"),  # a sister of the C680: the same
    "PC24": Proxy("CNA525C", 0.0, 0.0, "ours"),  # a light jet of the same size and engines (FJ44-4A)
}

# Aircraft whose type is missing or wrong in adsb.lol's data, by ICAO address. Their real types are in
# the records of Lisbon Finals, a station that photographs them (lesson 17).
OUR_TYPES = {
    "4403a7": "A20N",  # OE-LUI of easyJet Europe, which our data calls OE-DWW, a Cessna 172
    "495154": "A21N",  # CS-TJT of TAP
    "495155": "A21N",  # CS-TJU
    "4952d3": "A21N",  # CS-TVS
}


@cache
def load_proxies() -> dict[str, Proxy]:
    """ICAO type → proxy: EASA's substitutions table, then our own additions."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # openpyxl doesn't know one of Excel's extensions
        table = pd.read_excel(ANP_DIR / SUBSTITUTIONS_FILE, sheet_name="by ICAO code")
    # Some types have a row per engine maker, and our data doesn't say which engines an aircraft has.
    # Doc 29 Volume 2, §G5: when the variant is unknown, take the largest correction.
    table = table.sort_values("DELTA_DEP_dB", ascending=False).drop_duplicates("ICAO_CODE")
    proxies = {
        row["ICAO_CODE"]: Proxy(row["ANP_PROXY"], row["DELTA_DEP_dB"], row["DELTA_APP_dB"], "EASA")
        for _, row in table.iterrows()
    }
    return proxies | OUR_PROXIES


def find_proxy(icao: str, icao_type) -> Proxy | None:
    """The stand-in for one aircraft, from its address and its (possibly missing) type."""
    return load_proxies().get(OUR_TYPES.get(icao, icao_type))