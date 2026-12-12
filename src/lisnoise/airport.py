"""Lisbon Humberto Delgado airport (ICAO code LPPT): where it is and its runways."""

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd 

from lisnoise.geo import local_transformer

# The aerodrome reference point, from OurAirports: the official "centre" of the airport.
ARP_LAT, ARP_LON = 38.7813, -9.1359  # latitude, longitude

FEET = 0.3048 # metres in a foot

TO_LOCAL = local_transformer(ARP_LAT, ARP_LON)  # metres east and north of the ARP


def to_local(lat, lon):
    """Metres east and north of the airport's reference point, for single values or whole columns."""
    return TO_LOCAL.transform(lon, lat)  # pyproj uses (lon, lat) order


@dataclass
class RunwayEnd:
    """One end of a runway, as seen by an aircraft landing there or taking off from there."""
    name: str  # e.g. "02": the magnetic heading, 020°, in tens of degrees
    x: float  # where the pavement starts, in metres east of the reference point...
    y: float  # ...and north of it
    heading: float  # true heading along the runway, degrees clockwise from north
    elevation_m: float
    displaced_m: float  # how far down the runway the landing threshold is
    
    @property
    def threshold(self) -> tuple[float, float]:
        """Where landing aircraft may touch down from: the end, moved down the runway."""
        angle = math.radians(self.heading)
        return self.x + self.displaced_m * math.sin(angle), self.y + self.displaced_m * math.cos(angle)
    
    
def load_runway_ends(path: Path, airport: str = "LPPT") -> list[RunwayEnd]:
    """Both ends of every open runway of `airport`, from OurAirports' runways.csv."""
    table = pd.read_csv(path, dtype={"le_ident": str, "he_ident": str})
    runways = table[(table["airport_ident"] == airport) & (table["closed"] == 0)]

    ends = []
    for _, row in runways.iterrows():
        x_le, y_le = to_local(row["le_latitude_deg"], row["le_longitude_deg"])
        x_he, y_he = to_local(row["he_latitude_deg"], row["he_longitude_deg"])
        heading = math.degrees(math.atan2(x_he - x_le, y_he - y_le)) % 360  # from le towards he
        for side, x, y, h in [("le", x_le, y_le, heading), ("he", x_he, y_he, (heading + 180) % 360)]:
            displaced_ft = row[f"{side}_displaced_threshold_ft"]
            ends.append(
                RunwayEnd(
                    name=row[f"{side}_ident"],
                    x=float(x),
                    y=float(y),
                    heading=h,
                    elevation_m=float(row[f"{side}_elevation_ft"]) * FEET,
                    displaced_m=0.0 if pd.isna(displaced_ft) else float(displaced_ft) * FEET,
                )
            )
    return ends