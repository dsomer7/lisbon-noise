"""The airport's own noise monitoring stations: places in the city that we can name."""

import pandas as pd

from lisnoise.airport import to_local


def degrees(d: int, minutes: int, seconds: float) -> float:
    return d + minutes / 60 + seconds / 3600


# "Mapa Estratégico de Ruído 2023, Aeroporto Humberto Delgado", section 6a: north and west.
# Number 6 was switched off when runway 17/35 closed.
STATIONS = {
    "Pirescoxe": (degrees(38, 50, 3.96), -degrees(9, 5, 23.43)),
    "Camarate": (degrees(38, 48, 23.66), -degrees(9, 7, 20.37)),
    "Aeroporto": (degrees(38, 47, 26.02), -degrees(9, 8, 5.15)),
    "Cidade Universitária": (degrees(38, 44, 55.03), -degrees(9, 9, 14.95)),
    "Campolide": (degrees(38, 44, 0.34), -degrees(9, 9, 33.67)),
    "Alcântara": (degrees(38, 42, 29.10), -degrees(9, 10, 34.02)),
}


def load_stations() -> pd.DataFrame:
    """The stations from north to south: lat, lon, and x, y in metres."""
    table = pd.DataFrame.from_dict(STATIONS, orient="index", columns=["lat", "lon"])
    table["x"], table["y"] = to_local(table["lat"], table["lon"])
    return table
