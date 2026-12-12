"""Reading adsb.lol trace files: everything one aircraft did in one day."""

import gzip
import json
from pathlib import Path

import pandas as pd 

# The 14 values of every point in a readsb trace, in order (see readsb's README-json.md)
COLUMNS = [
    "dt", "lat", "lon", "alt_baro", "gs", "track", "flags", "vrate",
    "details", "source", "alt_geom", "geom_rate", "ias", "roll",
]


def trace_path(day_dir: Path, icao: str) -> Path:
    """Where the trace of aircraft 'icao' is kept: traces/<last 2 hex digits>/trace_full_<icao>.json."""
    icao = icao.lower()
    return day_dir / "traces" / icao[-2:] / f"trace_full_{icao}.json"


def load_trace(path: Path) -> dict:
    """The raw contents of a trace file: a JSON object, compressed with gzip."""
    with gzip.open(path, "rt") as f:
        return json.load(f)
    
    
def trace_table(data: dict) -> tuple[dict, pd.DataFrame]:
    """The aircraft's details, and a table with one row per position."""
    info = {key: value for key, value in data.items() if key != "trace"}
    points = pd.DataFrame(data["trace"], columns=COLUMNS)
    
    points["time"] = pd.to_datetime(data["timestamp"] + points["dt"], unit="s", utc=True).dt.round("10ms")
    points["on_ground"] = points["alt_baro"] == "ground"
    points["alt_baro"] = pd.to_numeric(points["alt_baro"], errors="coerce")
    points["new_leg"] = (points["flags"] & 2) > 0
    
    # Some points carry a dictionary of extra details. Pick two of them out.
    def detail(key: str) -> pd.Series:
        return points["details"].map(lambda d: d.get(key) if isinstance(d, dict) else None)
    
    points["callsign"] = detail("flight").str.strip().ffill()
    points["qnh"] = pd.to_numeric(detail("nav_qnh"))
    
    return info, points.drop(columns=["dt", "details"])


def read_trace(path: Path) -> tuple[dict, pd.DataFrame]:
    """Load a trace file and turn it into a table."""
    return trace_table(load_trace(path))