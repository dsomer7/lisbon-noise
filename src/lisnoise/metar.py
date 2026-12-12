"""Weather reports (METARs): the wind and the air pressure at the airport, every half hour."""

import re
from pathlib import Path

import pandas as pd 

WIND = re.compile(r" (\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?KT ")
QNH = re.compile(r" Q(\d{4})")
TEMPERATURE = re.compile(r" (M?\d{2})/(M?\d{2}) ")


def parse_metar(text: str) -> dict:
    """Wind direction (degrees, None if variable), speed and gusts (knots), QNH (hPa) and temperature (°C)."""
    report = {"wind_dir": None, "wind_kt": None, "gust_kt": None, "qnh": None, "temp_c": None}
    if m := WIND.search(text):
        report["wind_dir"] = None if m[1] == "VRB" else int(m[1])
        report["wind_kt"] = int(m[2])
        report["gust_kt"] = int(m[3]) if m[3] else None
    if m := QNH.search(text):
        report["qnh"] = int(m[1])
    if m := TEMPERATURE.search(text):
        report["temp_c"] = int(m[1].replace("M", "-"))
    return report


def load_metars(path: Path) -> pd.DataFrame:
    """The Iowa Environmental Mesonet's METAR file: one row per report, with the parsed values."""
    table = pd.read_csv(path)
    parsed = pd.DataFrame([parse_metar(text) for text in table["metar"]])
    parsed.insert(0, "time", pd.to_datetime(table["valid"], utc=True))
    parsed["metar"] = table["metar"]
    return parsed