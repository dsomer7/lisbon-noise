"""From a date to a finished map."""

import datetime
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lisnoise.airport import TO_LOCAL
from lisnoise.day import Day, load_day
from lisnoise.exposure import DAY_S, average_level, levels_at, number_above
from lisnoise.fetch import fetch_day
from lisnoise.footprints import load_footprints
from lisnoise.grid import LISBON, Grid
from lisnoise.measured import LEVELS_FILE, TERRACE, load_levels
from lisnoise.periods import hours_of, penalty_weights, period_of
from lisnoise.settings import Settings
from lisnoise.stations import load_stations
from lisnoise.webmap import Layer, band, write_page

DATA = Path("data")
CAVEAT = ("A model of one single day, not an official map. Under the approach to runway 02 it's probably right within "
          "3 dB, and probably on the quiet side. Departures have not been checked against measurements.")
MEANINGS = {
    "Lden": "The average over 24 hours, with evening flights counted 3 times and night flights 10 times.",
    "Ln": "The average over the night, 23:00 to 07:00.",
    "N70": "How many flights were louder than 70 dB: about where a talk outdoors is interrupted.",
}


@dataclass(frozen=True)
class DayFiles:
    """Where the data of one day is kept."""
    date: datetime.date

    @property
    def points(self) -> Path:
        return DATA / f"lppt-{self.date}.parquet"

    @property
    def metars(self) -> Path:
        return DATA / f"metar-lppt-{self.date}.csv"

    @property
    def runways(self) -> Path:
        return DATA / "runways.csv"

    def fetch(self) -> None:
        fetch_day(self.date, self.points, self.metars, self.runways)

    def load(self) -> Day:
        self.fetch()
        return load_day(self.points, self.runways, self.metars)


def describe(day: Day) -> str:
    """The day in a few lines: what flew where, and what we had to guess or leave out."""
    moves, civil = day.moves, ~day.moves["military"]
    lines = [f"{civil.sum()} civil and {(~civil).sum()} military movements"]
    counts = moves[civil].groupby(["kind", "runway"]).size()
    lines += [f"  {count:4d} {kind}s on runway {runway}" for (kind, runway), count in counts.items()]
    common = moves.loc[civil & ~moves["guessed"], "type"].value_counts().head(6)
    lines.append("most common types: " + ", ".join(f"{name} {count}" for name, count in common.items()))
    if moves["guessed"].any():
        lines.append(f"type unknown, calculated as an {moves.loc[moves['guessed'], 'type'].iloc[0]}: "
                     + ", ".join(moves.loc[moves["guessed"], "callsign"].fillna("?")))
    if len(day.left_out):
        lines.append("left out, no stand-in or no runway: "
                     + ", ".join(f"{row.callsign} ({row.type})" for row in day.left_out.itertuples()))
    return "\n".join(lines)


def calculate_layers(day: Day, grid: Grid, settings: Settings) -> list[Layer]:
    sel, lamax = load_footprints(day.all_movements(), grid, workers=settings.workers)
    civil = ~day.moves["military"].to_numpy()
    periods = period_of(day.moves["time"])
    values = {
        "Lden": average_level(sel, DAY_S, civil * penalty_weights(periods)),
        "Ln": average_level(sel, hours_of("night") * 3600, civil & (periods == "night")),
        "N70": number_above(lamax, 70, civil),
    }
    return [Layer(name, "flights" if name == "N70" else "dB", MEANINGS[name], values[name], settings.limits[name])
            for name in values]


def cut_off(layer: Layer) -> bool:
    """Whether the lowest band runs over the edge of the grid, so that its area is too small."""
    v = layer.values
    return max(v[0].max(), v[-1].max(), v[:, 0].max(), v[:, -1].max()) >= layer.limits[0]


def measured_lden(date: datetime.date, path: Path = LEVELS_FILE) -> float | None:
    """What the station of Lisbon Finals measured that day, if we have its file and the day is complete."""
    if not path.exists():
        return None
    readings = load_levels(path, str(date))
    if len(readings) < 0.9 * DAY_S:
        return None
    times = pd.to_datetime(readings["time"], unit="s", utc=True)
    return float(average_level(readings["level"], len(readings), penalty_weights(period_of(times))))


def find_places(day: Day, lden: np.ndarray, grid: Grid, measured: float | None) -> list[dict]:
    """The markers: the airport's stations with our level, and the terrace if there's a measurement."""
    stations = load_stations()
    weights = ~day.moves["military"].to_numpy() * penalty_weights(period_of(day.moves["time"]))
    levels = average_level(levels_at(day.all_movements(), stations)[0].to_numpy(), DAY_S, weights)
    places = [{"lon": place["lon"], "lat": place["lat"], "colour": "#444",
               "text": f"{name}, a station of the airport. Our Lden: {level:.1f} dB"}
              for (name, place), level in zip(stations.iterrows(), levels)]
    if measured is not None:
        lon, lat = TO_LOCAL.transform(*TERRACE, direction="INVERSE")
        ours = lden[abs(grid.y - TERRACE[1]).argmin(), abs(grid.x - TERRACE[0]).argmin()]
        places.append({"lon": lon, "lat": lat, "colour": "#1f78b4",
                       "text": f"The terrace of Lisbon Finals. Measured Lden, all sounds: {measured:.1f} dB. "
                               f"Our map: {ours:.1f} dB"})
    return places


def make_map(date: datetime.date, page: Path, first: str, settings: Settings, grid: Grid = LISBON) -> None:
    """Everything, from the download to the page. `first` is the metric that the page starts with."""
    day = DayFiles(date).load()
    print(describe(day))
    layers = calculate_layers(day, grid, settings)
    for layer in layers:
        _, area = band(grid, layer.values, layer.limits[0], np.inf)
        print(f"{layer.name:4s} over {layer.limits[0]} {layer.unit}: {area:.1f} km2"
              + ("  (cut off by the edge of the grid)" if cut_off(layer) else ""))
    places = find_places(day, layers[0].values, grid, measured_lden(date))
    layers.sort(key=lambda layer: layer.name != first)  # False before True: `first` to the front
    civil = (~day.moves["military"]).sum()
    texts = {"date": f"{date.day} {date:%B %Y}", "caveat": CAVEAT,
             "summary": f"{civil} arrivals and departures, calculated from the tracks that the aircraft broadcast."}
    write_page(page, grid, layers, places, texts)
    print(f"Saved {page} ({page.stat().st_size / 1e6:.1f} MB)")
