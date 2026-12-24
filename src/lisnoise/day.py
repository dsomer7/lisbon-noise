"""One day at the airport: its movements, each ready to be turned into segments."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from lisnoise.airport import FEET, RunwayEnd, load_runway_ends, to_local
from lisnoise.anp import OUR_TYPES, Aircraft, Proxy, find_proxy, load_aircraft
from lisnoise.flightpath import Point, build_segments, subdivide
from lisnoise.flights import classify_flights, number_flights
from lisnoise.metar import load_metars
from lisnoise.motion import arrival_path, departure_path
from lisnoise.quality import add_qnh
from lisnoise.thrust import Air


UNKNOWN_TYPE = "A20N"  # what we take for an aircraft without a type: the most common one in Lisbon


@dataclass(frozen=True)
class Movement:
    """One arrival or departure, as the noise calculation wants it."""
    kind: str  # "arrival" or "departure"
    aircraft: Aircraft  # its stand-in from the ANP database...
    proxy: Proxy  # ...and the correction that goes with it
    air: Air
    profile: list[Point]  # what we measured, before Doc 29's extra cuts
    segments: pd.DataFrame


@dataclass
class Day:
    ends: dict[str, RunwayEnd]
    metars: pd.DataFrame
    moves: pd.DataFrame  # one row per arrival or departure
    flying: dict[int, pd.DataFrame]  # each flight's positions in the air
    ground: dict[str, pd.DataFrame]  # each aircraft's positions on the ground
    left_out: pd.DataFrame  # like `moves`: those that we can't calculate

    def movement(self, flight: int) -> Movement:
        """Everything about one flight (a row number of `moves`)."""
        move = self.moves.loc[flight]
        end = self.ends[move["runway"]]
        weather = self.metars[self.metars["time"] <= move["start"]].iloc[-1]
        air = Air(float(weather["temp_c"]), float(weather["qnh"]), end.elevation_m / FEET)
        proxy = find_proxy(move["icao"], move["type"])
        aircraft = load_aircraft(proxy.acft_id)

        if move["kind"] == "arrival":
            profile, *track = arrival_path(self.flying[flight], end, aircraft, air)
        else:
            nothing = self.flying[flight].iloc[:0]
            ground = self.ground.get(move["icao"], nothing)  # two aircraft were never seen on the ground
            before = move["start"] - ground["time"]
            just_before = ground[(before > pd.Timedelta(0)) & (before < pd.Timedelta(minutes=2))]
            profile, *track = departure_path(self.flying[flight], just_before, end, aircraft, air)
        segments = build_segments(subdivide(profile), *track)
        return Movement(move["kind"], aircraft, proxy, air, profile, segments)

    def all_movements(self) -> list[Movement]:
        """Every movement, in the order of the rows of `moves`."""
        return [self.movement(flight) for flight in self.moves.index]

    def find(self, callsign: str) -> int:
        """The flight number of a callsign."""
        return self.moves.index[self.moves["callsign"] == callsign][0]


def is_military(registrations: pd.Series) -> pd.Series:
    """Portuguese Air Force aircraft carry a serial number, like 16805, instead of letters like CS-TUA."""
    return registrations.str.fullmatch(r"\d+", na=False)


def complete_types(moves: pd.DataFrame) -> pd.DataFrame:
    """The moves with a type for every aircraft, and a column `guessed`, true where we had to invent it."""
    types = moves["icao"].map(OUR_TYPES).fillna(moves["type"])
    return moves.assign(type=types.fillna(UNKNOWN_TYPE), guessed=types.isna())


def can_calculate(moves: pd.DataFrame) -> pd.Series:
    """Whether a move has a runway, and a stand-in in the noise database."""
    stand_in = [find_proxy(icao, icao_type) is not None for icao, icao_type in zip(moves["icao"], moves["type"])]
    return moves["runway"].notna() & pd.Series(stand_in, index=moves.index, dtype=bool)


def load_day(points_file: Path, runways_file: Path, metar_file: Path) -> Day:
    points = pd.read_parquet(points_file)
    ends = load_runway_ends(runways_file)
    metars = load_metars(metar_file)
    flying = number_flights(points)
    flights = classify_flights(flying, ends)
    moves = flights[flights["kind"].isin(["arrival", "departure"])]
    moves = moves.assign(
        time=moves["end"].where(moves["kind"] == "arrival", moves["start"]),  # when it's at the runway
        military=is_military(moves["registration"]),
    )
    moves = complete_types(moves)
    possible = can_calculate(moves)
    moves, left_out = moves[possible], moves[~possible]
    flying = add_qnh(flying[flying["flight"].isin(moves.index)], metars)

    ground = points[points["on_ground"]].sort_values("time")
    x, y = to_local(ground["lat"], ground["lon"])
    ground = ground.assign(x=x, y=y)
    return Day(
        ends={end.name: end for end in ends},
        metars=metars,
        moves=moves,
        flying=dict(list(flying.groupby("flight"))),
        ground=dict(list(ground.groupby("icao"))),
        left_out=left_out,
    )
