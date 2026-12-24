# lisnoise

[![tests](https://github.com/dsomer7/lisbon-noise/actions/workflows/tests.yml/badge.svg)](https://github.com/dsomer7/lisbon-noise/actions/workflows/tests.yml)

How loud is Lisbon airport, street by street? lisnoise takes the positions that aircraft broadcast by radio, works out how
loud each flight was at 84,201 points of the city, and adds them up to a map that opens in any browser. I built it step by
step, to learn how aircraft noise maps are made.

![Noise map of Lisbon, 2 December 2026](docs/map.png)

*Lden on 2 December 2026: 493 flights, landing from the south and taking off to the north.*

## How it works

1. **Tracks.** A day of positions from [adsb.lol](https://adsb.lol), split into arrivals and departures.
2. **Flights.** Speed, height above the ground (with the air pressure from weather reports) and engine power, computed from
   the way each aircraft moved.
3. **Noise.** The method of [ECAC Doc 29](https://www.ecac-ceac.org), 5th edition, with the noise curves of EASA's ANP database:
   how loud each piece of each flight is at each point.
4. **Maps.** Lden, the level that European noise law uses; Ln, the night; and N70, the number of flights louder than 70 dB.

## How right is it?

- **The formulas**: they reproduce the reference cases that ECAC publishes with Doc 29 (`tests/test_reference.py`).
- **Landings**: compared with a sound level meter 1.4 km before runway 02, for 236 flights of one day. At its true height, the model
  is 2.3 dB quieter on average, and single flights scatter by 2.2 dB around that. Up to 3 dB could be the microphone's surroundings.
- **Tuning**: corrections for each aircraft type, learned on nine other days, improve single flights but change the map by less
  than 0.1 dB. They are not used.
- **Departures**: not checked against any measurement.

Known errors: about one landing in twenty is missing from the data; all ground is taken to be as high as the runway; wind and
buildings are ignored; and a map shows one day, not a year. It is a hobby project, **not an official noise map**. The official ones
are at [APA](https://apambiente.pt).

## Try it

You need [uv](https://docs.astral.sh/uv/), and one download by hand: EASA's
[ANP database](https://www.easa.europa.eu/en/domains/environment/policy-support-and-research/aircraft-noise-and-performance-anp-data)
("legacy" version 2.3), with its CSV files and the substitutions table in `data/anp/`.

```bash
uv sync
uv run lisnoise flights 2026-12-02       # what flew, and on which runway
uv run lisnoise map 2026-12-02 --open    # calculate the noise and show the map
```

A new day is a download of about 3.5 GB, of which 4 MB are kept, and then some minutes of calculation on several cores. See
`uv run lisnoise map --help`, and these settings in an optional `lisnoise.toml`:

```toml
workers = 4                            # processes for the calculation
maps = "maps"                          # where the maps go

[limits]
Lden = [55, 60, 65, 70, 75]            # where the colours change; also Ln and N70
```

## Tests

`uv run pytest` runs all of them if you have the data: EASA's in `data/anp/`, and ECAC's workbook of Volume 3 in `data/doc29/` for
the reference cases. Without it, the tests that need it are skipped, and that's also how they run on GitHub: **a green badge
doesn't include the reference cases**.

## Data and licences

The code is under the MIT licence. The data isn't part of this repository, and has its own terms:

| data | from | licence |
|---|---|---|
| aircraft positions | [adsb.lol](https://adsb.lol) | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| noise measurements | [Lisbon Finals](https://lisbonfinals.com) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| noise curves | EASA ANP database, version 2.3 | with credit to EASA |
| method and reference cases | ECAC Doc 29, 5th edition | with credit to ECAC |
| weather reports | [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu) | free to use |
| runways | [OurAirports](https://ourairports.com) | public domain |
| streets on the map | [OpenFreeMap](https://openfreemap.org) © [OpenMapTiles](https://openmaptiles.org), data from [OpenStreetMap](https://www.openstreetmap.org/copyright) | ODbL |
