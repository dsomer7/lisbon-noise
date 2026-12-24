"""Getting a day's data from the internet: only when it's missing, and only the part that we need."""

import datetime
import gzip
import io
import json
import shutil
import tarfile
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from lisnoise.extract import RADIUS_M, near_points, passes_near

ARCHIVE = ("https://github.com/adsblol/globe_history_{day:%Y}/releases/download/"
           "v{day:%Y.%m.%d}-planes-readsb-prod-0/v{day:%Y.%m.%d}-planes-readsb-prod-0.tar.{part}")
METARS = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=LPPT&data=metar"
          "&year1={day:%Y}&month1={day.month}&day1={day.day}"
          "&year2={next:%Y}&month2={next.month}&day2={next.day}&tz=Etc/UTC&format=onlycomma")
RUNWAYS = "https://davidmegginson.github.io/ourairports-data/runways.csv"


class NotAvailable(Exception):
    """Somebody else's server doesn't have what we asked for."""


def download(url: str) -> BinaryIO:
    try:
        return urllib.request.urlopen(url, timeout=60)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise NotAvailable(url) from None
        raise


class Joined(io.RawIOBase):
    """Several downloads, one after the other, that can be read like one file."""

    def __init__(self, urls: Iterable[str], opener: Callable[[str], BinaryIO] = download):
        self.urls, self.opener = iter(urls), opener
        self.current = opener(next(self.urls))  # the first one has to exist
        self.left = self.size()
        self.done = 0  # bytes so far

    def size(self) -> int:
        return int(self.current.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while self.left == 0:
            try:
                self.current = self.opener(next(self.urls))
            except (NotAvailable, StopIteration):  # there was no further part: the end
                return 0
            self.left = self.size()
        data = self.current.read(min(len(buffer), self.left))
        if not data:
            raise ConnectionError(f"the download broke off, {self.left / 1e6:.0f} MB before its end")
        buffer[:len(data)] = data
        self.left -= len(data)
        self.done += len(data)
        return len(data)


def extract_archive(stream: BinaryIO, radius_m: float = RADIUS_M, progress=lambda files, found: None) -> pd.DataFrame:
    """Like `extract_day`, but straight from the archive, without unpacking it to the disk."""
    tables, files = {}, 0
    with tarfile.open(fileobj=stream, mode="r|") as archive:  # "|": read it once, from start to end
        for member in archive:
            if member.isfile() and Path(member.name).name.startswith("trace_full_"):
                data = json.loads(gzip.decompress(archive.extractfile(member).read()))
                if passes_near(data["trace"], radius_m):
                    points = near_points(data, radius_m)
                    if len(points) > 0:
                        tables[member.name] = points
                files += 1
                if files % 1000 == 0:
                    progress(files, len(tables))
    if not tables:
        raise NotAvailable(f"no aircraft near Lisbon in {files} files")
    return pd.concat([tables[name] for name in sorted(tables)], ignore_index=True)


def save_whole(path: Path, write: Callable[[Path], object]) -> None:
    """Write a file under another name first, so that a file with the right name is always complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".part")
    write(unfinished)
    unfinished.replace(path)


def save_url(url: str, path: Path) -> None:
    def write(unfinished: Path) -> None:
        with download(url) as source, open(unfinished, "wb") as target:
            shutil.copyfileobj(source, target)
    save_whole(path, write)


def fetch_points(day: datetime.date, path: Path) -> None:
    """One day of the whole world, about 3.5 GB, down to Lisbon's 4 MB."""
    stream = Joined(ARCHIVE.format(day=day, part=f"a{letter}") for letter in "abcdefgh")

    def progress(files: int, found: int) -> None:
        print(f"\r  {files:6d} aircraft, {found} of them near Lisbon, {stream.done / 1e9:.1f} GB", end="", flush=True)

    points = extract_archive(io.BufferedReader(stream, 1 << 20), progress=progress)
    print()
    save_whole(path, points.to_parquet)


def fetch_metars(day: datetime.date, path: Path) -> None:
    save_url(METARS.format(day=day, next=day + datetime.timedelta(days=1)), path)


def fetch_day(day: datetime.date, points_file: Path, metar_file: Path, runways_file: Path) -> None:
    """Whatever is missing for one day."""
    if day >= datetime.datetime.now(datetime.UTC).date():
        raise NotAvailable(f"{day} isn't over yet")
    if not runways_file.exists():
        print(f"fetching {runways_file}")
        save_url(RUNWAYS, runways_file)
    if not points_file.exists():
        print(f"fetching {points_file}: this downloads about 3.5 GB, and keeps 4 MB")
        try:
            fetch_points(day, points_file)
        except NotAvailable as error:
            raise NotAvailable(f"adsb.lol has no archive for {day}: {error}") from None
    if not metar_file.exists():
        print(f"fetching {metar_file}")
        fetch_metars(day, metar_file)
