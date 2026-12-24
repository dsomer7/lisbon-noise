import datetime
import gzip
import io
import json
import tarfile

import pytest

from lisnoise.airport import ARP_LAT, ARP_LON
from lisnoise.fetch import ARCHIVE, METARS, Joined, NotAvailable, extract_archive, fetch_day, save_whole


class FakeDownload(io.BytesIO):
    def __init__(self, data: bytes, promised: int | None = None):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if promised is None else promised)}


def fake_server(files: dict[str, FakeDownload]):
    def opener(url: str):
        if url not in files:
            raise NotAvailable(url)
        return files[url]
    return opener


def test_addresses():
    day = datetime.date(2026, 12, 31)
    assert "globe_history_2026/releases/download/v2026.12.31-planes" in ARCHIVE.format(day=day, part="aa")
    assert "year1=2026&month1=12&day1=31&year2=2027&month2=1&day2=1" in METARS.format(
        day=day, next=day + datetime.timedelta(days=1))


def test_parts_are_joined_until_one_is_missing():
    server = fake_server({"a": FakeDownload(b"noise "), "b": FakeDownload(b"over Lisbon")})
    joined = Joined(["a", "b", "c"], server)
    assert io.BufferedReader(joined).read() == b"noise over Lisbon"
    assert joined.done == 17


def test_the_first_part_must_exist():
    with pytest.raises(NotAvailable):
        Joined(["a"], fake_server({}))


def test_a_broken_download_is_an_error():
    server = fake_server({"a": FakeDownload(b"half", promised=8)})
    with pytest.raises(ConnectionError):
        io.BufferedReader(Joined(["a"], server)).read()


def trace(icao: str, lat: float) -> bytes:
    point = [0, lat, ARP_LON, 3000, 200, 22, 0, 0, None, "adsb_icao", 3100, 0, None, None]
    return gzip.compress(json.dumps({"icao": icao, "r": "CS-TST", "t": "A20N", "timestamp": 1796169600,
                                     "trace": [point]}).encode())


def make_archive(files: dict[str, bytes]) -> io.BytesIO:
    target = io.BytesIO()
    with tarfile.open(fileobj=target, mode="w") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    target.seek(0)
    return target


def test_only_aircraft_near_lisbon_leave_the_archive():
    archive = make_archive({"./README.txt": b"hello", "./traces/02/trace_full_abcd02.json": trace("abcd02", ARP_LAT + 0.1),
                            "./traces/01/trace_full_abcd01.json": trace("abcd01", ARP_LAT),
                            "./traces/03/trace_full_abcd03.json": trace("abcd03", 60.0)})
    points = extract_archive(archive)
    assert points["icao"].tolist() == ["abcd01", "abcd02"]  # in the order of their names


def test_an_interrupted_file_never_gets_the_right_name(tmp_path):
    def write(path):
        path.write_text("half")
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        save_whole(tmp_path / "day.parquet", write)
    assert not (tmp_path / "day.parquet").exists()


def test_today_is_not_over(tmp_path):
    today = datetime.datetime.now(datetime.UTC).date()
    with pytest.raises(NotAvailable):
        fetch_day(today, tmp_path / "p", tmp_path / "m", tmp_path / "r")


def test_nothing_is_fetched_twice(tmp_path):
    files = [tmp_path / name for name in ("points", "metars", "runways")]
    for file in files:
        file.write_text("there")
    fetch_day(datetime.date(2026, 12, 2), *files)  # would fail or take minutes otherwise
    assert [file.read_text() for file in files] == ["there"] * 3
