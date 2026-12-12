import pytest

from lisnoise.airport import ARP_LAT, ARP_LON, load_runway_ends, to_local

HEADER = (
    "id,airport_ref,airport_ident,length_ft,width_ft,surface,lighted,closed,"
    "le_ident,le_latitude_deg,le_longitude_deg,le_elevation_ft,le_heading_degT,le_displaced_threshold_ft,"
    "he_ident,he_latitude_deg,he_longitude_deg,he_elevation_ft,he_heading_degT,he_displaced_threshold_ft"
)


def test_reference_point_is_the_origin():
    x, y = to_local(ARP_LAT, ARP_LON)
    assert x == pytest.approx(0, abs=1e-6)
    assert y == pytest.approx(0, abs=1e-6)


def test_north_is_y_and_east_is_x():
    x, y = to_local(ARP_LAT + 0.01, ARP_LON)
    assert x == pytest.approx(0, abs=0.01)
    assert y == pytest.approx(1110.1, abs=0.1)  # a hundredth of a degree of latitude, here

    x, y = to_local(ARP_LAT, ARP_LON + 0.01)
    assert x == pytest.approx(868.9, abs=0.1)  # longitude degrees are shorter


def make_runways_csv(path):
    """A runway pointing due north from the reference point, 1 km long, and a closed one."""
    north_end = ARP_LAT + 1000 / 111_011  # about 1 km north
    path.write_text(
        HEADER + "\n"
        f"1,1,LPPT,3280,148,ASP,1,0,01,{ARP_LAT},{ARP_LON},300,0,100,19,{north_end},{ARP_LON},310,180,\n"
        f"2,1,LPPT,3280,148,ASP,1,1,09,{ARP_LAT},{ARP_LON},300,90,,27,{ARP_LAT},{ARP_LON + 0.01},300,270,\n"
    )
    return path


def test_runway_names_keep_their_leading_zero(tmp_path):
    ends = load_runway_ends(make_runways_csv(tmp_path / "runways.csv"))
    assert [end.name for end in ends] == ["01", "19"]  # and the closed runway is left out


def test_runway_headings_come_from_the_ends(tmp_path):
    ends = load_runway_ends(make_runways_csv(tmp_path / "runways.csv"))
    assert ends[0].heading == pytest.approx(0, abs=0.01)
    assert ends[1].heading == pytest.approx(180, abs=0.01)


def test_threshold_is_moved_down_the_runway(tmp_path):
    first, second = load_runway_ends(make_runways_csv(tmp_path / "runways.csv"))
    x, y = first.threshold
    assert y == pytest.approx(100 * 0.3048, abs=0.01)  # 100 ft north of the end
    assert second.threshold == (second.x, second.y)  # no displaced threshold: the end itself