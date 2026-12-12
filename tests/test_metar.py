from lisnoise.metar import parse_metar


def test_ordinary_report():
    report = parse_metar("LPPT 021400Z 04008KT 9999 FEW030 15/07 Q1027 NOSIG")
    assert report == {"wind_dir": 40, "wind_kt": 8, "gust_kt": None, "qnh": 1027, "temp_c": 15}


def test_gusts_and_variable_direction():
    report = parse_metar("LPPT 021430Z 05007G26KT 010V090 9999 FEW030 15/07 Q1027 NOSIG")
    assert (report["wind_dir"], report["wind_kt"], report["gust_kt"]) == (50, 7, 26)


def test_calm_variable_wind_and_frost():
    report = parse_metar("LPPT 150600Z VRB02KT CAVOK M01/M03 Q1031 NOSIG")
    assert report["wind_dir"] is None
    assert report["wind_kt"] == 2
    assert report["temp_c"] == -1