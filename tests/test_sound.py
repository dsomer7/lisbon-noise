import numpy as np
import pytest

from lisnoise.sound import (
    BANDS,
    a_level,
    a_weighting,
    add_levels,
    level,
    pressure,
    sound_exposure_level,
    spectrum_at,
)


def test_one_pascal_is_94_db():
    assert level(1.0) == pytest.approx(93.98, abs=0.01)
    assert pressure(94) == pytest.approx(1.0, abs=0.01)


def test_ten_times_the_pressure_is_20_db():
    assert level(10.0) - level(1.0) == pytest.approx(20)


def test_adding_decibels():
    assert add_levels([60, 60]) == pytest.approx(63.01, abs=0.01)
    assert add_levels([60, 70]) == pytest.approx(70.41, abs=0.01)
    assert add_levels([50] * 10) == pytest.approx(60)


def test_add_levels_along_an_axis():
    rows = np.array([[60, 60], [70, 70]])
    assert add_levels(rows, axis=1) == pytest.approx([63.01, 73.01], abs=0.01)


def test_a_weighting():
    # IEC 61672-1's table, at the nominal frequencies (within 0.1 dB of the exact ones).
    expected = {63: -26.2, 125: -16.1, 250: -8.6, 500: -3.2, 1000: 0.0, 2000: 1.2, 4000: 1.0, 8000: -1.1}
    for f, a in expected.items():
        assert a_weighting(f) == pytest.approx(a, abs=0.1)


def test_a_level_of_a_flat_spectrum_at_1khz_only():
    spectrum = np.full(len(BANDS), -100.0)
    spectrum[BANDS == 1000] = 70
    assert a_level(spectrum) == pytest.approx(70, abs=0.01)


def test_spectrum_at_1000_ft_is_unchanged():
    spectrum = np.full(len(BANDS), 70.0)
    assert spectrum_at(spectrum, 304.8) == pytest.approx(spectrum)


def test_spectrum_at_twice_the_distance():
    # 6 dB of spreading, plus the absorption over the extra 304.8 m: 0.59 dB/100 m at 1 kHz.
    spectrum = np.full(len(BANDS), 70.0)
    at_1khz = spectrum_at(spectrum, 609.6)[BANDS == 1000][0]
    assert at_1khz == pytest.approx(70 - 6.02 - 0.59 * 3.048, abs=0.01)


def test_spectrum_at_many_distances():
    assert spectrum_at(np.zeros(len(BANDS)), [100, 200, 300]).shape == (3, len(BANDS))


def test_sel_of_a_steady_sound():
    # 10 seconds at 70 dB carry as much energy as 1 second at 80 dB.
    assert sound_exposure_level(np.full(20, 70.0), dt=0.5) == pytest.approx(80)