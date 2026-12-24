import numpy as np
import pytest

from lisnoise.reference import all_cases, compare_grid, compare_receptors, compare_segments, rms

CASES = all_cases()


def test_twelve_cases():
    assert len(CASES) == 12


@pytest.mark.parametrize("case", CASES)
def test_receptors(case):
    levels = compare_receptors(case)
    assert (levels["ours"] - levels["reference"]).abs().max() < 0.01


@pytest.mark.parametrize("case", CASES)
def test_grid(case):
    # Volume 3, §4.3: "reduce the RMS difference to the order of 0.01 dB or less".
    levels = compare_grid(case)
    assert rms(levels["ours"] - levels["reference"]) < 0.01


@pytest.mark.parametrize("case", ["JETFAC", "JETWDC", "PROPDS"])
def test_every_term_of_every_segment(case):
    for receptor in compare_receptors(case).index:
        terms = compare_segments(case, receptor)
        assert terms["distance"].abs().max() < 0.001, receptor  # a millimetre
        for name in ("baseline", "speed", "installation", "lateral", "start_of_roll"):
            assert terms[name].abs().max() < 0.005, (receptor, name)


def test_rms():
    assert rms(np.array([3.0, -4.0])) == pytest.approx(np.sqrt(12.5))
