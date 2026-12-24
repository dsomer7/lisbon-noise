import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lisnoise import main as program
from lisnoise.day import UNKNOWN_TYPE, complete_types
from lisnoise.fetch import NotAvailable
from lisnoise.report import cut_off
from lisnoise.webmap import Layer


def test_arguments():
    args = program.build_parser().parse_args(["map", "2026-12-02", "--metric", "ln", "--html", "x.html"])
    assert (args.command, args.date, args.metric) == ("map", datetime.date(2026, 12, 2), "ln")
    assert args.html == Path("x.html") and args.workers is None


@pytest.mark.parametrize("words", [[], ["map"], ["map", "2026-13-01"], ["map", "2026-12-02", "--workers", "0"],
                                   ["map", "2026-12-02", "--metric", "loud"], ["dance", "2026-12-02"]])
def test_wrong_arguments_stop_the_program(words, capsys):
    with pytest.raises(SystemExit) as stop:
        program.build_parser().parse_args(words)
    assert stop.value.code == 2
    assert "usage" in capsys.readouterr().err


def test_a_missing_day_is_a_sentence_not_a_traceback(monkeypatch):
    def fail(args):
        raise NotAvailable("no archive")
    monkeypatch.setattr(program, "run", fail)
    monkeypatch.setattr("sys.argv", ["lisnoise", "fetch", "2026-12-02"])
    with pytest.raises(SystemExit, match="lisnoise: no archive"):
        program.main()


def test_unknown_types_are_guessed_and_marked():
    moves = pd.DataFrame({"icao": ["495154", "39bb29", "abcdef"], "type": [None, None, "E190"]})
    done = complete_types(moves)
    assert done["type"].tolist() == ["A21N", UNKNOWN_TYPE, "E190"]
    assert done["guessed"].tolist() == [False, True, False]


def test_a_contour_over_the_edge_is_noticed():
    values = np.full((5, 5), 40.0)
    values[2, 2] = 80
    layer = Layer("Lden", "dB", "", values, [55, 60, 65, 70, 75])
    assert not cut_off(layer)
    values[2, 4] = 56
    assert cut_off(layer)
