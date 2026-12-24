from pathlib import Path

import pytest

from lisnoise.settings import LIMITS, Settings, load_settings


def test_no_file_means_defaults(tmp_path):
    assert load_settings(tmp_path / "lisnoise.toml") == Settings()


def test_the_file_changes_only_what_it_names(tmp_path):
    file = tmp_path / "lisnoise.toml"
    file.write_text('maps = "public"\n[limits]\nLn = [40, 45, 50, 55, 60]\n')
    settings = load_settings(file)
    assert settings.maps == Path("public")
    assert settings.workers == Settings().workers
    assert settings.limits == LIMITS | {"Ln": [40, 45, 50, 55, 60]}


@pytest.mark.parametrize("text", ["wrokers = 4", "workers = 0", 'workers = "4"', "[limits]\nLdn = [1, 2, 3, 4, 5]",
                                  "[limits]\nLn = [50, 45, 55, 60, 65]", "workers ="])
def test_mistakes_are_errors(tmp_path, text):
    file = tmp_path / "lisnoise.toml"
    file.write_text(text)
    with pytest.raises(ValueError):
        load_settings(file)
