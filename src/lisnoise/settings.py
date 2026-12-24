"""What you can change without touching the code: an optional file, lisnoise.toml."""

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from lisnoise.footprints import WORKERS

SETTINGS_FILE = Path("lisnoise.toml")
LIMITS = {"Lden": [55, 60, 65, 70, 75], "Ln": [45, 50, 55, 60, 65], "N70": [10, 50, 100, 200, 300]}


@dataclass(frozen=True)
class Settings:
    maps: Path = Path("maps")  # the folder for finished maps
    workers: int = WORKERS  # processes for the footprints
    limits: dict[str, list[float]] = field(default_factory=lambda: dict(LIMITS))  # where the colours change


def load_settings(path: Path = SETTINGS_FILE) -> Settings:
    """The defaults, with whatever the file changes. Mistakes are errors: a typo mustn't be ignored."""
    if not path.exists():
        return Settings()
    given = tomllib.loads(path.read_text(encoding="utf-8"))
    if unknown := given.keys() - {f.name for f in fields(Settings)}:
        raise ValueError(f"{path}: I don't know the setting {', '.join(sorted(unknown))}")
    limits = given.get("limits", {})
    if unknown := limits.keys() - LIMITS.keys():
        raise ValueError(f"{path}: there are no limits for {', '.join(sorted(unknown))}, only for {', '.join(LIMITS)}")
    for name, values in limits.items():
        if len(values) != 5 or values != sorted(set(values)):
            raise ValueError(f"{path}: {name} needs 5 limits, from low to high")
    workers = given.get("workers", WORKERS)
    if not isinstance(workers, int) or workers < 1:
        raise ValueError(f"{path}: workers must be a whole number, at least 1")
    return Settings(Path(given.get("maps", "maps")), workers, LIMITS | limits)
