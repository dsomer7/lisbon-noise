"""The footprints of a whole day: calculated once, on several processor cores, and kept on disk."""

import hashlib
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from lisnoise import anp, event, grid as grid_module, sound
from lisnoise.day import Movement
from lisnoise.grid import Grid, footprint

CACHE = Path("data/footprints.npy")
WORKERS = max(1, (os.cpu_count() or 2) * 2 // 3)  # leave some for the rest of your computer


def fingerprint(movements: list[Movement], grid: Grid) -> str:
    """A short text that changes whenever anything changes that the footprints depend on."""
    seen = hashlib.sha256()
    for module in (anp, event, grid_module, sound):  # the formulas themselves
        seen.update(Path(module.__file__).read_bytes())
    seen.update(grid.x.tobytes() + grid.y.tobytes())
    for movement in movements:
        seen.update(movement.segments.to_numpy(dtype=float).tobytes())
        seen.update(repr((movement.kind, movement.aircraft.acft_id, movement.proxy, movement.air)).encode())
    return seen.hexdigest()


def calculate(movements: list[Movement], grid: Grid, workers: int = WORKERS) -> np.ndarray:
    """SEL and LAmax of every movement at every listener: shape (2, movements, rows, columns)."""
    result = np.empty((2, len(movements), *grid.shape), dtype=np.float32)
    clean = multiprocessing.get_context("forkserver")  # how new processes are started: see the lesson
    with ProcessPoolExecutor(workers, mp_context=clean) as pool:
        for i, levels in enumerate(pool.map(partial(footprint, grid=grid), movements)):
            result[:, i] = levels
            if (i + 1) % 100 == 0:
                print(f"  {i + 1} of {len(movements)} footprints")
    return result


def load_footprints(movements: list[Movement], grid: Grid, cache: Path = CACHE,
                    workers: int = WORKERS) -> np.ndarray:
    """The same as `calculate`, but from the disk if nothing has changed since the last time."""
    label = cache.with_suffix(".sha256")
    current = fingerprint(movements, grid)
    if cache.exists() and label.exists() and label.read_text() == current:
        return np.load(cache, mmap_mode="r")
    print(f"calculating {len(movements)} footprints with {workers} processes...")
    start = time.perf_counter()
    result = calculate(movements, grid, workers)
    label.unlink(missing_ok=True)  # if we're interrupted while writing, there's no label: calculate again
    np.save(cache, result)
    label.write_text(current)
    print(f"  done in {time.perf_counter() - start:.0f} s, {cache.stat().st_size / 1e6:.0f} MB in {cache}")
    return result
