from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from lisnoise.reference import (
    all_cases,
    compare_grid,
    compare_receptors,
    compare_segments,
    reference_segments,
    rms,
)

AIM_DB = 0.01  # Volume 3, §4.3: what the RMS difference should be reduced to


def main() -> None:
    cases = all_cases()
    at_receptors = {case: compare_receptors(case) for case in cases}
    on_grid = {case: compare_grid(case) for case in cases}

    # 1. Every case, at the receptors and on the grid.
    print("            receptors (table B-1)    grid (table B-3)")
    print("case    segm.   n  largest diff.      n     RMS  largest diff.")
    for case in cases:
        points, grid = at_receptors[case], on_grid[case]
        d_points, d_grid = points["ours"] - points["reference"], grid["ours"] - grid["reference"]
        print(f"{case} {len(reference_segments(case)):6d} {len(points):3d} {d_points.abs().max():14.4f} "
              f"{len(grid):6d} {rms(d_grid):7.4f} {d_grid.abs().max():14.4f}  "
              f"{'ok' if rms(d_grid) <= AIM_DB else 'NOT OK'}")
    points = pd.concat(at_receptors)
    grid = pd.concat(on_grid)
    differences = points["ours"] - points["reference"]
    d_grid = grid["ours"] - grid["reference"]
    same = (points["ours"].round(2) == points["reference"]).sum()
    print(f"all {len(points)} receptors: mean {differences.abs().mean():.4f} dB, "
          f"largest {differences.abs().max():.4f} dB; {same} the same when rounded to 0.01 dB")
    print(f"all {len(grid)} grid points: RMS {rms(d_grid):.4f} dB, largest {d_grid.abs().max():.4f} dB")

    # 2. Every term of every segment.
    segments = pd.concat({(case, receptor): compare_segments(case, receptor)
                          for case in cases for receptor in at_receptors[case].index})
    print(f"\nall {len(segments)} segments (table B-2), largest difference of each term:")
    for term, difference in segments.abs().max().items():
        unit = {"distance": "m", "power": "lb or %", "elevation": "°"}.get(term, "dB")
        where = segments[term].abs().idxmax()
        print(f"  {term:13s} {difference:8.4f} {unit:7s}  ({where[0]}, {where[1]}, segment {where[2] + 1})")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    ax_points, ax_grid, ax_map = axes
    for i, case in enumerate(cases):
        d = at_receptors[case]["ours"] - at_receptors[case]["reference"]
        ax_points.plot([i] * len(d), d * 1000, "o", ms=5, alpha=0.6, color="tab:blue")
    ax_points.set_xticks(range(len(cases)), cases, rotation=60)
    ax_points.set_ylim(-12, 12)
    ax_points.axhspan(-5, 5, color="lightgrey", zorder=0, label="invisible after rounding to 0.01 dB")
    ax_points.set_ylabel("Ours minus the reference [thousandths of a dB]")
    ax_points.set_title("SEL at the receptors")
    ax_points.legend()

    ax_grid.hist(d_grid * 1000, bins=60, color="tab:blue")
    ax_grid.set_xlabel("Ours minus the reference [thousandths of a dB]")
    ax_grid.set_ylabel("Grid points")
    ax_grid.set_title(f"SEL at {len(grid)} grid points")

    example = on_grid["JETWDC"]
    picture = ax_map.scatter(example["x"] / 1000, example["y"] / 1000, c=example["ours"], s=6, cmap="viridis")
    path = reference_segments("JETWDC")
    ax_map.plot(path["x1"] / 1000, path["y1"] / 1000, "r.-", ms=4, lw=1, label="the flight's segments")
    ax_map.set_xlim(-3, 15)
    ax_map.set_ylim(-14, 6)
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("km")
    ax_map.set_ylabel("km")
    ax_map.set_title("JETWDC: our SEL at the points of its grid")
    ax_map.legend(loc="upper right")
    fig.colorbar(picture, ax=ax_map, label="SEL [dB]", shrink=0.6)

    fig.suptitle("Our calculation against the reference cases of ECAC Doc 29, 5th edition, Volume 3 Part 1")
    fig.tight_layout()
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/11-checking-against-doc-29.png", dpi=150)
    print("Saved plots/11-checking-against-doc-29.png")
