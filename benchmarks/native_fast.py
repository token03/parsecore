"""Compare native-mode fast difficulty with the reference calculator."""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path
from time import perf_counter

from parsecore.Beatmap.beatmap import Beatmap
from parsecore.Performance.api import Beatmap as PreparedBeatmap
from parsecore.Performance.api import Difficulty
from parsecore.Performance.data.mode import GameMode
from parsecore.Performance.rulesets.osu.fast import FastDifficulty
from parsecore.Performance.rulesets.osu.fast_native import native_mode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    args = parser.parse_args()
    reference = Difficulty().mods(0)
    fast = FastDifficulty().mods(0)

    for manifest in args.manifests:
        paths = [Path(line) for line in manifest.read_text().splitlines() if line.strip()]
        if not paths:
            continue
        first = paths[0].read_bytes()
        mode = native_mode(first)
        fast.calculate_bytes(first)
        reference_time = 0.0
        fast_time = 0.0
        max_error = 0.0
        for path in paths:
            data = path.read_bytes()
            start = perf_counter()
            expected = reference.calculate(
                PreparedBeatmap.from_user_beatmap(Beatmap.from_bytes(data))
            )
            reference_time += perf_counter() - start
            start = perf_counter()
            actual = fast.calculate_bytes(data)
            fast_time += perf_counter() - start
            if mode != GameMode.OSU:
                for field in fields(expected):
                    lhs = getattr(expected, field.name)
                    rhs = getattr(actual, field.name)
                    if isinstance(lhs, (int, float)):
                        max_error = max(max_error, abs(lhs - rhs))
        parity = f"max attribute error {max_error:.2g}" if mode != GameMode.OSU else "standard parity not assessed"
        print(
            f"{manifest}: {len(paths)} maps, {reference_time / fast_time:.2f}x "
            f"({reference_time:.3f}s / {fast_time:.3f}s), {parity}"
        )


if __name__ == "__main__":
    main()
