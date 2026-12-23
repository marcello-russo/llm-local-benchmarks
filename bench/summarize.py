#!/usr/bin/env python3
"""Summarize results/benchmarks.csv by experiment/config (median/min/max/n)."""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "results" / "benchmarks.csv"


def summarize(path: Path) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row["pp_tps"] or not row["tg_tps"]:
                continue
            key = (row["experiment"], row["config"])
            groups[key].append((float(row["pp_tps"]), float(row["tg_tps"])))
    summary = []
    for (experiment, config), values in sorted(groups.items()):
        pp = [value[0] for value in values]
        tg = [value[1] for value in values]
        summary.append(
            {
                "experiment": experiment,
                "config": config,
                "n": len(values),
                "pp_med": statistics.median(pp),
                "tg_med": statistics.median(tg),
                "tg_min": min(tg),
                "tg_max": max(tg),
            }
        )
    return summary


def format_table(summary: list[dict[str, object]]) -> str:
    lines = [
        f"{'experiment':<24} {'config':<22} {'n':>3} {'pp_med':>8} "
        f"{'tg_med':>8} {'tg_min':>8} {'tg_max':>8}"
    ]
    for item in summary:
        lines.append(
            f"{item['experiment']:<24} {item['config']:<22} {item['n']:>3} "
            f"{item['pp_med']:>8.2f} {item['tg_med']:>8.2f} "
            f"{item['tg_min']:>8.2f} {item['tg_max']:>8.2f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args(argv)
    print(format_table(summarize(args.path)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
