#!/usr/bin/env python3
"""Summarize results/benchmarks.csv by experiment/config (median/min/max/n)."""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "benchmarks.csv"
    groups = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row["pp_tps"] or not row["tg_tps"]:
                continue
            key = (row["experiment"], row["config"])
            groups[key].append((float(row["pp_tps"]), float(row["tg_tps"])))

    print(f"{'experiment':<24} {'config':<22} {'n':>3} {'pp_med':>8} {'tg_med':>8} {'tg_min':>8} {'tg_max':>8}")
    for (experiment, config), values in sorted(groups.items()):
        pp = [v[0] for v in values]
        tg = [v[1] for v in values]
        print(
            f"{experiment:<24} {config:<22} {len(values):>3} "
            f"{statistics.median(pp):>8.2f} {statistics.median(tg):>8.2f} "
            f"{min(tg):>8.2f} {max(tg):>8.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
