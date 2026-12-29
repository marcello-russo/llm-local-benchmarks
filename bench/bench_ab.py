#!/usr/bin/env python3
"""Run a counterbalanced A/B benchmark: production -cmoe vs CPU-only fallback.

The harness alternates configuration order between cycles (AB/BA/AB...) so the
shared host's load drift does not systematically favour one configuration.
Each launcher invocation starts one temporary container, performs a cold run
plus ``--runs - 1`` warm runs, and is stopped before the other configuration
starts (single-local-model policy).

Usage:
  bench/bench_ab.py --cycles 3 --runs 2 --log-dir /tmp/ab-clean

The command refuses to run while the production ``ai-coder`` container is
active (see bench/lib_safety.sh). Use --dry-run to print the planned schedule.
Raw outputs and summary artifacts are written under --log-dir; the harness does
not run in CI and needs a quiet window on the target machine.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import raw_logs  # noqa: E402

CONFIGS = {
    "cmoe": {
        "script": "bench/bench_cuda_gpu.sh",
        "label": "CUDA -ngl 99 -cmoe (production flags)",
        "flags": ["-ngl", "99", "-cmoe", "-ub", "1024", "-cram", "2048"],
    },
    "cpu": {
        "script": "bench/bench_ik_cpu.sh",
        "label": "ik_llama.cpp CPU-only fallback (production flags)",
        "flags": ["-ub", "1024", "-cram", "2048"],
    },
}


def plan_order(cycles: int) -> list[tuple[int, list[str]]]:
    if cycles < 2:
        raise ValueError("at least 2 cycles are required for counterbalancing")
    schedule = []
    for cycle in range(1, cycles + 1):
        order = ["cmoe", "cpu"] if cycle % 2 == 1 else ["cpu", "cmoe"]
        schedule.append((cycle, order))
    return schedule


def invocation_env(args: argparse.Namespace, config: str, cycle: int, log_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "BENCH_LOG_DIR": str(log_path.parent),
            "BENCH_RUNS": str(args.runs),
            "BENCH_CONTAINER": f"ab-{config}-c{cycle}-{os.getpid()}",
            "BENCH_PORT": str(args.port),
        }
    )
    return env


def build_command(config: str, cycle: int) -> list[str]:
    spec = CONFIGS[config]
    return ["bash", str(ROOT / spec["script"]), f"ab-{config}-c{cycle}", *spec["flags"]]


def parse_measurements(path: Path) -> list[dict[str, float]]:
    parsed = raw_logs.parse_log(path)
    result = []
    for measurement in parsed.measurements:
        values = dict(measurement.metrics)
        load = measurement.values.get("load_avg_1m")
        values["load"] = float(load) if load is not None else None  # type: ignore[assignment]
        result.append(values)
    return result


def summarize(
    per_run: dict[str, dict[int, list[dict[str, float]]]],
) -> dict[str, object]:
    """Summarize warm runs per configuration and paired cycle deltas."""
    configs: dict[str, object] = {}
    for config in ("cmoe", "cpu"):
        warm = []
        for cycle_runs in per_run.get(config, {}).values():
            # First run is cold (model/page-cache); use only the warm remainder.
            warm.extend(cycle_runs[1:])
        if not warm:
            continue
        pp = [run["pp_tps"] for run in warm]
        tg = [run["tg_tps"] for run in warm]
        loads = [run["load"] for run in warm if run.get("load") is not None]
        configs[config] = {
            "n_warm": len(warm),
            "pp_med": round(statistics.median(pp), 2),
            "tg_med": round(statistics.median(tg), 2),
            "tg_min": round(min(tg), 2),
            "tg_max": round(max(tg), 2),
            "load_med": round(statistics.median(loads), 2) if loads else None,
        }

    paired = []
    cycles = sorted(
        set(per_run.get("cmoe", {})) & set(per_run.get("cpu", {}))
    )
    for cycle in cycles:
        cmoe_warm = per_run["cmoe"][cycle][1:]
        cpu_warm = per_run["cpu"][cycle][1:]
        if not cmoe_warm or not cpu_warm:
            continue
        cmoe_tg = statistics.median(run["tg_tps"] for run in cmoe_warm)
        cpu_tg = statistics.median(run["tg_tps"] for run in cpu_warm)
        cmoe_pp = statistics.median(run["pp_tps"] for run in cmoe_warm)
        cpu_pp = statistics.median(run["pp_tps"] for run in cpu_warm)
        paired.append(
            {
                "cycle": cycle,
                "cg_tg_delta": round(cmoe_tg - cpu_tg, 2),
                "tg_ratio": round(cmoe_tg / cpu_tg, 3) if cpu_tg else None,
                "pp_delta": round(cmoe_pp - cpu_pp, 2),
            }
        )

    summary: dict[str, object] = {"configs": configs, "paired": paired}
    if paired:
        summary["paired_tg_delta_median"] = round(
            statistics.median(item["cg_tg_delta"] for item in paired), 2
        )
        summary["paired_tg_delta_min"] = round(
            min(item["cg_tg_delta"] for item in paired), 2
        )
        summary["paired_tg_delta_max"] = round(
            max(item["cg_tg_delta"] for item in paired), 2
        )
    return summary


def format_markdown(summary: dict[str, object]) -> str:
    lines = [
        "# Counterbalanced A/B: CUDA -cmoe vs CPU-only ik",
        "",
        "Generated by `bench/bench_ab.py` from alternating AB/BA cycles.",
        "Only warm runs (run 2 onward) are included; the cold first run is kept in raw logs.",
        "",
        "| Config | Warm runs | Prefill median (t/s) | Decode median (t/s) | Decode min–max (t/s) | Load median |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    configs = summary.get("configs", {})
    assert isinstance(configs, dict)
    for config in ("cmoe", "cpu"):
        if config not in configs:
            continue
        item = configs[config]
        load = "n/a" if item["load_med"] is None else f"{item['load_med']:.2f}"
        lines.append(
            f"| {CONFIGS[config]['label']} | {item['n_warm']} | {item['pp_med']:.2f} | "
            f"{item['tg_med']:.2f} | {item['tg_min']:.2f}–{item['tg_max']:.2f} | {load} |"
        )
    paired = summary.get("paired", [])
    assert isinstance(paired, list)
    if paired:
        lines.extend(
            [
                "",
                "## Paired cycle deltas (cmoe − cpu, median of warm runs per cycle)",
                "",
                "| Cycle | Decode delta (t/s) | Decode ratio | Prefill delta (t/s) |",
                "|---:|---:|---:|---:|",
            ]
        )
        for item in paired:
            ratio = "n/a" if item["tg_ratio"] is None else f"{item['tg_ratio']:.3f}x"
            lines.append(
                f"| {item['cycle']} | {item['cg_tg_delta']:+.2f} | {ratio} | "
                f"{item['pp_delta']:+.2f} |"
            )
        lines.extend(
            [
                "",
                f"Paired decode delta median: **{summary['paired_tg_delta_median']:+.2f} t/s** "
                f"(range {summary['paired_tg_delta_min']:+.2f} to {summary['paired_tg_delta_max']:+.2f}).",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def write_summary_artifacts(
    log_dir: Path, prefix: str, summary: dict[str, object], raw_logs_paths: Iterable[Path]
) -> tuple[Path, Path]:
    md_path = log_dir / f"{prefix}-summary.md"
    json_path = log_dir / f"{prefix}-summary.json"
    payload = dict(summary)
    raw_paths: list[str] = []
    for path in raw_logs_paths:
        try:
            raw_paths.append(str(path.relative_to(log_dir)))
        except ValueError:
            raw_paths.append(str(path))
    payload["raw_logs"] = raw_paths
    md_path.write_text(format_markdown(summary), encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return md_path, json_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=3, help="AB/BA cycles (default: 3)")
    parser.add_argument("--runs", type=int, default=2, help="runs per invocation; run 1 is cold (default: 2)")
    parser.add_argument("--port", type=int, default=18081, help="benchmark port (default: 18081)")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "results" / "raw")
    parser.add_argument("--prefix", default=None, help="artifact prefix (default: timestamped)")
    parser.add_argument("--timeout", type=float, default=900.0, help="timeout per launcher invocation in seconds")
    parser.add_argument("--dry-run", action="store_true", help="print schedule without running containers")
    args = parser.parse_args(argv)

    if args.runs < 2:
        parser.error("--runs must be >= 2 (run 1 is cold and is discarded from warm statistics)")
    try:
        schedule = plan_order(args.cycles)
    except ValueError as exc:
        parser.error(str(exc))

    prefix = args.prefix or f"ab-clean-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    if args.dry_run:
        for cycle, order in schedule:
            for config in order:
                cmd = build_command(config, cycle)
                print(
                    f"BENCH_RUNS={args.runs} BENCH_LOG_DIR={args.log_dir} "
                    f"BENCH_PORT={args.port} BENCH_CONTAINER=ab-{config}-c{cycle}-<pid> "
                    + " ".join(cmd)
                )
        print(f"dry-run: {len(schedule)} cycles, {len(schedule) * 2} invocations; prefix={prefix}")
        return 0

    args.log_dir.mkdir(parents=True, exist_ok=True)
    raw_paths: list[Path] = []
    per_run: dict[str, dict[int, list[dict[str, float]]]] = {"cmoe": {}, "cpu": {}}
    for cycle, order in schedule:
        for config in order:
            raw_path = args.log_dir / f"{prefix}-{config}-c{cycle}.log"
            stderr_path = args.log_dir / f"{prefix}-{config}-c{cycle}.stderr.log"
            cmd = build_command(config, cycle)
            env = invocation_env(args, config, cycle, raw_path)
            print(f"cycle {cycle}: running {config} -> {raw_path}", file=sys.stderr)
            try:
                completed = subprocess.run(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=args.timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                print(f"cycle {cycle}: {config} timed out after {args.timeout}s", file=sys.stderr)
                return 1
            raw_path.write_text(completed.stdout, encoding="utf-8")
            stderr_path.write_text(completed.stderr, encoding="utf-8")
            raw_paths.append(raw_path)
            if completed.returncode != 0:
                print(
                    f"cycle {cycle}: {config} launcher failed (exit {completed.returncode}); "
                    f"see {stderr_path}",
                    file=sys.stderr,
                )
                return completed.returncode or 1
            measurements = parse_measurements(raw_path)
            if len(measurements) < args.runs:
                print(
                    f"cycle {cycle}: {config} produced {len(measurements)} measurements, "
                    f"expected at least {args.runs}; see {raw_path}",
                    file=sys.stderr,
                )
                return 1
            per_run[config][cycle] = measurements

    summary = summarize(per_run)
    md_path, json_path = write_summary_artifacts(args.log_dir, prefix, summary, raw_paths)
    print(format_markdown(summary))
    print(f"raw logs and summary written under {args.log_dir} ({md_path.name}, {json_path.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
