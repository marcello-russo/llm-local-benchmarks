#!/usr/bin/env python3
"""Validate repository data, provenance references and documentation links.

Uses only the Python standard library so it can run in CI without extra
dependencies. Exits non-zero if any consistency check fails.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path
from urllib.parse import unquote

import bench_ab
import raw_logs

ROOT = Path(__file__).resolve().parent.parent

CSV_COLUMNS = [
    "date",
    "experiment",
    "config",
    "run",
    "load_avg_1m",
    "mem_gib",
    "mem_total_gib",
    "vram_mib",
    "temp_c",
    "freq_mhz",
    "prompt_n",
    "gen_n",
    "wall_s",
    "pp_tps",
    "tg_tps",
    "notes",
    "raw_log",
]
REQUIRED_TEXT_COLUMNS = ("date", "experiment", "config", "run", "raw_log")
NUMERIC_COLUMNS = (
    "load_avg_1m",
    "mem_gib",
    "mem_total_gib",
    "vram_mib",
    "temp_c",
    "freq_mhz",
    "prompt_n",
    "gen_n",
    "wall_s",
    "pp_tps",
    "tg_tps",
)
# vram_mib is allowed to be 0 for CPU-only runs.
POSITIVE_COLUMNS = (
    "mem_gib",
    "mem_total_gib",
    "prompt_n",
    "gen_n",
    "wall_s",
    "pp_tps",
    "tg_tps",
)
TIMING_COLUMNS = ("wall_s", "pp_tps", "tg_tps")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
AB_LOG_RE = re.compile(r"^(?P<prefix>.+)-(?P<config>cmoe|cpu)-c(?P<cycle>[0-9]+)\.log$")

REQUIRED_FILES = (
    "README.md",
    "README.it.md",
    "LICENSE",
    "LICENSE-DATA",
    "Makefile",
    "requirements-dev.txt",
    ".github/workflows/ci.yml",
    "docs/en/data-dictionary.md",
    "docs/it/data-dictionary.md",
    "docs/en/hardware.md",
    "docs/it/hardware.md",
    "docs/en/methodology.md",
    "docs/it/methodology.md",
    "docs/en/results.md",
    "docs/it/results.md",
    "docs/en/limitations.md",
    "docs/it/limitations.md",
    "docs/en/agent-integration.md",
    "docs/it/agent-integration.md",
    "bench/bench30.py",
    "bench/bench_cuda_gpu.sh",
    "bench/bench_ik_cpu.sh",
    "bench/fingerprint.sh",
    "bench/plot_gpu_svg.py",
    "bench/summarize.py",
    "bench/validate_repo.py",
    "configs/llm-server-coder.sh",
    "configs/locale-30b.md",
    "results/benchmarks.csv",
    "results/gpu-offload.csv",
    "results/gpu-offload.svg",
    "results/gpu-offload.it.svg",
    "results/fingerprint.txt",
    "results/raw/provenance-exceptions.json",
    "results/summary.md",
    "results/experiments.svg",
    "results/experiments.it.svg",
    "results/raw/ab-clean-20261229/ab-clean-20261229-summary.json",
    "results/raw/ab-clean-20261229/ab-clean-20261229-summary.md",
    "bench/raw_logs.py",
    "bench/lib_safety.sh",
    "bench/bench_ab.py",
    "bench/agent_eval.py",
    "bench/plot_experiments_svg.py",
    ".github/dependabot.yml",
)

PRIVATE_PATTERNS = (
    (re.compile(r"/home/[A-Za-z0-9._-]+"), "personal home path"),
    (re.compile(r"apiKey\s*[\"']?\s*[:=]", re.IGNORECASE), "API key assignment"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key block"),
)


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _strip_fenced_code(text: str) -> str:
    lines = []
    in_fence = False
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if not in_fence:
            lines.append(line)
    return "\n".join(lines)


def check_required_files(root: Path = ROOT) -> list[str]:
    errors = []
    for name in REQUIRED_FILES:
        path = root / name
        if not path.is_file():
            errors.append(f"missing required file: {name}")
        elif path.stat().st_size == 0:
            errors.append(f"required file is empty: {name}")
    return errors


def validate_csv(path: Path, root: Path = ROOT) -> tuple[list[dict[str, str]], list[str]]:
    errors: list[str] = []
    rows: list[dict[str, str]] = []
    label = _relative(path, root)
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != CSV_COLUMNS:
                errors.append(
                    f"{label}: columns differ from schema: {reader.fieldnames!r}"
                )
                return rows, errors
            for line_no, row in enumerate(reader, start=2):
                rows.append(row)
                prefix = f"{label}:{line_no}"
                for column in REQUIRED_TEXT_COLUMNS:
                    if not (row.get(column) or "").strip():
                        errors.append(f"{prefix}: empty required field {column!r}")
                date = (row.get("date") or "").strip()
                if date and not DATE_RE.match(date):
                    errors.append(f"{prefix}: invalid date {date!r}")
                raw_log = (row.get("raw_log") or "").strip()
                if raw_log:
                    if Path(raw_log).is_absolute():
                        errors.append(f"{prefix}: raw_log must be relative: {raw_log!r}")
                    else:
                        raw_path = (root / raw_log).resolve()
                        try:
                            raw_path.relative_to(root.resolve())
                        except ValueError:
                            errors.append(f"{prefix}: raw_log escapes repo: {raw_log!r}")
                        else:
                            if not raw_path.is_file():
                                errors.append(f"{prefix}: raw_log not found: {raw_log!r}")
                            elif raw_path.stat().st_size == 0:
                                errors.append(f"{prefix}: raw_log is empty: {raw_log!r}")
                for column in NUMERIC_COLUMNS:
                    value = (row.get(column) or "").strip()
                    if value == "":
                        continue
                    try:
                        number = float(value)
                    except ValueError:
                        errors.append(f"{prefix}: non-numeric {column}={value!r}")
                        continue
                    if not math.isfinite(number) or number < 0:
                        errors.append(f"{prefix}: invalid {column}={value!r}")
                    elif column in POSITIVE_COLUMNS and number <= 0:
                        errors.append(f"{prefix}: {column} must be > 0, got {value!r}")
                timing_values = [(row.get(column) or "").strip() for column in TIMING_COLUMNS]
                if any(timing_values) and not all(timing_values):
                    errors.append(f"{prefix}: partial timing fields {TIMING_COLUMNS}")
        if not rows:
            errors.append(f"{label}: no data rows")
    except FileNotFoundError:
        errors.append(f"missing required file: {label}")
    return rows, errors


def validate_gpu_subset(
    benchmark_rows: list[dict[str, str]],
    gpu_rows: list[dict[str, str]],
) -> list[str]:
    benchmark_set = {tuple(sorted(row.items())) for row in benchmark_rows}
    errors = []
    for line_no, row in enumerate(gpu_rows, start=2):
        if tuple(sorted(row.items())) not in benchmark_set:
            errors.append(
                f"results/gpu-offload.csv:{line_no}: row is not an exact subset of benchmarks.csv"
            )
    return errors


def validate_raw_logs(root: Path = ROOT) -> tuple[int, list[str]]:
    raw_dir = root / "results" / "raw"
    files = sorted(raw_dir.rglob("*.log")) if raw_dir.is_dir() else []
    errors = []
    if not files:
        errors.append("results/raw contains no .log files")
    for path in files:
        label = _relative(path, root)
        if path.stat().st_size == 0:
            errors.append(f"{label}: empty raw log")
            continue
        data = path.read_bytes()
        if b"\x00" in data:
            errors.append(f"{label}: contains NUL byte")
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"{label}: not valid UTF-8 ({exc})")
    return len(files), errors


def validate_ab_summaries(root: Path = ROOT) -> tuple[int, list[str]]:
    """Validate archived A/B summary artifacts against their raw launcher logs."""
    raw_root = root / "results" / "raw"
    summaries = sorted(raw_root.rglob("*-summary.json")) if raw_root.is_dir() else []
    errors: list[str] = []
    root_resolved = root.resolve()
    for json_path in summaries:
        before = len(errors)
        label = _relative(json_path, root)
        prefix = json_path.name[: -len("-summary.json")]
        md_path = json_path.with_name(f"{prefix}-summary.md")
        if not md_path.is_file():
            errors.append(f"{label}: missing Markdown summary {md_path.name}")
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{label}: invalid JSON ({exc})")
            continue
        if not isinstance(data, dict):
            errors.append(f"{label}: expected a JSON object")
            continue
        raw_entries = data.get("raw_logs")
        if (
            not isinstance(raw_entries, list)
            or not raw_entries
            or not all(isinstance(item, str) and item for item in raw_entries)
        ):
            errors.append(f"{label}: raw_logs must be a non-empty list of relative paths")
            continue
        per_run: dict[str, dict[int, list[dict[str, float]]]] = {"cmoe": {}, "cpu": {}}
        referenced: set[Path] = set()
        for entry in raw_entries:
            rel_path = Path(entry)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                errors.append(f"{label}: raw_logs entry must be relative: {entry!r}")
                continue
            log_path = (json_path.parent / rel_path).resolve()
            try:
                log_path.relative_to(root_resolved)
            except ValueError:
                errors.append(f"{label}: raw log escapes repository: {entry!r}")
                continue
            if not log_path.is_file():
                errors.append(f"{label}: raw log not found: {entry!r}")
                continue
            match = AB_LOG_RE.match(log_path.name)
            if match is None or match.group("prefix") != prefix:
                errors.append(
                    f"{label}: raw log name does not match prefix {prefix!r}: {entry!r}"
                )
                continue
            config = match.group("config")
            cycle = int(match.group("cycle"))
            if cycle in per_run[config]:
                errors.append(f"{label}: duplicate {config} cycle {cycle}")
                continue
            per_run[config][cycle] = bench_ab.parse_measurements(log_path)
            referenced.add(log_path)
        expected_logs = {
            path.resolve()
            for path in json_path.parent.glob(f"{prefix}-*.log")
            if (match := AB_LOG_RE.match(path.name)) and match.group("prefix") == prefix
        }
        for path in sorted(expected_logs - referenced):
            errors.append(f"{label}: unreferenced A/B raw log {path.name!r}")
        if errors[before:]:
            continue
        cmoe_cycles = set(per_run["cmoe"])
        cpu_cycles = set(per_run["cpu"])
        if cmoe_cycles != cpu_cycles:
            errors.append(
                f"{label}: cmoe cycles {sorted(cmoe_cycles)} != cpu cycles {sorted(cpu_cycles)}"
            )
            continue
        if len(cmoe_cycles) < 2:
            errors.append(f"{label}: at least two paired cycles are required")
            continue
        if any(len(runs) < 2 for runs in per_run["cmoe"].values()) or any(
            len(runs) < 2 for runs in per_run["cpu"].values()
        ):
            errors.append(f"{label}: each invocation must contain a cold and a warm run")
            continue
        recomputed = bench_ab.summarize(per_run)
        expected_keys = set(recomputed) | {"raw_logs"}
        if set(data) != expected_keys:
            errors.append(
                f"{label}: unexpected JSON keys {sorted(set(data) ^ expected_keys)}"
            )
        for key, value in recomputed.items():
            if data.get(key) != value:
                errors.append(f"{label}: {key} does not match raw logs")
        if md_path.is_file():
            if md_path.read_text(encoding="utf-8") != bench_ab.format_markdown(recomputed):
                errors.append(f"{label}: Markdown summary does not match raw logs")
    return len(summaries), errors


def validate_markdown_links(root: Path = ROOT) -> tuple[int, int, list[str]]:
    md_files = sorted(
        path
        for path in root.rglob("*.md")
        if ".git" not in path.parts and ".venv" not in path.parts
    )
    errors = []
    total_links = 0
    for md_file in md_files:
        label = _relative(md_file, root)
        text = _strip_fenced_code(md_file.read_text(encoding="utf-8"))
        for match in LINK_RE.finditer(text):
            target = match.group(1).strip()
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1].strip()
            if not target or target.startswith("#"):
                continue
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                continue
            target_path = unquote(target.split("#", 1)[0].split("?", 1)[0])
            if not target_path:
                continue
            total_links += 1
            if target_path.startswith("/"):
                errors.append(f"{label}: absolute local link not allowed: {target}")
                continue
            resolved = (md_file.parent / target_path).resolve()
            if not resolved.exists():
                errors.append(f"{label}: broken local link: {target}")
    return len(md_files), total_links, errors


def validate_language_parity(root: Path = ROOT) -> list[str]:
    errors = []
    en_dir = root / "docs" / "en"
    it_dir = root / "docs" / "it"
    en_files = {p.name for p in en_dir.glob("*.md")}
    it_files = {p.name for p in it_dir.glob("*.md")}
    if en_files != it_files:
        errors.append(
            "docs/en and docs/it mismatch: "
            f"only EN={sorted(en_files - it_files)}, only IT={sorted(it_files - en_files)}"
        )
    for name in ("README.md", "README.it.md"):
        if not (root / name).is_file():
            errors.append(f"missing bilingual README file: {name}")
    return errors


def validate_public_text(root: Path = ROOT) -> list[str]:
    """Scan every versioned text file for private paths or credential patterns."""
    excluded_parts = {".git", "__pycache__", ".venv"}
    targets = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in excluded_parts for part in path.parts):
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        targets.append(path)
    errors = []
    for path in targets:
        label = _relative(path, root)
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # binary asset; repository currently contains only text
        for pattern, description in PRIVATE_PATTERNS:
            if pattern.search(text):
                errors.append(f"{label}: public file contains {description}")
    return errors


def validate_repo(root: Path = ROOT) -> tuple[dict[str, int], list[str]]:
    root = root.resolve()
    errors = check_required_files(root)
    benchmark_rows, csv_errors = validate_csv(
        root / "results" / "benchmarks.csv", root
    )
    gpu_rows, gpu_errors = validate_csv(root / "results" / "gpu-offload.csv", root)
    errors += csv_errors + gpu_errors
    errors += validate_gpu_subset(benchmark_rows, gpu_rows)
    raw_count, raw_errors = validate_raw_logs(root)
    errors += raw_errors
    ab_count, ab_errors = validate_ab_summaries(root)
    errors += ab_errors
    provenance_stats, provenance_errors = raw_logs.verify_rows(benchmark_rows, root)
    errors += provenance_errors
    md_count, link_count, link_errors = validate_markdown_links(root)
    errors += link_errors
    errors += validate_language_parity(root)
    errors += validate_public_text(root)
    stats = {
        "benchmark_rows": len(benchmark_rows),
        "gpu_rows": len(gpu_rows),
        "raw_logs": raw_count,
        "ab_summaries": ab_count,
        "raw_references": len(
            {
                row.get("raw_log", "")
                for row in benchmark_rows + gpu_rows
                if row.get("raw_log")
            }
        ),
        "markdown_files": md_count,
        "local_links": link_count,
        "measurements_verified": provenance_stats["measurements_verified"],
        "start_failures_verified": provenance_stats["start_failures_verified"],
        "context_fields_verified": provenance_stats["context_fields_verified"],
        "context_fields_supplemented": provenance_stats["context_fields_supplemented"],
    }
    return stats, errors


def main() -> int:
    stats, errors = validate_repo(ROOT)
    if errors:
        print(f"repository validation failed ({len(errors)} error(s)):", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    ab_label = "summary" if stats["ab_summaries"] == 1 else "summaries"
    print(
        "repository validation OK: "
        f"{stats['benchmark_rows']} benchmark rows, {stats['gpu_rows']} GPU rows, "
        f"{stats['measurements_verified']} measurements + "
        f"{stats['start_failures_verified']} startup failures verified against "
        f"{stats['raw_logs']} raw logs, "
        f"{stats['ab_summaries']} A/B {ab_label} verified, "
        f"{stats['context_fields_verified']} logged context fields matched, "
        f"{stats['context_fields_supplemented']} declared supplements/CPU-zero, "
        f"{stats['local_links']} local links in {stats['markdown_files']} Markdown files"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
