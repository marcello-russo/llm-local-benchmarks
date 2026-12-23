#!/usr/bin/env python3
"""Parse benchmark raw logs and verify CSV provenance row by row.

The parser understands the log formats produced by the benchmark launchers and
one-off server sessions in ``results/raw``:

* lines containing a JSON object with the measured request timings;
* optional run metadata in the line prefix (``run1 load=... mem=... vram=[...]``);
* context lines such as ``load mem=... vram=[...]`` before a run;
* continuation lines ``temp=+70.0°C freq_MHz=3300``;
* ``START_FAIL`` logs for configurations that could not start.

Run directly to verify the committed CSV datasets, or import ``verify_rows``
from the repository validator and tests.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CORE_FIELDS = ("wall_s", "pp_tps", "prompt_n", "gen_n", "tg_tps")
CONTEXT_FIELDS = (
    "load_avg_1m",
    "mem_gib",
    "mem_total_gib",
    "vram_mib",
    "temp_c",
    "freq_mhz",
)
FLOAT_FIELDS = {"load_avg_1m", "mem_gib", "mem_total_gib", "temp_c", "pp_tps", "tg_tps", "wall_s"}

_LOAD_RE = re.compile(r"\bload=([0-9]+(?:\.[0-9]+)?)")
_MEM_RE = re.compile(r"\bmem=([0-9]+(?:\.[0-9]+)?)GiB/([0-9]+(?:\.[0-9]+)?)GiB")
_VRAM_RE = re.compile(r"\bvram=\[([0-9]+) MiB(?:,\s*[0-9.]+ %,\s*([0-9]+),)?")
_TEMP_RE = re.compile(r"^\s*temp=\+?([0-9]+(?:\.[0-9]+)?)°C\s+freq_MHz=([0-9]+)\s*$")
_CONTEXT_RE = re.compile(
    r"^\s*load\s+mem=([0-9]+(?:\.[0-9]+)?)GiB/([0-9]+(?:\.[0-9]+)?)GiB"
    r"\s+vram=\[([0-9]+) MiB(?:,\s*[0-9.]+ %,\s*([0-9]+),)?"
)


@dataclass
class Measurement:
    line_no: int
    label: str
    values: dict[str, float | int | None] = field(default_factory=dict)
    metrics: dict[str, float | int] = field(default_factory=dict)


@dataclass
class ParsedLog:
    path: Path
    measurements: list[Measurement] = field(default_factory=list)
    start_fail: bool = False
    text: str = ""


def _to_int_if_integral(value: float) -> int | float:
    return int(value) if float(value).is_integer() else value


def _parse_number(raw: str) -> float:
    return float(raw)


def _context_from_prefix(prefix: str) -> dict[str, float | int | None]:
    values: dict[str, float | int | None] = {}
    match = _LOAD_RE.search(prefix)
    if match:
        values["load_avg_1m"] = _parse_number(match.group(1))
    match = _MEM_RE.search(prefix)
    if match:
        values["mem_gib"] = _parse_number(match.group(1))
        values["mem_total_gib"] = _parse_number(match.group(2))
    match = _VRAM_RE.search(prefix)
    if match:
        values["vram_mib"] = int(match.group(1))
        if match.group(2) is not None:
            values["temp_c"] = _parse_number(match.group(2))
    return values


def parse_log(path: Path) -> ParsedLog:
    text = path.read_text(encoding="utf-8")
    parsed = ParsedLog(path=path, text=text, start_fail="START_FAIL" in text)
    context: dict[str, float | int | None] = {}
    last_measurement: Measurement | None = None

    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue

        temp_match = _TEMP_RE.match(line)
        if temp_match and last_measurement is not None:
            last_measurement.values["temp_c"] = _parse_number(temp_match.group(1))
            last_measurement.values["freq_mhz"] = int(temp_match.group(2))
            continue

        brace = line.find("{")
        if brace < 0:
            context_values = _context_from_prefix(line)
            if "mem_gib" in context_values:
                context = {
                    key: value
                    for key, value in context_values.items()
                    if key in ("mem_gib", "mem_total_gib", "vram_mib", "temp_c")
                }
            continue
        try:
            payload = json.loads(line[brace:])
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        required = ("wall", "prompt_n", "pp_tps", "gen_n", "tg_tps")
        if not all(key in payload for key in required):
            continue

        prefix = line[:brace]
        values: dict[str, float | int | None] = dict(context)
        prefix_values = _context_from_prefix(prefix)
        values.update(prefix_values)
        # A measurement line with its own memory/VRAM must not inherit stale context.
        if "mem_gib" in prefix_values:
            context = {}
        if payload.get("load") is not None:
            values["load_avg_1m"] = _parse_number(str(payload["load"]))

        label = ""
        if prefix.strip():
            label = prefix.strip().split()[0]
        measurement = Measurement(
            line_no=line_no,
            label=label,
            values=values,
            metrics={
                "wall_s": float(payload["wall"]),
                "pp_tps": float(payload["pp_tps"]),
                "prompt_n": int(payload["prompt_n"]),
                "gen_n": int(payload["gen_n"]),
                "tg_tps": float(payload["tg_tps"]),
            },
        )
        parsed.measurements.append(measurement)
        last_measurement = measurement
    return parsed


def _values_match(field_name: str, csv_raw: str, log_value: float | int | None) -> bool:
    if log_value is None:
        return False
    try:
        csv_value = float(csv_raw)
    except ValueError:
        return False
    if field_name in ("prompt_n", "gen_n", "vram_mib", "freq_mhz"):
        return float(int(round(csv_value))) == float(int(round(float(log_value))))
    tolerance = 1e-6
    return math.isfinite(csv_value) and abs(csv_value - float(log_value)) <= tolerance


def load_exceptions(root: Path = ROOT) -> tuple[dict[str, dict[str, str]], list[str]]:
    path = root / "results" / "raw" / "provenance-exceptions.json"
    errors: list[str] = []
    if not path.is_file():
        return {}, []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {}, [f"results/raw/provenance-exceptions.json: invalid JSON ({exc})"]
    if not isinstance(data, dict):
        return {}, ["results/raw/provenance-exceptions.json: expected an object"]
    exceptions: dict[str, dict[str, str]] = {}
    for raw_log, fields in data.items():
        if not isinstance(fields, dict):
            errors.append(
                f"results/raw/provenance-exceptions.json: {raw_log!r} must map to an object"
            )
            continue
        clean_fields: dict[str, str] = {}
        for field_name, reason in fields.items():
            if field_name not in CONTEXT_FIELDS:
                errors.append(
                    f"results/raw/provenance-exceptions.json: unknown field {field_name!r}"
                )
                continue
            if not isinstance(reason, str) or not reason.strip():
                errors.append(
                    f"results/raw/provenance-exceptions.json: empty reason for {raw_log}/{field_name}"
                )
                continue
            clean_fields[field_name] = reason.strip()
        exceptions[raw_log] = clean_fields
    return exceptions, errors


def verify_rows(
    rows: list[dict[str, str]], root: Path = ROOT
) -> tuple[dict[str, int], list[str]]:
    """Verify every CSV row against its referenced raw log.

    Measurement rows must match exactly one JSON measurement in the referenced
    log (all five timing fields plus any non-blank context fields logged with
    it). Every JSON measurement in a referenced log must be used by a row.
    ``START_FAIL`` rows must point to a log recording a startup failure.

    Context columns missing from a historical log are accepted only when listed
    in ``results/raw/provenance-exceptions.json`` (or when ``vram_mib`` is 0 for
    CPU-only runs). This keeps supplementary historical observations explicit.
    """
    root = root.resolve()
    errors: list[str] = []
    exceptions, exception_errors = load_exceptions(root)
    errors.extend(exception_errors)
    used_exceptions: set[tuple[str, str]] = set()
    parsed_cache: dict[str, ParsedLog] = {}
    used: dict[tuple[str, int], bool] = {}
    verified_measurements = 0
    verified_failures = 0
    verified_context_fields = 0
    supplemented_context_fields = 0
    referenced_logs: set[str] = set()

    def parsed_for(raw_log: str) -> ParsedLog | None:
        if raw_log in parsed_cache:
            return parsed_cache[raw_log]
        path = (root / raw_log).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            return None
        if not path.is_file():
            return None
        parsed = parse_log(path)
        parsed_cache[raw_log] = parsed
        return parsed

    for line_no, row in enumerate(rows, start=2):
        raw_log = (row.get("raw_log") or "").strip()
        label = f"results/benchmarks.csv:{line_no} ({raw_log or 'missing raw_log'})"
        if not raw_log:
            continue
        referenced_logs.add(raw_log)
        parsed = parsed_for(raw_log)
        if parsed is None:
            continue
        is_failure = (row.get("notes") or "").strip().startswith("START_FAIL")
        if is_failure:
            if not parsed.start_fail:
                errors.append(f"{label}: CSV says START_FAIL but log has no START_FAIL marker")
            else:
                verified_failures += 1
            continue

        match_index: int | None = None
        mismatch_reasons: list[str] = []
        for index, measurement in enumerate(parsed.measurements):
            if used.get((raw_log, index)):
                continue
            core_ok = all(
                (row.get(field) or "").strip()
                and _values_match(field, row[field], measurement.metrics[field])
                for field in CORE_FIELDS
            )
            if not core_ok:
                continue
            context_ok = True
            pending_supplemented: list[str] = []
            for field_name in CONTEXT_FIELDS:
                csv_raw = (row.get(field_name) or "").strip()
                if not csv_raw:
                    continue
                log_value = measurement.values.get(field_name)
                if log_value is None:
                    is_cpu_zero = (
                        field_name == "vram_mib"
                        and float(csv_raw) == 0.0
                    )
                    if is_cpu_zero:
                        pending_supplemented.append(field_name)
                        continue
                    if field_name in exceptions.get(raw_log, {}):
                        used_exceptions.add((raw_log, field_name))
                        pending_supplemented.append(field_name)
                        continue
                    context_ok = False
                    mismatch_reasons.append(
                        f"{field_name}: csv={csv_raw!r} but not present in log (line {measurement.line_no})"
                    )
                    break
                if not _values_match(field_name, csv_raw, log_value):
                    context_ok = False
                    mismatch_reasons.append(
                        f"{field_name}: csv={csv_raw!r} log={log_value!r} (line {measurement.line_no})"
                    )
                    break
                if csv_raw:
                    pending_supplemented.append(field_name)
            if context_ok:
                match_index = index
                verified_context_fields += sum(
                    1
                    for field_name in CONTEXT_FIELDS
                    if (row.get(field_name) or "").strip()
                    and measurement.values.get(field_name) is not None
                )
                # Count fields accepted as CPU-zero or via explicit exception.
                supplemented_context_fields += sum(
                    1
                    for field_name in pending_supplemented
                    if measurement.values.get(field_name) is None
                )
                break

        if match_index is None:
            detail = "; ".join(mismatch_reasons[:3])
            reason = f": {detail}" if detail else " (no matching JSON measurement)"
            errors.append(f"{label}: no matching raw-log measurement{reason}")
            continue
        used[(raw_log, match_index)] = True
        verified_measurements += 1

    for raw_log, parsed in parsed_cache.items():
        if raw_log not in referenced_logs:
            continue
        for index, measurement in enumerate(parsed.measurements):
            if not used.get((raw_log, index)):
                errors.append(
                    f"{raw_log}:{measurement.line_no}: measurement not represented in benchmarks.csv"
                )

    for raw_log, fields in exceptions.items():
        for field_name in fields:
            if (raw_log, field_name) not in used_exceptions:
                errors.append(
                    "results/raw/provenance-exceptions.json: unused exception "
                    f"{raw_log}/{field_name}"
                )

    stats = {
        "logs_referenced": len(referenced_logs),
        "measurements_verified": verified_measurements,
        "start_failures_verified": verified_failures,
        "context_fields_verified": verified_context_fields,
        "context_fields_supplemented": supplemented_context_fields,
    }
    return stats, errors


def load_csv(path: Path = ROOT / "results" / "benchmarks.csv") -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=ROOT / "results" / "benchmarks.csv")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    rows = load_csv(args.path)
    stats, errors = verify_rows(rows, args.root)
    if errors:
        print(f"raw-log provenance failed ({len(errors)} error(s)):", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print(
        "raw-log provenance OK: "
        f"{stats['measurements_verified']} measurements and "
        f"{stats['start_failures_verified']} startup failures verified "
        f"against {stats['logs_referenced']} logs "
        f"({stats['context_fields_verified']} context fields matched; "
        f"{stats['context_fields_supplemented']} declared supplements/CPU-zero)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
