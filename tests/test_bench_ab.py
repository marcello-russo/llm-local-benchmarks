from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import bench_ab  # noqa: E402


class BenchABTests(unittest.TestCase):
    def test_plan_alternates_order_each_cycle(self) -> None:
        schedule = bench_ab.plan_order(3)
        self.assertEqual(
            schedule,
            [
                (1, ["cmoe", "cpu"]),
                (2, ["cpu", "cmoe"]),
                (3, ["cmoe", "cpu"]),
            ],
        )
        with self.assertRaises(ValueError):
            bench_ab.plan_order(1)

    def test_parse_and_summarize_warm_runs(self) -> None:
        lines = [
            "=== ab-cmoe-c1 (-ngl 99 -cmoe)",
            'run1 load=2.0 {"wall": 80.0, "prompt_n": 917, "pp_tps": 10.0, "gen_n": 64, "tg_tps": 2.0}',
            'run2 load=2.5 {"wall": 12.0, "prompt_n": 917, "pp_tps": 130.0, "gen_n": 64, "tg_tps": 10.0}',
            'run3 load=2.7 {"wall": 13.0, "prompt_n": 917, "pp_tps": 128.0, "gen_n": 64, "tg_tps": 9.8}',
        ]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "cmoe.log"
            log.write_text("\n".join(lines) + "\n", encoding="utf-8")
            measurements = bench_ab.parse_measurements(log)
        self.assertEqual(len(measurements), 3)
        self.assertEqual(measurements[1]["tg_tps"], 10.0)
        self.assertEqual(measurements[1]["load"], 2.5)
        per_run = {
            "cmoe": {1: measurements},
            "cpu": {
                1: [
                    {"tg_tps": 1.0, "pp_tps": 10.0, "load": 2.0},
                    {"tg_tps": 8.0, "pp_tps": 65.0, "load": 2.2},
                    {"tg_tps": 8.4, "pp_tps": 66.0, "load": 2.1},
                ]
            },
        }
        summary = bench_ab.summarize(per_run)
        configs = summary["configs"]
        assert isinstance(configs, dict)
        self.assertEqual(configs["cmoe"]["n_warm"], 2)
        self.assertEqual(configs["cmoe"]["tg_med"], 9.9)
        self.assertEqual(configs["cpu"]["tg_med"], 8.2)
        paired = summary["paired"]
        assert isinstance(paired, list)
        self.assertEqual(paired[0]["cycle"], 1)
        self.assertEqual(paired[0]["cg_tg_delta"], 1.7)
        markdown = bench_ab.format_markdown(summary)
        self.assertIn("Counterbalanced A/B", markdown)
        self.assertIn("9.90", markdown)

    def test_write_summary_artifacts_records_log_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            raw = log_dir / "ab-cmoe-c1.log"
            raw.write_text("placeholder\n", encoding="utf-8")
            summary = {
                "configs": {
                    "cmoe": {
                        "n_warm": 1,
                        "pp_med": 130.0,
                        "tg_med": 10.0,
                        "tg_min": 10.0,
                        "tg_max": 10.0,
                        "load_med": 1.0,
                    }
                },
                "paired": [],
            }
            md_path, json_path = bench_ab.write_summary_artifacts(
                log_dir, "ab", summary, [raw]
            )
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["raw_logs"], ["ab-cmoe-c1.log"])
            self.assertIn(
                "Counterbalanced A/B", md_path.read_text(encoding="utf-8")
            )

    def test_dry_run_prints_schedule_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            out = io.StringIO()
            with redirect_stdout(out):
                code = bench_ab.main(
                    [
                        "--dry-run",
                        "--cycles",
                        "2",
                        "--runs",
                        "2",
                        "--log-dir",
                        str(log_dir),
                        "--prefix",
                        "test",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertFalse(log_dir.exists())
            text = out.getvalue()
            self.assertIn("ab-cmoe-c1", text)
            self.assertIn("ab-cpu-c2", text)


if __name__ == "__main__":
    unittest.main()
