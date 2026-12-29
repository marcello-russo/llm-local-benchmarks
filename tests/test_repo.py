from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import bench_ab  # noqa: E402
import plot_experiments_svg  # noqa: E402
import plot_gpu_svg  # noqa: E402
import raw_logs  # noqa: E402
import summarize  # noqa: E402
import validate_repo  # noqa: E402


class RepositoryValidationTests(unittest.TestCase):
    def test_repository_passes_validation(self) -> None:
        stats, errors = validate_repo.validate_repo(ROOT)
        self.assertEqual(errors, [])
        self.assertGreater(stats["benchmark_rows"], 0)
        self.assertGreater(stats["raw_logs"], 0)
        self.assertEqual(
            stats["measurements_verified"] + stats["start_failures_verified"],
            stats["benchmark_rows"],
        )
        self.assertGreater(stats["context_fields_verified"], 0)
        self.assertGreater(stats["markdown_files"], 0)
        self.assertGreater(stats["ab_summaries"], 0)

    def test_csv_rejects_missing_raw_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "results" / "sample.csv"
            path.parent.mkdir(parents=True)
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=validate_repo.CSV_COLUMNS)
                writer.writeheader()
                row = {column: "" for column in validate_repo.CSV_COLUMNS}
                row.update(
                    {
                        "date": "2026-12-22",
                        "experiment": "test",
                        "config": "cfg",
                        "run": "1",
                        "wall_s": "12.5",
                        "pp_tps": "100",
                        "tg_tps": "10",
                        "raw_log": "results/raw/missing.log",
                    }
                )
                writer.writerow(row)
            rows, errors = validate_repo.validate_csv(path, root)
            self.assertEqual(len(rows), 1)
            self.assertTrue(any("raw_log not found" in error for error in errors))

    def test_markdown_links_detect_missing_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text(
                "ok [missing](missing.md) and [web](https://example.com)\n",
                encoding="utf-8",
            )
            _, links, errors = validate_repo.validate_markdown_links(root)
            self.assertEqual(links, 1)
            self.assertEqual(len(errors), 1)
            self.assertIn("broken local link", errors[0])

    def test_gpu_subset_requires_exact_rows(self) -> None:
        base_rows = [
            {
                "date": "2026-12-18",
                "experiment": "gpu",
                "config": "cuda-cmoe",
                "run": "2",
                "pp_tps": "130",
                "tg_tps": "10",
                "raw_log": "results/raw/a.log",
            }
        ]
        self.assertEqual(validate_repo.validate_gpu_subset(base_rows, base_rows), [])
        gpu_rows = [dict(base_rows[0], tg_tps="11")]
        errors = validate_repo.validate_gpu_subset(base_rows, gpu_rows)
        self.assertEqual(len(errors), 1)

    def test_ab_summary_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_dir = root / "results" / "raw" / "ab-test"
            log_dir.mkdir(parents=True)
            per_run: dict[str, dict[int, list[dict[str, float]]]] = {
                "cmoe": {},
                "cpu": {},
            }
            raw_paths: list[Path] = []
            for cycle in (1, 2):
                for config, label, pp, tg in (
                    ("cmoe", "ab-cmoe", 131.5, 11.5),
                    ("cpu", "ab-cpu", 74.3, 10.1),
                ):
                    path = log_dir / f"ab-test-{config}-c{cycle}.log"
                    path.write_text(
                        f"=== {label}-c{cycle}\n"
                        f'run1 load=1.0 {{"wall": 60.0, "prompt_n": 917, '
                        f'"pp_tps": 18.0, "gen_n": 64, "tg_tps": 5.0}}\n'
                        f'run2 load=1.2 {{"wall": 12.0, "prompt_n": 917, '
                        f'"pp_tps": {pp}, "gen_n": 64, "tg_tps": {tg}}}\n',
                        encoding="utf-8",
                    )
                    per_run[config][cycle] = bench_ab.parse_measurements(path)
                    raw_paths.append(path)
            summary = bench_ab.summarize(per_run)
            _, json_path = bench_ab.write_summary_artifacts(
                log_dir, "ab-test", summary, raw_paths
            )
            count, errors = validate_repo.validate_ab_summaries(root)
            self.assertEqual(count, 1)
            self.assertEqual(errors, [])
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            payload["configs"]["cmoe"]["tg_med"] = 99.99
            json_path.write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
            _, errors = validate_repo.validate_ab_summaries(root)
            self.assertTrue(
                any("configs does not match raw logs" in error for error in errors)
            )

    def test_raw_logs_verify_context_and_reject_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "results" / "raw"
            raw_dir.mkdir(parents=True)
            log_path = raw_dir / "sample.log"
            log_path.write_text(
                "load mem=2.500GiB/30.98GiB vram=[2731 MiB, 0 %, 58, 11.55 W]\n"
                'run1 load=1.35 {"wall": 12.5, "prompt_n": 917, "pp_tps": 130.0, '
                '"gen_n": 64, "tg_tps": 11.0}\n',
                encoding="utf-8",
            )
            row = {column: "" for column in validate_repo.CSV_COLUMNS}
            row.update(
                {
                    "date": "2026-12-20",
                    "experiment": "test",
                    "config": "cfg",
                    "run": "1",
                    "load_avg_1m": "1.35",
                    "mem_gib": "2.500",
                    "mem_total_gib": "30.98",
                    "vram_mib": "2731",
                    "temp_c": "58",
                    "prompt_n": "917",
                    "gen_n": "64",
                    "wall_s": "12.5",
                    "pp_tps": "130.0",
                    "tg_tps": "11.0",
                    "raw_log": "results/raw/sample.log",
                }
            )
            stats, errors = raw_logs.verify_rows([row], root)
            self.assertEqual(errors, [])
            self.assertEqual(stats["measurements_verified"], 1)
            bad = dict(row, tg_tps="9.99")
            _, bad_errors = raw_logs.verify_rows([bad], root)
            self.assertTrue(any("no matching raw-log measurement" in e for e in bad_errors))


class GeneratedArtifactsTests(unittest.TestCase):
    def test_charts_are_deterministic_and_match_committed_files(self) -> None:
        rows = plot_gpu_svg.load_rows()
        for lang, path in plot_gpu_svg.OUTPUTS.items():
            expected = plot_gpu_svg.build_svg(rows, lang)
            self.assertEqual(expected, plot_gpu_svg.build_svg(rows, lang))
            self.assertTrue(path.is_file())
            self.assertEqual(path.read_text(encoding="utf-8"), expected)
        self.assertIn("GPU offload", plot_gpu_svg.build_svg(rows, "en"))
        self.assertIn("Offload GPU", plot_gpu_svg.build_svg(rows, "it"))

    def test_experiment_charts_are_deterministic_and_match_committed_files(self) -> None:
        rows = plot_experiments_svg.load_rows()
        for lang, path in plot_experiments_svg.OUTPUTS.items():
            expected = plot_experiments_svg.build_svg(rows, lang)
            self.assertEqual(expected, plot_experiments_svg.build_svg(rows, lang))
            self.assertTrue(path.is_file())
            self.assertEqual(path.read_text(encoding="utf-8"), expected)
        self.assertIn("prefill", plot_experiments_svg.build_svg(rows, "en").lower())
        self.assertIn("prefill", plot_experiments_svg.build_svg(rows, "it").lower())

    def test_summarize_reports_experiment_groups(self) -> None:
        summary = summarize.summarize(summarize.DEFAULT_CSV)
        self.assertGreater(len(summary), 0)
        table = summarize.format_table(summary)
        self.assertIn("experiment", table)
        self.assertIn("tg_med", table)
        markdown = summarize.format_markdown(summary)
        self.assertIn("Decode Q1–Q3", markdown)
        self.assertEqual(
            summarize.DEFAULT_SUMMARY_MD.read_text(encoding="utf-8"),
            markdown,
        )


if __name__ == "__main__":
    unittest.main()
