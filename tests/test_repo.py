from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import plot_gpu_svg  # noqa: E402
import summarize  # noqa: E402
import validate_repo  # noqa: E402


class RepositoryValidationTests(unittest.TestCase):
    def test_repository_passes_validation(self) -> None:
        stats, errors = validate_repo.validate_repo(ROOT)
        self.assertEqual(errors, [])
        self.assertGreater(stats["benchmark_rows"], 0)
        self.assertGreater(stats["raw_logs"], 0)
        self.assertGreater(stats["markdown_files"], 0)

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

    def test_summarize_reports_experiment_groups(self) -> None:
        summary = summarize.summarize(summarize.DEFAULT_CSV)
        self.assertGreater(len(summary), 0)
        table = summarize.format_table(summary)
        self.assertIn("experiment", table)
        self.assertIn("tg_med", table)


if __name__ == "__main__":
    unittest.main()
