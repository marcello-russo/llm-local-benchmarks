#!/usr/bin/env python3
"""Generate English and Italian overview SVG charts from results/benchmarks.csv.

Shows prefill and decode medians with min–max whiskers and run counts for the
main CPU/GPU comparison configurations. Uses only the Python standard library.
Run without arguments to regenerate both charts, or with --check to verify the
committed files are up to date.
"""
from __future__ import annotations

import argparse
import csv
import html
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "results" / "benchmarks.csv"
OUTPUTS = {
    "en": ROOT / "results" / "experiments.svg",
    "it": ROOT / "results" / "experiments.it.svg",
}

# (date, allowed configs, include cold CUDA run1?, label key)
SERIES = [
    ("2026-12-18", {"ik-base"}, True, "ik_base"),
    ("2026-12-18", {"cuda-ngl0"}, False, "cuda_ngl0"),
    ("2026-12-17", {"cuda-ngl8"}, False, "cuda_ngl8"),
    ("2026-12-17", {"cuda-ngl10", "cuda-ngl10-repeat"}, False, "cuda_ngl10"),
    ("2026-12-18", {"cuda-cmoe-ngl99", "cuda-cmoe-ngl99-r2"}, False, "cuda_cmoe"),
    ("2026-12-18", {"cuda-cmoe-ncmoe46"}, False, "cuda_ncmoe46"),
    ("2026-12-18", {"cuda-cmoe-prod"}, True, "cuda_cmoe_prod"),
    ("2026-12-20", {"cuda-cmoe-prod-clean"}, False, "cuda_cmoe_clean"),
]

TEXTS = {
    "en": {
        "svg_title": "Main local LLM comparisons: prefill and decode medians with min-max whiskers",
        "title": "Main comparisons: prefill and decode speed (Qwen3-30B-A3B IQ3_M, 4 GB GPU)",
        "subtitle": "917-token prompt, 64 generated tokens, 32k context, KV q8_0, 6 threads; bars = median, whiskers = min-max, label includes n",
        "prefill_title": "Prefill / prompt processing (tokens/s)",
        "decode_title": "Decode / generation (tokens/s)",
        "labels": {
            "ik_base": "ik CPU baseline (18/12)",
            "cuda_ngl0": "CUDA -ngl 0 (18/12)",
            "cuda_ngl8": "CUDA -ngl 8 (17/12)",
            "cuda_ngl10": "CUDA -ngl 10 (17/12)",
            "cuda_cmoe": "CUDA -cmoe test (18/12)",
            "cuda_ncmoe46": "CUDA -cmoe -ncmoe 46",
            "cuda_cmoe_prod": "CUDA -cmoe prod (18/12)",
            "cuda_cmoe_clean": "CUDA -cmoe clean (20/12)",
        },
        "desc": (
            "Shared laptop, different windows on 17, 18 and 20 December 2026; "
            "CUDA cold first runs are excluded, production warm series include all warm runs. "
            "Y-axis limits are 150 tokens/s for prefill and 12 tokens/s for decode. "
            "Exact values for every experiment are in results/summary.md."
        ),
        "footer": [
            "Shared laptop (load varied across windows); bars are medians, vertical whiskers show min-max, labels include n warm runs.",
            "Cold first CUDA runs are excluded; -cmoe production runs use -ub 1024 -cram 2048. Full table: results/summary.md.",
        ],
    },
    "it": {
        "svg_title": "Confronti principali LLM locale: mediane prefill e decode con min-max",
        "title": "Confronti principali: velocità prefill e decode (Qwen3-30B-A3B IQ3_M, GPU 4 GB)",
        "subtitle": "Prompt 917 token, 64 token generati, contesto 32k, KV q8_0, 6 thread; barre = mediana, baffi = min-max, etichetta con n",
        "prefill_title": "Prefill / prompt processing (token/s)",
        "decode_title": "Decode / generazione (token/s)",
        "labels": {
            "ik_base": "ik CPU baseline (18/12)",
            "cuda_ngl0": "CUDA -ngl 0 (18/12)",
            "cuda_ngl8": "CUDA -ngl 8 (17/12)",
            "cuda_ngl10": "CUDA -ngl 10 (17/12)",
            "cuda_cmoe": "CUDA -cmoe test (18/12)",
            "cuda_ncmoe46": "CUDA -cmoe -ncmoe 46",
            "cuda_cmoe_prod": "CUDA -cmoe prod (18/12)",
            "cuda_cmoe_clean": "CUDA -cmoe clean (20/12)",
        },
        "desc": (
            "Laptop condiviso, finestre diverse il 17, 18 e 20 dicembre 2026; "
            "escluse le prime run CUDA a freddo; le serie di produzione includono tutte le run calde. "
            "Assi fino a 150 token/s per il prefill e 12 token/s per il decode. "
            "Valori esatti per ogni esperimento in results/summary.md."
        ),
        "footer": [
            "Laptop condiviso (carico variabile tra le finestre); barre = mediane, baffi verticali = min-max, etichette con n run calde.",
            "Escluse le prime run CUDA a freddo; le run di produzione -cmoe usano -ub 1024 -cram 2048. Tabella completa: results/summary.md.",
        ],
    },
}


def load_rows(path: Path = CSV_PATH) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def aggregate(rows: list[dict[str, str]]) -> list[dict[str, float | int | str]]:
    result: list[dict[str, float | int | str]] = []
    for date, configs, include_cold, key in SERIES:
        selected = []
        for row in rows:
            if row["date"] != date or row["config"] not in configs:
                continue
            if not row["pp_tps"] or not row["tg_tps"]:
                continue
            if (
                not include_cold
                and row["config"].startswith("cuda")
                and row["run"] == "1"
            ):
                continue
            selected.append(row)
        if not selected:
            continue
        pp = [float(row["pp_tps"]) for row in selected]
        tg = [float(row["tg_tps"]) for row in selected]
        result.append(
            {
                "key": key,
                "n": len(selected),
                "pp_med": statistics.median(pp),
                "pp_min": min(pp),
                "pp_max": max(pp),
                "tg_med": statistics.median(tg),
                "tg_min": min(tg),
                "tg_max": max(tg),
            }
        )
    return result


def _panel(
    x0: float,
    y0: float,
    width: float,
    height: float,
    title: str,
    bars: list[dict[str, float | int | str]],
    labels: dict[str, str],
    med_key: str,
    min_key: str,
    max_key: str,
    vmax: float,
    color: str,
    unit: str,
) -> str:
    out = [
        f'<text x="{x0 + width / 2:.1f}" y="{y0 - 14:.1f}" text-anchor="middle" class="panel">{html.escape(title)}</text>'
    ]
    for i in range(5):
        val = vmax * i / 4
        y = y0 + height - (val / vmax) * height
        out.append(
            f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x0 + width:.1f}" y2="{y:.1f}" class="grid"/>'
        )
        out.append(
            f'<text x="{x0 - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" class="tick">{val:.0f}</text>'
        )
    out.append(
        f'<line x1="{x0:.1f}" y1="{y0 + height:.1f}" x2="{x0 + width:.1f}" y2="{y0 + height:.1f}" class="axis"/>'
    )
    n = len(bars)
    slot = width / n
    bar_width = slot * 0.58
    for i, item in enumerate(bars):
        median = float(item[med_key])
        low = float(item[min_key])
        high = float(item[max_key])
        count = int(item["n"])
        bx = x0 + slot * i + (slot - bar_width) / 2
        bh = max(0.0, median / vmax * height)
        by = y0 + height - bh
        out.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_width:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>'
        )
        center = bx + bar_width / 2
        hi_y = y0 + height - max(0.0, min(vmax, high)) / vmax * height
        lo_y = y0 + height - max(0.0, min(vmax, low)) / vmax * height
        out.append(
            f'<line x1="{center:.1f}" y1="{hi_y:.1f}" x2="{center:.1f}" y2="{lo_y:.1f}" class="whisker"/>'
        )
        out.append(
            f'<line x1="{center - 4:.1f}" y1="{hi_y:.1f}" x2="{center + 4:.1f}" y2="{hi_y:.1f}" class="whisker"/>'
        )
        out.append(
            f'<line x1="{center - 4:.1f}" y1="{lo_y:.1f}" x2="{center + 4:.1f}" y2="{lo_y:.1f}" class="whisker"/>'
        )
        fmt = "{:.1f}" if vmax <= 20 else "{:.0f}"
        out.append(
            f'<text x="{center:.1f}" y="{hi_y - 7:.1f}" text-anchor="middle" class="value">{fmt.format(median)} {unit} (n={count})</text>'
        )
        ly = y0 + height + 12
        out.append(
            f'<text x="{center:.1f}" y="{ly:.1f}" text-anchor="end" class="label" transform="rotate(-40 {center:.1f} {ly:.1f})">{html.escape(labels[str(item["key"])])}</text>'
        )
    return "\n".join(out)


def build_svg(rows: list[dict[str, str]], lang: str = "en") -> str:
    if lang not in TEXTS:
        raise ValueError(f"unsupported language: {lang}")
    text = TEXTS[lang]
    bars = aggregate(rows)
    width, height = 1180, 640
    margin_left, margin_right = 64, 26
    top = 110
    panel_height = 330
    gap = 34
    panel_width = (width - margin_left - margin_right - gap) / 2

    left = _panel(
        margin_left,
        top,
        panel_width,
        panel_height,
        text["prefill_title"],
        bars,
        text["labels"],
        "pp_med",
        "pp_min",
        "pp_max",
        150.0,
        "#2563eb",
        "t/s",
    )
    right = _panel(
        margin_left + panel_width + gap,
        top,
        panel_width,
        panel_height,
        text["decode_title"],
        bars,
        text["labels"],
        "tg_med",
        "tg_min",
        "tg_max",
        12.0,
        "#059669",
        "t/s",
    )
    footer = "\n".join(
        f'<text x="{margin_left}" y="{height - 40 + 16 * i}" class="note">{html.escape(line)}</text>'
        for i, line in enumerate(text["footer"])
    )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">
<title id="t">{html.escape(text["svg_title"])}</title>
<desc id="d">{html.escape(text["desc"])}</desc>
<rect width="{width}" height="{height}" fill="#ffffff"/>
<style>
  .h1 {{ font: 700 20px system-ui, -apple-system, Segoe UI, sans-serif; fill: #111827; }}
  .sub {{ font: 13px system-ui, -apple-system, Segoe UI, sans-serif; fill: #4b5563; }}
  .panel {{ font: 600 13px system-ui, -apple-system, Segoe UI, sans-serif; fill: #111827; }}
  .tick {{ font: 11px system-ui, -apple-system, Segoe UI, sans-serif; fill: #6b7280; }}
  .label {{ font: 10px system-ui, -apple-system, Segoe UI, sans-serif; fill: #374151; }}
  .value {{ font: 600 10px system-ui, -apple-system, Segoe UI, sans-serif; fill: #111827; }}
  .grid {{ stroke: #e5e7eb; stroke-width: 1; }}
  .axis {{ stroke: #9ca3af; stroke-width: 1.2; }}
  .whisker {{ stroke: #111827; stroke-width: 1.1; }}
  .note {{ font: 10px system-ui, -apple-system, Segoe UI, sans-serif; fill: #6b7280; }}
</style>
<text x="{margin_left}" y="34" class="h1">{html.escape(text["title"])}</text>
<text x="{margin_left}" y="56" class="sub">{html.escape(text["subtitle"])}</text>
{left}
{right}
{footer}
</svg>
'''


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify committed SVG files are up to date without writing",
    )
    args = parser.parse_args(argv)
    rows = load_rows()
    status = 0
    for lang, path in OUTPUTS.items():
        expected = build_svg(rows, lang)
        rel = path.relative_to(ROOT)
        if args.check:
            if not path.is_file():
                print(f"missing generated chart: {rel}", file=sys.stderr)
                status = 1
            elif path.read_text(encoding="utf-8") != expected:
                print(
                    f"generated chart is out of date: {rel} (run bench/plot_experiments_svg.py)",
                    file=sys.stderr,
                )
                status = 1
        else:
            path.write_text(expected, encoding="utf-8")
            print(rel)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
