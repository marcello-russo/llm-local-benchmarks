#!/usr/bin/env python3
"""Generate English and Italian GPU-offload SVG charts from results/gpu-offload.csv.

Uses only the Python standard library. Run without arguments to regenerate both
charts, or with --check to verify committed files are up to date.
"""
from __future__ import annotations

import argparse
import csv
import html
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "results" / "gpu-offload.csv"
OUTPUTS = {
    "en": ROOT / "results" / "gpu-offload.svg",
    "it": ROOT / "results" / "gpu-offload.it.svg",
}

# (date, set of config names, chart label)
SERIES = [
    ("2026-12-17", {"cuda-ngl0", "cuda-ngl0-repeat"}, "CUDA -ngl 0 (17/12)"),
    ("2026-12-17", {"cuda-ngl10", "cuda-ngl10-repeat"}, "CUDA -ngl 10 (17/12)"),
    ("2026-12-17", {"ik-cpu-prod"}, "ik CPU-only (17/12)"),
    ("2026-12-18", {"cuda-ngl0"}, "CUDA -ngl 0 (18/12)"),
    ("2026-12-18", {"ik-base"}, "ik CPU-only (18/12)"),
    ("2026-12-18", {"cuda-cmoe-ncmoe46"}, "CUDA -cmoe -ncmoe 46"),
    ("2026-12-18", {"cuda-cmoe-ngl99", "cuda-cmoe-ngl99-r2"}, "CUDA -ngl 99 -cmoe (test)"),
    ("2026-12-18", {"cuda-cmoe-prod"}, "CUDA -ngl 99 -cmoe prod"),
    ("2026-12-18", {"cuda-cmoe-ngl99-lmnone"}, "CUDA -cmoe --load-mode none"),
]

TEXTS = {
    "en": {
        "title": "GPU offload: only MoE-aware (-cmoe) improves decode (Qwen3-30B-A3B IQ3_M, 4 GB VRAM)",
        "subtitle": "917-token prompt, 64 generated tokens, 32k context, KV q8_0, 6 threads; bars = median, whiskers = min-max, label includes n",
        "decode_title": "Decode, median of warm runs (tokens/s; higher is better)",
        "vram_title": "VRAM at load (MiB; limit 4096)",
        "svg_title": "MoE-aware GPU offload: -cmoe improves decode; standard -ngl does not",
        "desc": (
            "Note: shared machine, load average ~2-16 in the two windows "
            "(17/12 and 18/12/2026). Standard layer offload (CUDA -ngl 4/8/10) "
            "does not improve decode; -ngl 99 -cmoe keeps experts on CPU and "
            "moves attention/KV to GPU: decode reaches ~9.4-11.3 t/s and was "
            "adopted in production on 18/12/2026 after OpenCode validation. "
            "-ncmoe 44/43 go OOM; -ncmoe 46 (2 expert layers on GPU) is slower. "
            "--load-mode none gives no clear gain and uses ~13 GiB of "
            "non-reclaimable RAM."
        ),
        "footer": [
            "Note: shared machine, load average ~2-16 in the two windows (17/12 and 18/12/2026).",
            "Standard layer offload (CUDA -ngl 4/8/10) does not improve decode; -ngl 99 -cmoe keeps experts on CPU and moves attention/KV to GPU: decode ~9.4-11.3 t/s.",
            "-cmoe adopted in production on 18/12/2026 after OpenCode validation. -ncmoe 44/43 OOM; -ncmoe 46 slower; --load-mode none ~13 GiB RAM, no clear gain.",
        ],
    },
    "it": {
        "title": "Offload GPU: solo il MoE-aware (-cmoe) migliora il decode (Qwen3-30B-A3B IQ3_M, 4 GB VRAM)",
        "subtitle": "Prompt 917 token, 64 token generati, contesto 32k, KV q8_0, 6 thread; barre = mediana, baffi = min-max, etichetta con n",
        "decode_title": "Decode, mediana run calde (token/s, più alto è meglio)",
        "vram_title": "VRAM al caricamento (MiB; limite 4096)",
        "svg_title": "Offload GPU MoE-aware: -cmoe migliora il decode; -ngl standard no",
        "desc": (
            "Nota: macchina condivisa, load average ~2-16 nelle due finestre "
            "(17/12 e 18/12/2026). L'offload standard a layer (CUDA -ngl 4/8/10) "
            "non migliora il decode; -ngl 99 -cmoe tiene gli esperti in CPU e "
            "sposta attenzione/KV su GPU: qui il decode sale (~9.4-11.3 t/s) ed "
            "e' stato adottato in produzione il 18/12/2026 dopo validazione "
            "OpenCode. -ncmoe 44/43 vanno in OOM; -ncmoe 46 (2 layer esperti su "
            "GPU) è più lento. --load-mode none non dà un guadagno chiaro e usa "
            "~13 GiB di RAM non reclaimabile."
        ),
        "footer": [
            "Nota: macchina condivisa, load average ~2-16 nelle due finestre (17/12 e 18/12/2026).",
            "L'offload standard a layer (CUDA -ngl 4/8/10) non migliora il decode; -ngl 99 -cmoe tiene gli esperti in CPU e sposta attenzione/KV su GPU: decode ~9.4-11.3 t/s.",
            "-cmoe adottato in produzione il 18/12/2026 dopo validazione OpenCode. -ncmoe 44/43 OOM; -ncmoe 46 più lento; --load-mode none ~13 GiB RAM senza guadagno chiaro.",
        ],
    },
}


def load_rows(path: Path = CSV_PATH) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def aggregate(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    decode: dict[str, list[float]] = defaultdict(list)
    vram: dict[str, int] = {}
    for date, configs, label in SERIES:
        for row in rows:
            if row["date"] != date or row["config"] not in configs:
                continue
            if row["vram_mib"] and label not in vram:
                vram[label] = int(row["vram_mib"])
            if not row["tg_tps"]:
                continue
            # First CUDA run after server start is cold (page-cache/startup effect).
            if (
                row["config"].startswith("cuda")
                and row["run"] == "1"
                and row["config"] != "cuda-cmoe-prod"
            ):
                continue
            decode[label].append(float(row["tg_tps"]))
    bars: list[dict[str, object]] = []
    for _, _, label in SERIES:
        if decode[label]:
            values = decode[label]
            bars.append(
                {
                    "label": label,
                    "median": statistics.median(values),
                    "min": min(values),
                    "max": max(values),
                    "n": len(values),
                    "vram": vram.get(label, 0),
                }
            )
    return bars


def build_svg(rows: list[dict[str, str]], lang: str = "en") -> str:
    if lang not in TEXTS:
        raise ValueError(f"unsupported language: {lang}")
    text = TEXTS[lang]
    bars = aggregate(rows)

    width, height = 1120, 540
    margin_left, margin_right, margin_top, margin_bottom = 70, 30, 86, 190
    plot_w = (width - margin_left - margin_right - 70) / 2
    plot_h = height - margin_top - margin_bottom

    def panel(
        x0: float,
        title: str,
        values: list[tuple[str, float, float, float, int]],
        vmax: float,
        color: str,
        unit: str,
        fmt: str,
    ) -> str:
        out = [
            f'<text x="{x0 + plot_w / 2:.1f}" y="{margin_top - 22}" text-anchor="middle" class="title">{html.escape(title)}</text>'
        ]
        for i in range(5):
            val = vmax * i / 4
            y = margin_top + plot_h - (val / vmax) * plot_h
            out.append(
                f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x0 + plot_w:.1f}" y2="{y:.1f}" class="grid"/>'
            )
            out.append(
                f'<text x="{x0 - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" class="tick">{fmt.format(val)}</text>'
            )
        out.append(
            f'<line x1="{x0:.1f}" y1="{margin_top + plot_h:.1f}" x2="{x0 + plot_w:.1f}" y2="{margin_top + plot_h:.1f}" class="axis"/>'
        )
        n = len(values)
        slot = plot_w / n
        bar_width = slot * 0.62
        for i, (label, value, value_min, value_max, count) in enumerate(values):
            bx = x0 + slot * i + (slot - bar_width) / 2
            bh = max(0.0, value / vmax * plot_h)
            by = margin_top + plot_h - bh
            out.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_width:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>'
            )
            center = bx + bar_width / 2
            hi_y = margin_top + plot_h - min(vmax, value_max) / vmax * plot_h
            lo_y = margin_top + plot_h - min(vmax, value_min) / vmax * plot_h
            out.append(
                f'<line x1="{center:.1f}" y1="{hi_y:.1f}" x2="{center:.1f}" y2="{lo_y:.1f}" class="whisker"/>'
            )
            out.append(
                f'<line x1="{center - 4:.1f}" y1="{hi_y:.1f}" x2="{center + 4:.1f}" y2="{hi_y:.1f}" class="whisker"/>'
            )
            out.append(
                f'<line x1="{center - 4:.1f}" y1="{lo_y:.1f}" x2="{center + 4:.1f}" y2="{lo_y:.1f}" class="whisker"/>'
            )
            out.append(
                f'<text x="{center:.1f}" y="{hi_y - 7:.1f}" text-anchor="middle" class="value">{fmt.format(value)} {unit} (n={count})</text>'
            )
            lx = center
            ly = margin_top + plot_h + 12
            out.append(
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end" class="label" transform="rotate(-42 {lx:.1f} {ly:.1f})">{html.escape(label)}</text>'
            )
        return "\n".join(out)

    decode_values = [
        (str(bar["label"]), float(bar["median"]), float(bar["min"]), float(bar["max"]), int(bar["n"]))
        for bar in bars
    ]
    vram_values = [
        (str(bar["label"]), float(bar["vram"]), float(bar["vram"]), float(bar["vram"]), int(bar["n"]))
        for bar in bars
    ]
    left = panel(
        margin_left,
        text["decode_title"],
        decode_values,
        12.0,
        "#2563eb",
        "t/s",
        "{:.1f}",
    )
    right = panel(
        margin_left + plot_w + 70,
        text["vram_title"],
        vram_values,
        4096,
        "#dc2626",
        "MiB",
        "{:.0f}",
    )
    footer = "\n".join(
        f'<text x="{margin_left}" y="{height - 40 + 15 * i}" class="note">{html.escape(line)}</text>'
        for i, line in enumerate(text["footer"])
    )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">
<title id="t">{html.escape(text["svg_title"])}</title>
<desc id="d">{html.escape(text["desc"])}</desc>
<rect width="{width}" height="{height}" fill="#ffffff"/>
<style>
  .h1 {{ font: 700 20px system-ui, -apple-system, Segoe UI, sans-serif; fill: #111827; }}
  .sub {{ font: 13px system-ui, -apple-system, Segoe UI, sans-serif; fill: #4b5563; }}
  .title {{ font: 600 13px system-ui, -apple-system, Segoe UI, sans-serif; fill: #111827; }}
  .tick {{ font: 11px system-ui, -apple-system, Segoe UI, sans-serif; fill: #6b7280; }}
  .label {{ font: 10px system-ui, -apple-system, Segoe UI, sans-serif; fill: #374151; }}
  .value {{ font: 600 10px system-ui, -apple-system, Segoe UI, sans-serif; fill: #111827; }}
  .grid {{ stroke: #e5e7eb; stroke-width: 1; }}
  .axis {{ stroke: #9ca3af; stroke-width: 1.2; }}
  .whisker {{ stroke: #111827; stroke-width: 1.1; }}
  .note {{ font: 10px system-ui, -apple-system, Segoe UI, sans-serif; fill: #6b7280; }}
</style>
<text x="{margin_left}" y="32" class="h1">{html.escape(text["title"])}</text>
<text x="{margin_left}" y="53" class="sub">{html.escape(text["subtitle"])}</text>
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
                    f"generated chart is out of date: {rel} (run bench/plot_gpu_svg.py)",
                    file=sys.stderr,
                )
                status = 1
        else:
            path.write_text(expected, encoding="utf-8")
            print(rel)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
