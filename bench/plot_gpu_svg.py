#!/usr/bin/env python3
"""Generate results/gpu-offload.svg from results/gpu-offload.csv (stdlib only)."""
import csv
import html
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "results" / "gpu-offload.csv"
OUT = ROOT / "results" / "gpu-offload.svg"

WARM = {"ik-cpu-prod": "1"}  # single run, already warm
LABELS = {
    "cuda-ngl0": "CUDA -ngl 0 (CPU)",
    "cuda-ngl0-repeat": "CUDA -ngl 0 (bis)",
    "cuda-ngl4": "CUDA -ngl 4",
    "cuda-ngl8": "CUDA -ngl 8",
    "cuda-ngl10": "CUDA -ngl 10",
    "cuda-ngl10-repeat": "CUDA -ngl 10 (bis)",
    "ik-cpu-prod": "ik CPU-only (prod)",
}
ORDER = ["cuda-ngl0", "cuda-ngl0-repeat", "cuda-ngl4", "cuda-ngl8", "cuda-ngl10", "cuda-ngl10-repeat", "ik-cpu-prod"]

decode = defaultdict(list)
vram = {}
with CSV.open(newline="", encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        cfg = row["config"]
        if cfg not in ORDER or not row["tg_tps"]:
            continue
        keep = row["run"] == WARM.get(cfg, "2") or (cfg.startswith("ik") and row["run"] == "1")
        if keep:
            decode[cfg].append(float(row["tg_tps"]))
        if row["vram_mib"]:
            vram[cfg] = int(row["vram_mib"])

bars = []
for cfg in ORDER:
    if decode[cfg]:
        bars.append((cfg, sum(decode[cfg]) / len(decode[cfg]), vram.get(cfg, 0)))

W, H = 980, 500
ml, mr, mt, mb = 66, 30, 78, 150
plot_w = (W - ml - mr - 60) / 2
plot_h = H - mt - mb


def panel(x0: float, title: str, values, vmax: float, color: str, unit: str, fmt: str) -> str:
    out = [f'<text x="{x0 + plot_w/2:.1f}" y="{mt - 20}" text-anchor="middle" class="title">{html.escape(title)}</text>']
    # grid
    for i in range(5):
        val = vmax * i / 4
        y = mt + plot_h - (val / vmax) * plot_h
        out.append(f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x0+plot_w:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{x0-8:.1f}" y="{y+4:.1f}" text-anchor="end" class="tick">{fmt.format(val)}</text>')
    out.append(f'<line x1="{x0:.1f}" y1="{mt+plot_h:.1f}" x2="{x0+plot_w:.1f}" y2="{mt+plot_h:.1f}" class="axis"/>')
    n = len(values)
    slot = plot_w / n
    bw = slot * 0.62
    for i, (cfg, label, value) in enumerate(values):
        bx = x0 + slot * i + (slot - bw) / 2
        bh = max(0.0, value / vmax * plot_h)
        by = mt + plot_h - bh
        out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
        out.append(f'<text x="{bx+bw/2:.1f}" y="{by-6:.1f}" text-anchor="middle" class="value">{fmt.format(value)} {unit}</text>')
        # rotated label
        lx = bx + bw / 2
        ly = mt + plot_h + 12
        out.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end" class="label" transform="rotate(-38 {lx:.1f} {ly:.1f})">{html.escape(label)}</text>')
    return "\n".join(out)


dec_vals = [(cfg, LABELS[cfg], val) for cfg, val, _ in bars]
vram_vals = []
for cfg, _, val in bars:
    if cfg.endswith("repeat"):
        continue
    vram_vals.append((cfg, LABELS[cfg], vram.get(cfg, 0)))

left = panel(ml, "Decode, run calde (token/s, più alto è meglio)", dec_vals, 8.0, "#2563eb", "t/s", "{:.1f}")
right = panel(ml + plot_w + 60, "VRAM al caricamento (MiB; limite 4096)", vram_vals, 4096, "#dc2626", "MiB", "{:.0f}")

notes = (
    "Nota: stessa finestra del 17/12/2026 con carichi esterni (load avg 7-16). "
    "ik CPU-only e CUDA sono build diverse; il confronto pulito è -ngl 0 vs -ngl N. "
    "-ngl 12 va in OOM a 4096 MiB."
)
svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">
<title id="t">GPU offload non migliora il decode — Qwen3-30B-A3B IQ3_M</title>
<desc id="d">{html.escape(notes)}</desc>
<rect width="{W}" height="{H}" fill="#ffffff"/>
<style>
  .h1 {{ font: 700 22px system-ui, -apple-system, Segoe UI, sans-serif; fill: #111827; }}
  .sub {{ font: 13px system-ui, -apple-system, Segoe UI, sans-serif; fill: #4b5563; }}
  .title {{ font: 600 14px system-ui, -apple-system, Segoe UI, sans-serif; fill: #111827; }}
  .tick {{ font: 11px system-ui, -apple-system, Segoe UI, sans-serif; fill: #6b7280; }}
  .label {{ font: 11px system-ui, -apple-system, Segoe UI, sans-serif; fill: #374151; }}
  .value {{ font: 600 11px system-ui, -apple-system, Segoe UI, sans-serif; fill: #111827; }}
  .grid {{ stroke: #e5e7eb; stroke-width: 1; }}
  .axis {{ stroke: #9ca3af; stroke-width: 1.2; }}
  .note {{ font: 11px system-ui, -apple-system, Segoe UI, sans-serif; fill: #6b7280; }}
</style>
<text x="{ml}" y="34" class="h1">Offload GPU: nessun beneficio sul decode (Qwen3-30B-A3B IQ3_M, 4 GB VRAM)</text>
<text x="{ml}" y="55" class="sub">Prompt 917 token, 64 token generati, contesto 32k, KV q8_0, 6 thread</text>
{left}
{right}
<text x="{ml}" y="{H-22}" class="note">{html.escape(notes)}</text>
</svg>
'''
OUT.write_text(svg, encoding="utf-8")
print(OUT)
