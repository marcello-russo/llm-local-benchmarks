#!/usr/bin/env python3
"""Generate results/gpu-offload.svg from results/gpu-offload.csv (stdlib only)."""
import csv
import html
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "results" / "gpu-offload.csv"
OUT = ROOT / "results" / "gpu-offload.svg"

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

decode = defaultdict(list)
vram = {}
with CSV.open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))

for date, configs, label in SERIES:
    for row in rows:
        if row["date"] != date or row["config"] not in configs:
            continue
        if row["vram_mib"] and label not in vram:
            vram[label] = int(row["vram_mib"])
        if not row["tg_tps"]:
            continue
        # First CUDA run after server start is cold (page-cache/startup effect).
        if row["config"].startswith("cuda") and row["run"] == "1" and row["config"] != "cuda-cmoe-prod":
            continue
        decode[label].append(float(row["tg_tps"]))

bars = []
for _, _, label in SERIES:
    if decode[label]:
        bars.append((label, statistics.median(decode[label]), vram.get(label, 0)))

W, H = 1120, 540
ml, mr, mt, mb = 70, 30, 86, 190
plot_w = (W - ml - mr - 70) / 2
plot_h = H - mt - mb


def panel(x0: float, title: str, values, vmax: float, color: str, unit: str, fmt: str) -> str:
    out = [f'<text x="{x0 + plot_w/2:.1f}" y="{mt - 22}" text-anchor="middle" class="title">{html.escape(title)}</text>']
    for i in range(5):
        val = vmax * i / 4
        y = mt + plot_h - (val / vmax) * plot_h
        out.append(f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x0+plot_w:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{x0-8:.1f}" y="{y+4:.1f}" text-anchor="end" class="tick">{fmt.format(val)}</text>')
    out.append(f'<line x1="{x0:.1f}" y1="{mt+plot_h:.1f}" x2="{x0+plot_w:.1f}" y2="{mt+plot_h:.1f}" class="axis"/>')
    n = len(values)
    slot = plot_w / n
    bw = slot * 0.62
    for i, (label, value) in enumerate(values):
        bx = x0 + slot * i + (slot - bw) / 2
        bh = max(0.0, value / vmax * plot_h)
        by = mt + plot_h - bh
        out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
        out.append(f'<text x="{bx+bw/2:.1f}" y="{by-6:.1f}" text-anchor="middle" class="value">{fmt.format(value)} {unit}</text>')
        lx = bx + bw / 2
        ly = mt + plot_h + 12
        out.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end" class="label" transform="rotate(-42 {lx:.1f} {ly:.1f})">{html.escape(label)}</text>')
    return "\n".join(out)


dec_vals = [(label, val) for label, val, _ in bars]
vram_vals = [(label, val) for label, _, val in bars]
left = panel(ml, "Decode, mediana run calde (token/s, più alto è meglio)", dec_vals, 12.0, "#2563eb", "t/s", "{:.1f}")
right = panel(ml + plot_w + 70, "VRAM al caricamento (MiB; limite 4096)", vram_vals, 4096, "#dc2626", "MiB", "{:.0f}")

notes = (
    "Nota: macchina condivisa, load average ~2-16 nelle due finestre (17/12 e 18/12/2026). "
    "L'offload standard a layer (CUDA -ngl 4/8/10) non migliora il decode; "
    "-ngl 99 -cmoe tiene gli esperti in CPU e sposta attenzione/KV su GPU: qui il decode sale "
    "(~9.4-11.3 t/s) ed e' stato adottato in produzione il 18/12/2026 dopo validazione OpenCode. "
    "-ncmoe 44/43 vanno in OOM; -ncmoe 46 (2 layer esperti su GPU) è più lento. "
    "--load-mode none non dà un guadagno chiaro e usa ~13 GiB di RAM non reclaimabile."
)
svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">
<title id="t">Offload GPU MoE-aware: -cmoe migliora il decode; -ngl standard no</title>
<desc id="d">{html.escape(notes)}</desc>
<rect width="{W}" height="{H}" fill="#ffffff"/>
<style>
  .h1 {{ font: 700 20px system-ui, -apple-system, Segoe UI, sans-serif; fill: #111827; }}
  .sub {{ font: 13px system-ui, -apple-system, Segoe UI, sans-serif; fill: #4b5563; }}
  .title {{ font: 600 13px system-ui, -apple-system, Segoe UI, sans-serif; fill: #111827; }}
  .tick {{ font: 11px system-ui, -apple-system, Segoe UI, sans-serif; fill: #6b7280; }}
  .label {{ font: 10px system-ui, -apple-system, Segoe UI, sans-serif; fill: #374151; }}
  .value {{ font: 600 10px system-ui, -apple-system, Segoe UI, sans-serif; fill: #111827; }}
  .grid {{ stroke: #e5e7eb; stroke-width: 1; }}
  .axis {{ stroke: #9ca3af; stroke-width: 1.2; }}
  .note {{ font: 10px system-ui, -apple-system, Segoe UI, sans-serif; fill: #6b7280; }}
</style>
<text x="{ml}" y="32" class="h1">Offload GPU: solo il MoE-aware (-cmoe) migliora il decode (Qwen3-30B-A3B IQ3_M, 4 GB VRAM)</text>
<text x="{ml}" y="53" class="sub">Prompt 917 token, 64 token generati, contesto 32k, KV q8_0, 6 thread</text>
{left}
{right}
<text x="{ml}" y="{H-40}" class="note">Nota: macchina condivisa, load average ~2-16 nelle due finestre (17/12 e 18/12/2026).</text>
<text x="{ml}" y="{H-25}" class="note">L'offload standard a layer (CUDA -ngl 4/8/10) non migliora il decode; -ngl 99 -cmoe tiene gli esperti in CPU e sposta attenzione/KV su GPU: decode ~9.4-11.3 t/s.</text>
<text x="{ml}" y="{H-10}" class="note">-cmoe adottato in produzione il 18/12/2026 dopo validazione OpenCode. -ncmoe 44/43 OOM; -ncmoe 46 più lento; --load-mode none ~13 GiB RAM senza guadagno chiaro.</text>
</svg>
'''
OUT.write_text(svg, encoding="utf-8")
print(OUT)
