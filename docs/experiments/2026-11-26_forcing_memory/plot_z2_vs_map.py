"""Where the 4xCO2 warming is lost when the aerosol maps are back: global latent z2 against the decoded map.

Left: 4xCO2, mean of years 11-50, per run: what the global latent z2 says and what the temperature map shows; for
the runs with maps also the map when the rollout is given the 2015 aerosol maps (--spatial-forcings-npz).
Right: ssp370, 2090-99, runs with maps: z2 with the real aerosol maps and with the maps held at 2015.
Needs z2_vs_map/*.npz from z2_vs_map_extract.py.

Run from the repo root: python docs/experiments/2026-11-26_forcing_memory/plot_z2_vs_map.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

X = Path(__file__).parent
D = X / "z2_vs_map"
INK, GREEN, PURPLE, ORANGE = "#141414", "#009E73", "#AA3377", "#D55E00"
runs = [("nomaps_s1", "no maps\nseed 1", GREEN), ("nomaps_s2", "no maps\nseed 2", GREEN),
        ("nomaps_s3", "no maps\nseed 3", GREEN), ("maps_s1", "with maps\nseed 1", PURPLE),
        ("maps_s3", "with maps\nseed 3", PURPLE), ("maps_s4", "with maps\nseed 4", PURPLE)]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(17.28, 5.9), gridspec_kw={"width_ratios": [1.6, 1.0]})
w = 0.36
wl = 0.27  # three slots per run on the left panel: z2, map, map with 2015 aerosol maps (runs with maps only)
for i, (key, lab, col) in enumerate(runs):
    d = np.load(D / f"{key}_4x.npz")
    z, m, t = d["z2_K"][10:50].mean(), d["map_K"][10:50].mean(), d["true_K"][10:50].mean()
    bars = [(i - wl - 0.02, z, dict(color=col, alpha=0.45)), (i, m, dict(color=col))]
    swap = D / f"{key}_4xaer2015.npz"  # same model, 4xCO2 rollout given the 2015 aerosol maps instead of the 1850 ones
    if swap.exists():
        bars.append((i + wl + 0.02, np.load(swap)["map_K"][10:50].mean(), dict(color=ORANGE)))
    for xpos, val, kw in bars:
        ax.bar(xpos, val, wl, edgecolor=kw["color"], lw=1.5, **kw)
        ax.text(xpos, val + 0.05, f"{val:.1f}", ha="center", fontsize=12, color=INK)
ax.axhline(t, color="black", lw=2.6)
ax.text(5.58, t + 0.06, "NorESM2-LM", ha="right", fontsize=12.5, color=INK)
ax.set_xticks(range(len(runs)))
ax.set_xticklabels([r[1] for r in runs], fontsize=12.5, color=INK)
ax.set_ylabel("global mean warming [K]", fontsize=12.5, color=INK)
ax.set_title("4×CO₂, years 11–50: pale = global latent z2, full = temperature map,\n"
             "orange = temperature map when the rollout gets the 2015 aerosol maps instead of the 1850 ones",
             fontsize=14, color=INK)
ax.set_xlim(-0.6, 5.6)
ax.set_ylim(0, 4.3)

for i, s in enumerate((1, 3, 4)):
    a, b = np.load(D / f"maps_s{s}_370.npz"), np.load(D / f"maps_s{s}_370frozen.npz")
    za, zb, t = a["z2_K"][75:85].mean(), b["z2_K"][75:85].mean(), a["true_K"][75:85].mean()
    bx.bar(i - w / 2 - 0.02, za, w, color=PURPLE, alpha=0.45, edgecolor=PURPLE, lw=1.5)
    bx.bar(i + w / 2 + 0.02, zb, w, color=ORANGE, alpha=0.45, edgecolor=ORANGE, lw=1.5)
    bx.text(i - w / 2 - 0.02, za + 0.08, f"{za:.1f}", ha="center", fontsize=12, color=INK)
    bx.text(i + w / 2 + 0.02, zb + 0.08, f"{zb:.1f}", ha="center", fontsize=12, color=INK)
bx.axhline(t, color="black", lw=2.6)
bx.text(2.48, t + 0.1, "NorESM2-LM", ha="right", fontsize=12.5, color=INK)
bx.set_xticks(range(3))
bx.set_xticklabels([f"with maps\nseed {s}" for s in (1, 3, 4)], fontsize=12.5, color=INK)
bx.set_title("ssp370, 2090–99: global latent z2 with real maps (purple)\nand with the maps held at 2015 (orange)",
             fontsize=14, color=INK)
for a_ in (ax, bx):
    a_.grid(axis="y", alpha=0.3)
    a_.tick_params(axis="y", labelsize=12, colors=INK)
    for side in ("top", "right"):
        a_.spines[side].set_visible(False)
fig.tight_layout()
out = X / "z2_vs_map.png"
fig.savefig(out, dpi=160, facecolor="white")
print("saved", out)
