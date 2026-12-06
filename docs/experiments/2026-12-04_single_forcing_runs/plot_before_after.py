"""Model with aerosol maps + FaIR ocean timing, trained without and with the single-forcing runs (same seeds 1, 3, 4).

Three panels: 4xCO2 first 15 years, 4xCO2 all 85 years (held out), ssp370. Also prints the numbers used in the README.
Run from the repo root: python docs/experiments/2026-12-04_single_forcing_runs/plot_before_after.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

X = Path(__file__).parent
OLD = X.parent / "2026-11-26_forcing_memory" / "rollouts_ebm_maps"
NEW = X / "rollouts"
INK = "#141414"
PURPLE, BLUE, GREEN = "#AA3377", "#0072B2", "#009E73"
RUNS = [
    ("trained on historical, ssp126, ssp245", PURPLE, OLD, "gmst_mapebm_s{s}_{t}.npz"),
    ("same + greenhouse-gas-only run + ssp370-lowNTCF", BLUE, NEW, "gmst_sfebm_s{s}_{t}.npz"),
    ("same + greenhouse-gas-only run", GREEN, X / "rollouts_ghg_only", "gmst_ghgebm_s{s}_{t}.npz"),
]
SEEDS = (1, 3, 4)
STYLE = {1: "-", 3: (0, (1, 1.5)), 4: (0, (6, 1.6, 1.2, 1.6))}
WIDTH = {1: 2.4, 3: 3.0, 4: 2.4}


def spread(ys, gap):
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out - (out[order] - np.array(ys)[order]).mean()


fig, axes = plt.subplots(1, 3, figsize=(17.28, 5.9), gridspec_kw={"width_ratios": [1.0, 1.25, 1.45]})
PANELS = [("4x", 1, 15, 15.6, 16.6), ("4x", 1, None, 87.5, 92.5), ("370", 2015, None, 2102, 2106.5)]
for ax, (test, x0, n_show, x_tag, x_max) in zip(axes, PANELS):
    ends, truth = [], None
    for label, col, folder, pat in RUNS:
        for s in SEEDS:
            d = np.load(folder / pat.format(s=s, t=test))
            p, t = d["pred_annual"][:n_show], d["true_annual"][:n_show]
            x = x0 + np.arange(len(p))
            truth = (x, t)
            ax.plot(x, p, color=col, ls=STYLE[s], lw=WIDTH[s], zorder=3)
            ends.append((x[-1], float(p[-1]), col, s))
    ax.plot(*truth, color="black", lw=3.4, zorder=2)
    lo, hi = ax.get_ylim()
    for (xe, ye, col, s), yt in zip(ends, spread([e[1] for e in ends], (hi - lo) / 22)):
        ax.plot([xe, x_tag], [ye, yt], color=col, lw=1.0, zorder=3)
        ax.text(x_tag, yt, str(s), ha="left", va="center", fontsize=11.5, fontweight="bold", color=INK, zorder=4,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, lw=1.8))
    ax.set_xlim(x0 - (0.4 if n_show else 1.5), x_max)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=12, colors=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_title("4×CO₂, first 15 years", fontsize=14, color=INK)
axes[1].set_title("4×CO₂, all 85 years (never seen in training)", fontsize=14, color=INK)
axes[2].set_title("ssp370", fontsize=14, color=INK)
axes[0].set_xlabel("year after quadrupling", fontsize=12.5, color=INK)
axes[1].set_xlabel("year after quadrupling", fontsize=12.5, color=INK)
axes[2].set_xlabel("year", fontsize=12.5, color=INK)
axes[0].set_ylabel("global mean warming [K]", fontsize=12.5, color=INK)
axes[0].set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
axes[1].set_xticks([1, 20, 40, 60, 85])
handles = [Line2D([], [], color="black", lw=3.4, label="NorESM2-LM")]
handles += [Line2D([], [], color=c, lw=5, label=lab) for lab, c, *_ in RUNS]
handles += [Line2D([], [], color="#555555", ls=STYLE[s], lw=WIDTH[s], label=f"seed {s}") for s in SEEDS]
fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False, fontsize=11.5, handlelength=2.4,
           columnspacing=1.2, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.925))
out = X / "gmst_before_after_single_forcing.png"
fig.savefig(out, dpi=160, facecolor="white")
print("saved", out)

# numbers
for label, col, folder, pat in RUNS:
    print("\n" + label)
    for s in SEEDS:
        x4 = np.load(folder / pat.format(s=s, t="4x"))
        a = np.load(folder / pat.format(s=s, t="370"))
        b = np.load(folder / pat.format(s=s, t="370frozen"))
        rise = lambda v: v[75:85].mean() - v[:10].mean()  # 2090-99 minus 2015-24  # noqa: E731
        p4, t4 = x4["pred_annual"], x4["true_annual"]
        ra, rb, rt = rise(a["pred_annual"]), rise(b["pred_annual"]), rise(a["true_annual"])
        print(f"  seed {s}: 4xCO2 y11-50 {p4[10:50].mean():.2f} (NorESM {t4[10:50].mean():.2f}), y51-85 "
              f"{p4[50:85].mean():.2f} ({t4[50:85].mean():.2f}), rmse {np.sqrt(((p4 - t4) ** 2).mean()):.2f} | "
              f"ssp370 rise {ra:.2f} (NorESM {rt:.2f}), maps held {rb:.2f}, share of maps {100 * (1 - rb / ra):.0f} %, "
              f"rmse {np.sqrt(((a['pred_annual'] - a['true_annual']) ** 2).mean()):.2f}, "
              f"last decade {a['pred_annual'][75:85].mean():.2f} ({a['true_annual'][75:85].mean():.2f})")
