"""ac1: what cleaner air does to global temperature - model against NorESM2-LM.

Model: ssp370 rollout with the ssp370-lowNTCF aerosol maps minus the ssp370 rollout with its own maps (same trained
model, CO2 and methane identical). NorESM: ssp370-lowNTCF minus ssp370, three members.
Usage: python cleaner_air_effect.py group=<own-maps folder>:<pattern with {s}>:<swap pattern with {s}>:seeds ...
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# optional: --suffix=_name appends to every output file name, --colors=#hex,#hex,... sets one colour per group
SUFFIX = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--suffix=")), "")
COLORS = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--colors=")), None)
sys.argv = [a for a in sys.argv if not a.startswith(("--suffix=", "--colors="))]
X = Path(__file__).parent
SWAP = X / "rollouts_cleaner_air"
t = np.load(X / "noresm_cleaner_air.npz")
years = t["years"]
MEM = ["r1i1p1f1", "r2i1p1f1", "r3i1p1f1"]
truth_members = [t[f"low_{m}"] - t[f"ssp370_{m}"] for m in MEM]
truth = np.mean([t[f"low_{m}"] for m in MEM], 0) - np.mean([t[f"ssp370_{m}"] for m in MEM], 0)
pairs = [t[f"low_{a}"] - t[f"ssp370_{b}"] for a in MEM for b in MEM]
late, mid, early = slice(26, 40), slice(16, 26), slice(0, 6)  # 2041-54, 2031-40, 2015-20
print(f"NorESM2-LM, 3-member mean: 2031-40 {truth[mid].mean():+.2f}  2041-54 {truth[late].mean():+.2f} "
      f"(pairings {min(p[late].mean() for p in pairs):+.2f}..{max(p[late].mean() for p in pairs):+.2f})")
COLS = COLORS or ["#AA3377", "#0072B2", "#009E73", "#D55E00", "#E69F00"]
groups = []
for arg in sys.argv[1:]:
    label, spec = arg.split("=")
    folder, own_pat, swap_pat, seeds = spec.split(":")
    groups.append((label, Path(folder), own_pat, swap_pat, [int(s) for s in seeds.split(",")]))
fig, axes = plt.subplots(1, len(groups), figsize=(5.76 * len(groups), 5.2), dpi=160, sharey=True, squeeze=False)
smooth = lambda v: np.convolve(v, np.ones(5) / 5, mode="valid")  # noqa: E731
for ax, col, (label, folder, own_pat, swap_pat, seeds) in zip(axes[0], COLS, groups):
    lo = np.min([smooth(p) for p in pairs], 0)
    hi = np.max([smooth(p) for p in pairs], 0)
    ax.fill_between(years[2:-2], lo, hi, color="#bbbbbb", alpha=0.6, lw=0)
    ax.plot(years[2:-2], smooth(truth), color="black", lw=3.2)
    for s, ls in zip(seeds, ["-", (0, (1, 1.5)), (0, (6, 1.6, 1.2, 1.6))]):
        own = np.load(folder / own_pat.format(s=s))["pred_annual"][:40]
        swap = np.load(SWAP / swap_pat.format(s=s))["pred_annual"][:40]
        d = swap - own
        ax.plot(years[2:-2], smooth(d), color=col, lw=2.4, ls=ls)
        print(f"{label:28s} seed {s}: 2015-20 {d[early].mean():+.2f}  2031-40 {d[mid].mean():+.2f}  "
              f"2041-54 {d[late].mean():+.2f}   (year-to-year spread of the difference {np.diff(d).std() / np.sqrt(2):.2f})")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_title(label, fontsize=13)
    ax.set_xlabel("year", fontsize=12)
    ax.grid(alpha=0.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0][0].set_ylabel("warming from cleaner air [K], 5-year mean", fontsize=12)
from matplotlib.lines import Line2D  # noqa: E402

handles = [Line2D([], [], color="black", lw=3.2, label="NorESM2-LM, mean of 3 members"),
           plt.Rectangle((0, 0), 1, 1, color="#bbbbbb", alpha=0.6, label="NorESM2-LM, range over member pairings"),
           Line2D([], [], color="#555555", lw=2.4, label="model, one line per seed")]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(X / f"cleaner_air_effect{SUFFIX}.png", facecolor="white")
print("wrote", X / f"cleaner_air_effect{SUFFIX}.png")
