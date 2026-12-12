"""
Readable learning curves of one training run.

Needs ``plots/learning_curves.npz``, which a training writes when ``plot_params.save_curves`` is true (thesis
opt-in). Four panels with at most four solid lines each, legend inside at the bottom of every panel:

1. training loss and validation loss
2. two smaller parts of the training loss (KL term, global mean temperature term)
3. how far the sparsity and the orthogonality constraint are from their targets
4. the penalty weights the training puts on those constraints

Usage: python scripts/plot_learning_curves.py <run folder or learning_curves.npz> [out.png]
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]  # blue, orange-red, green, pink: distinct also when colour-blind
FLOOR = 1e-6  # log panels cannot show 0; smaller values are drawn at this level

PANELS = [
    {
        "title": "Training loss and validation loss (as the training logs them)",
        "log": False,
        "curves": [("train_loss_list", "training loss"), ("valid_loss_list", "validation loss")],
    },
    {
        "title": "Two smaller parts of the training loss",
        "log": True,
        "curves": [("train_kl_list", "KL term"), ("train_gmst_loss_list", "global mean temperature term")],
    },
    {
        "title": "Distance of each constraint from its target (0 = target reached)",
        "log": True,
        "curves": [
            ("train_sparsity_cons_list", "sparsity (number of links in the graph)"),
            ("train_ortho_cons_list", "orthogonality of the decoder"),
        ],
    },
    {
        "title": "Penalty weight on each constraint",
        "log": True,
        "curves": [
            ("mu_sparsity_list", "sparsity"),
            ("mu_ortho_list", "orthogonality, temperature decoder"),
            ("mu_ortho_aerosol_forcing_list", "orthogonality, black carbon maps"),
            ("mu_ortho_so2_forcing_list", "orthogonality, SO2 maps"),
        ],
    },
]


def smooth(values, window=10):
    """Moving average over `window` logging steps (the same smoothing as the pictures the training draws)."""
    values = np.asarray(values, dtype=float)
    if values.size < 2 * window:
        return values, 0
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid"), window - 1


def main():
    src = Path(sys.argv[1])
    npz = src if src.suffix == ".npz" else src / "plots" / "learning_curves.npz"
    data = np.load(npz)
    iteration = int(data["iteration"])
    # iterations between two logged values: the validation frequency of the run, when its params.json is at hand
    params = npz.parent.parent / "params.json"
    logged_every = json.load(open(params))["train_params"].get("valid_freq") if params.exists() else None
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else npz.with_name(f"learning_curves_readable_{iteration}.png")

    fig, axes = plt.subplots(len(PANELS), 1, figsize=(10, 3.6 * len(PANELS)), sharex=True)
    for ax, panel in zip(axes, PANELS):
        drawn = []
        for color, (key, label) in zip(COLORS, panel["curves"]):
            if key not in data.files:
                continue
            raw = data[key][1:]  # the first logging step is far off scale
            if raw.size == 0:
                continue
            step = logged_every or iteration / data[key].size
            ys, lost = smooth(raw)
            xs = (np.arange(ys.size) + 2 + lost) * step / 1000.0
            if panel["log"]:
                ys = np.clip(np.abs(ys), FLOOR, None)
            ax.plot(xs, ys, "-", color=color, linewidth=2.2, label=label)
            drawn.append(ys)
        if not drawn:
            ax.set_visible(False)
            continue
        allv = np.concatenate(drawn)
        if panel["log"]:
            ax.set_yscale("log")
            lo, hi = np.log10(allv.min()), np.log10(allv.max())
            span = max(hi - lo, 1.0)
            ax.set_ylim(10 ** (lo - 0.45 * span), 10 ** (hi + 0.08 * span))  # empty room below for the legend
        else:
            lo, hi = float(allv.min()), float(allv.max())
            span = max(hi - lo, 1e-9)
            ax.set_ylim(lo - 0.45 * span, hi + 0.08 * span)
        ax.set_title(panel["title"], fontsize=12, loc="left")
        ax.grid(axis="y", color="#dddddd", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=10.5)
        ax.legend(loc="lower center", ncol=min(len(drawn), 2), frameon=True, framealpha=1.0, edgecolor="#cccccc",
                  fontsize=10.5, handlelength=2.6)
    axes[-1].set_xlabel("training length (thousand iterations)", fontsize=11)
    fig.suptitle(f"Learning curves up to iteration {iteration:,}", fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
