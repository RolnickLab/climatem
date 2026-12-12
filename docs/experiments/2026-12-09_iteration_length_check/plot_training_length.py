"""
Does the result still change with longer training?

Reads the two summary.csv files written by scripts/evaluate_4xco2_rollout.py (rows named
attention_120k ... shan_200k) and draws, against training length, the warming in years 41-50 of the
abrupt-4xCO2 test and of ssp370, and the yearly error on ssp370.

Usage: python plot_training_length.py <eval_4xco2 dir> <eval_ssp370 dir> <out.png>
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MODELS = {
    "attention": {"label": "attention model", "color": "#0072B2", "marker": "o"},
    "shan": {"label": "Shan's model", "color": "#D55E00", "marker": "s"},
}
NORESM = {"label": "NorESM2-LM (the truth)", "color": "#333333"}


def read_summary(folder):
    """Return {model: sorted list of (thousand iterations, row dict)}."""
    out = {m: [] for m in MODELS}
    with open(Path(folder) / "summary.csv") as f:
        for row in csv.DictReader(f):
            model, length = row["run"].rsplit("_", 1)
            if model in out:
                out[model].append((int(length.rstrip("k")), row))
    return {m: sorted(v, key=lambda t: t[0]) for m, v in out.items()}


def draw(ax, data, column, title, truth_column=None, ylabel="K"):
    values, ends, handles = [], [], []
    for model, style in MODELS.items():
        xs = [k for k, _ in data[model]]
        ys = [float(r[column]) for _, r in data[model]]
        values += ys
        ends.append(ys[-1])
        ax.plot(xs, ys, "-", color=style["color"], marker=style["marker"], markersize=9, linewidth=2.5,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        # legend entry without the white ring, so the line in the legend is one solid stroke
        handles.append(Line2D([], [], color=style["color"], marker=style["marker"], markersize=8, linewidth=2.5,
                              label=style["label"]))
    if truth_column is not None:
        truth = float(data["attention"][0][1][truth_column])
        values.append(truth)
        ax.axhline(truth, color=NORESM["color"], linewidth=2.5, zorder=2)
        ax.annotate("NorESM2-LM", (113, truth), xytext=(0, 5), textcoords="offset points", va="bottom",
                    ha="left", fontsize=10.5, color="#222222")
        handles.append(Line2D([], [], color=NORESM["color"], linewidth=2.5, label=NORESM["label"]))
    lo, hi = min(values), max(values)
    span = hi - lo
    # room below the lowest line, so the legend at the bottom covers nothing
    ax.set_ylim(lo - 0.60 * span, hi + 0.14 * span)
    # numbers at the right end of each line; pushed apart when the two lines end at nearly the same value
    close = abs(ends[0] - ends[1]) < 0.06 * span
    for i, (model, style) in enumerate(MODELS.items()):
        shift = 0
        if close:
            shift = 7 if ends[i] >= ends[1 - i] and i == max(range(2), key=lambda j: (ends[j], -j)) else -7
        ax.annotate(f"{ends[i]:.2f}", (200, ends[i]), xytext=(9, shift), textcoords="offset points",
                    va="center", fontsize=11, color="#222222")
    ax.set_xlim(112, 214)
    ax.set_xticks([120, 140, 160, 180, 200])
    ax.set_xlabel("training length (thousand iterations)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, loc="left")
    ax.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=11)
    ax.legend(handles=handles, loc="lower center", ncol=1, frameon=True, framealpha=1.0, edgecolor="#cccccc",
              fontsize=10.5, handlelength=2.6)


def main():
    four_x = read_summary(sys.argv[1])
    ssp = read_summary(sys.argv[2])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    draw(axes[0], four_x, "pred_K_y41-50", "abrupt-4xCO2 (never trained on)\nwarming in years 41-50",
         truth_column="true_K_y41-50", ylabel="warming (K)")
    draw(axes[1], ssp, "pred_K_y41-50", "ssp370\nwarming in years 41-50", truth_column="true_K_y41-50",
         ylabel="warming (K)")
    draw(axes[2], ssp, "rmse_annual_K", "ssp370\nyearly error against NorESM2-LM (smaller is better)",
         ylabel="error (K)")
    fig.suptitle("Same training run, stopped at five different lengths (seed 1)", fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(sys.argv[3], dpi=140)
    print("wrote", sys.argv[3])


if __name__ == "__main__":
    main()
