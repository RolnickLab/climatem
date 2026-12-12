"""
Two figures for runs A, B, D (seeds 1 and 2).

overview_by_length.png: one column per run, one row per quantity (abrupt-4xCO2 warming in years 41-50, effect of
CO2 in ssp370, effect of CH4 in ssp370), each against the training length at which the model was saved.
warming_curves_4xco2.png: yearly warming in the abrupt-4xCO2 test for the final models (400,000 iterations).

Reads effects_table.csv (written by effects_table.py) and eval_abrupt-4xCO2/gmst_<run>_s<seed>_400k.npz.

Usage: python plot_runs.py
"""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

X = Path(__file__).parent
RUNS = {
    "A": "Run A\nattention + two extra runs",
    "B": "Run B\nA + CO2/CH4 formula",
    "D": "Run D\nformula, usual runs only",
}
SEEDS = {
    1: {"label": "seed 1", "color": "#0072B2", "marker": "o"},
    2: {"label": "seed 2", "color": "#D55E00", "marker": "s"},
}
GREY = "#333333"
LENGTHS = [260, 300, 360, 400]
ROWS = [
    ("4xco2_warming_y41-50_K", "abrupt-4xCO2\nwarming in years 41-50 (K)", 3.05, "NorESM2-LM"),
    ("effect_co2_K", "ssp370\neffect of CO2 (K)", 1.58, "ocean equation"),
    ("effect_ch4_K", "ssp370\neffect of CH4 (K)", 0.22, "ocean equation"),
]


def style(ax):
    ax.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=10.5)


def seed_handles(reference_label):
    handles = [Line2D([], [], color=s["color"], marker=s["marker"], markersize=7, linewidth=2.4, label=s["label"])
               for s in SEEDS.values()]
    handles.append(Line2D([], [], color=GREY, linewidth=2.4, label=reference_label))
    return handles


def overview():
    with open(X / "effects_table.csv") as f:
        table = list(csv.DictReader(f))
    fig, axes = plt.subplots(len(ROWS), len(RUNS), figsize=(14, 12.5), sharex=True, sharey="row")
    for i, (column, ylabel, reference, reference_label) in enumerate(ROWS):
        values = [float(r[column]) for r in table] + [reference, 0.0]
        lo, hi = min(values), max(values)
        span = hi - lo
        for j, (run, title) in enumerate(RUNS.items()):
            ax = axes[i, j]
            for seed, s in SEEDS.items():
                ys = [float(r[column]) for r in table if r["run"] == run and int(r["seed"]) == seed]
                ax.plot(LENGTHS, ys, "-", color=s["color"], marker=s["marker"], markersize=8, linewidth=2.4,
                        markeredgecolor="white", markeredgewidth=1.3, zorder=3)
            ax.axhline(reference, color=GREY, linewidth=2.4, zorder=2)
            ax.set_ylim(lo - 0.42 * span, hi + 0.10 * span)  # empty room below for the legend
            ax.set_xlim(245, 415)
            ax.set_xticks(LENGTHS)
            style(ax)
            if i == 0:
                ax.set_title(title, fontsize=12, loc="left")
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=11)
            if i == len(ROWS) - 1:
                ax.set_xlabel("training length (thousand iterations)", fontsize=11)
            ax.legend(handles=seed_handles(reference_label), loc="lower center", ncol=3, frameon=True, framealpha=1.0,
                      edgecolor="#cccccc", fontsize=9.5, handlelength=2.0, columnspacing=1.0,
                      borderaxespad=0.9)
    fig.tight_layout()
    fig.savefig(X / "overview_by_length.png", dpi=130)
    print("wrote", X / "overview_by_length.png")


def curves():
    fig, axes = plt.subplots(1, len(RUNS), figsize=(15, 5.2), sharey=True)
    series, truth = {}, None
    for run in RUNS:
        for seed in SEEDS:
            data = np.load(X / "eval_abrupt-4xCO2" / f"gmst_{run}_s{seed}_400k.npz")
            series[run, seed], truth = data["pred_annual"], data["true_annual"]
    values = np.concatenate(list(series.values()) + [truth])
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    years = np.arange(1, truth.size + 1)
    for ax, (run, title) in zip(axes, RUNS.items()):
        ax.plot(years, truth, "-", color=GREY, linewidth=2.4, zorder=2)
        for seed, s in SEEDS.items():
            ax.plot(years, series[run, seed], "-", color=s["color"], linewidth=2.4, zorder=3)
        ax.set_ylim(lo - 0.30 * span, hi + 0.06 * span)
        ax.set_title(title, fontsize=12, loc="left")
        ax.set_xlabel("year after the CO2 jump", fontsize=11)
        style(ax)
        handles = [Line2D([], [], color=s["color"], linewidth=2.4, label=s["label"]) for s in SEEDS.values()]
        handles.append(Line2D([], [], color=GREY, linewidth=2.4, label="NorESM2-LM"))
        ax.legend(handles=handles, loc="lower center", ncol=3, frameon=True, framealpha=1.0, edgecolor="#cccccc",
                  fontsize=10, handlelength=2.2)
    axes[0].set_ylabel("global warming (K)", fontsize=11)
    fig.suptitle("abrupt-4xCO2 (never trained on), models after 400,000 iterations", fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(X / "warming_curves_4xco2.png", dpi=130)
    print("wrote", X / "warming_curves_4xco2.png")


if __name__ == "__main__":
    overview()
    curves()
