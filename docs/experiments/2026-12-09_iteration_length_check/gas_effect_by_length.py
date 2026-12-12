"""
Does the effect of each gas change with longer training?

Effect of a gas = global mean temperature of the last 10 years of the ssp370 rollout with the inputs as they are,
minus the same with that gas held at its first-month value (rollout_bf.py --custom-scenario-npz, labels co2fix and
ch4fix). One number per model and per saved training length.

Reads the monthly series written by scripts/evaluate_4xco2_rollout.py (gmst_<model>_<length>k.npz, 20 members each)
from three folders: inputs as they are, CO2 held, CH4 held. Writes gas_effect_by_length.csv and a figure.

Usage: python gas_effect_by_length.py <eval_ssp370 dir> <eval_co2fix dir> <eval_ch4fix dir> <out.png>
"""

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MODELS = {
    "attention": {"label": "attention model", "color": "#0072B2", "marker": "o"},
    "shan": {"label": "Shan's model", "color": "#D55E00", "marker": "s"},
}
LENGTHS = [120, 140, 160, 180, 200]
LAST = slice(-120, None)  # the last 10 years, in months
# what the ocean equation (FaIR fitted to NorESM2-LM) gives for the same question; an estimate, not NorESM2-LM itself
REFERENCE = {"co2": 1.58, "ch4": 0.22}
REF_STYLE = {"label": "estimate from the ocean equation", "color": "#333333"}


def last_decade(folder, model, length):
    """Mean of the last 10 years for each of the 20 members of one rollout (K)."""
    data = np.load(Path(folder) / f"gmst_{model}_{length}k.npz")
    return data["pred_monthly"][LAST].mean(axis=0)


def effects(asis_dir, held_dir):
    """{model: [(effect, half-width from the member spread) per length]}"""
    out = {}
    for model in MODELS:
        rows = []
        for length in LENGTHS:
            a, h = last_decade(asis_dir, model, length), last_decade(held_dir, model, length)
            # members of the two rollouts are independent draws, so the uncertainty of the difference of the means
            half = 2 * np.sqrt(a.var(ddof=1) / a.size + h.var(ddof=1) / h.size)
            rows.append((float(a.mean() - h.mean()), float(half)))
        out[model] = rows
    return out


def draw(ax, data, title, reference):
    values, ends, handles = [reference], [], []
    for model, style in MODELS.items():
        ys = [e for e, _ in data[model]]
        values += ys
        ends.append(ys[-1])
        ax.plot(LENGTHS, ys, "-", color=style["color"], marker=style["marker"], markersize=9, linewidth=2.5,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        handles.append(Line2D([], [], color=style["color"], marker=style["marker"], markersize=8, linewidth=2.5,
                              label=style["label"]))
    ax.axhline(reference, color=REF_STYLE["color"], linewidth=2.5, zorder=2)
    handles.append(Line2D([], [], color=REF_STYLE["color"], linewidth=2.5, label=REF_STYLE["label"]))
    values.append(0.0)
    lo, hi = min(values), max(values)
    span = hi - lo
    ax.set_ylim(lo - 0.60 * span, hi + 0.14 * span)
    close = abs(ends[0] - ends[1]) < 0.06 * span
    upper = 0 if ends[0] >= ends[1] else 1
    for i in range(2):
        shift = (7 if i == upper else -7) if close else 0
        if abs(ends[i] - reference) < 0.05 * span:
            shift = 11  # lift the number above the reference line instead of printing it on the line
        ax.annotate(f"{ends[i]:+.2f}", (200, ends[i]), xytext=(9, shift), textcoords="offset points", va="center",
                    fontsize=11, color="#222222")
    ax.annotate(f"{reference:+.2f}", (113, reference), xytext=(0, 5), textcoords="offset points", va="bottom",
                ha="left", fontsize=10.5, color="#222222")
    ax.set_xlim(112, 214)
    ax.set_xticks(LENGTHS)
    ax.set_xlabel("training length (thousand iterations)", fontsize=11)
    ax.set_ylabel("effect on global temperature (K)", fontsize=11)
    ax.set_title(title, fontsize=12, loc="left")
    ax.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=11)
    ax.legend(handles=handles, loc="lower center", ncol=1, frameon=True, framealpha=1.0, edgecolor="#cccccc",
              fontsize=10.5, handlelength=2.6)


def main():
    asis_dir, co2_dir, ch4_dir, out_png = sys.argv[1:5]
    co2, ch4 = effects(asis_dir, co2_dir), effects(asis_dir, ch4_dir)
    with open(Path(out_png).with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "thousand_iterations", "co2_effect_K", "co2_plus_minus_K", "ch4_effect_K",
                    "ch4_plus_minus_K"])
        for model in MODELS:
            for i, length in enumerate(LENGTHS):
                w.writerow([model, length] + [f"{v:.3f}" for v in (*co2[model][i], *ch4[model][i])])
                print(model, length, "CO2 %+.2f (+-%.2f)  CH4 %+.2f (+-%.2f)" % (*co2[model][i], *ch4[model][i]))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    draw(axes[0], co2, "Effect of CO2 in ssp370\nlast 10 years, CO2 as it is minus CO2 held at 2015", REFERENCE["co2"])
    draw(axes[1], ch4, "Effect of CH4 in ssp370\nlast 10 years, CH4 as it is minus CH4 held at 2015", REFERENCE["ch4"])
    fig.suptitle("Same training run, stopped at five different lengths (seed 1)", fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=140)
    print("wrote", out_png)


if __name__ == "__main__":
    main()
