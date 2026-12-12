"""Figures for the 240-month global step on FaIR data (curves from collect.py).

fair240_4xco2.png        the jump test (CO2 goes to 4x in the first month and stays) for the models trained on all of
                         Julien's CO2 paths. Left: the step gives next month's temperature. Right: it gives the change.
fair240_4xco2_slow.png   the same test for the models trained on slow CO2 changes only.
fair240_other_tests.png  three more tests for the models that give the change, trained on all paths: jump to 2x,
                         1 % more CO2 per year, 4x between year 20 and year 60.
fair240_attention.png    which months the two models with 240 months of input look at.

The colours mean the same in the first three figures: black = FaIR, blue = the last 240 months as input, light blue =
the same with a second seed, orange = the inputs used until now, light orange = the same with a second seed (trained
only for the slow set).

Usage: python docs/experiments/2026-12-11_global_step_240_fair/plot_fair240.py
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
c = np.load(HERE / "curves.npz")
YEARS = np.arange(1, 101)
BLUE, LIGHT_BLUE, ORANGE, LIGHT_ORANGE, BLACK = "#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#222222"
FORMS = (("level", "The answer is the temperature of next month\n(the way our real model answers)"),
         ("change", "The answer is the change of temperature in one month\n(my addition)"))  # fmt: skip
# Two models, called by whose they are (the user's own words). No model numbers anywhere.
#   Julien's model = sees every month of the last 20 years (picture D of draw_architecture.py)
#   our model      = sees the temperature of the last 5 months and six values each of CO2 and CH4 from the last
#                    5 years (picture C)
# Every label says in full what is meant (the user, 2026-12-12: "5 months" alone is not enough, write "5 months of
# past temperature").
# Each of them was trained with both ways of answering: the left half of a figure is one way, the right half the other.
NAMES = ("Julien's model: sees the temperature, CO2 and CH4\nof every month of the last 20 years",
         "Julien's model, trained a second time",
         "our model: sees the temperature of the last 5 months\nand 6 values each of CO2 and CH4 from the last 5 years",
         "our model, trained a second time")  # fmt: skip


def names(form):
    return NAMES


def fair(ax, test):
    ax.fill_between(YEARS, c[f"FaIR|{test}|p16"], c[f"FaIR|{test}|p84"], color="#999999", alpha=0.25, lw=0,
                    label="FaIR, spread of its 500 parameter sets")  # fmt: skip
    ax.plot(YEARS, c[f"FaIR|{test}"], "-", color=BLACK, lw=2.5, label="FaIR, the truth (mean of its 500 parameter sets)")


def line(ax, run, test, colour, label):
    key = f"{run}|{test}"
    if key in c:
        ax.plot(YEARS, c[key], "-", color=colour, lw=2.2, label=label)


def jump_figure(suffix, heading, name):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    for ax, (form, title) in zip(axes, FORMS):
        fair(ax, "abrupt-4xCO2")
        l240, l240_again, lold, lold_again = names(form)
        line(ax, f"in240_{form}{suffix}_s1", "abrupt-4xCO2", BLUE, l240)
        line(ax, f"in240_{form}{suffix}_s2", "abrupt-4xCO2", LIGHT_BLUE, l240_again)
        line(ax, f"old_{form}{suffix}_s1", "abrupt-4xCO2", ORANGE, lold)
        line(ax, f"old_{form}{suffix}_s2", "abrupt-4xCO2", LIGHT_ORANGE, lold_again)  # trained only for the slow set
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("years after the CO2 jump")
        ax.set_xticks([1, 10, 20, 40, 60, 80, 100])
        ax.grid(alpha=0.3)
        ax.set_ylim(-5.4, 7.2)
        ax.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
        ax.legend(loc="lower center", fontsize=9.5, frameon=True, ncol=1)
    axes[0].set_ylabel("warming of the global mean temperature (K)")
    fig.suptitle(heading, fontsize=13)
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=150)
    plt.close(fig)
    print("wrote", HERE / name)


# ------------------------------------------------------------------ figures 1 and 2: the jump test
jump_figure("", "CO2 jumps to 4x and stays. Models trained on all of Julien's FaIR runs", "fair240_4xco2.png")
jump_figure("_slow", "CO2 jumps to 4x and stays. Models trained only on FaIR runs where CO2 rises slowly (at most 20 ppm per year)",
            "fair240_4xco2_slow.png")  # fmt: skip

# ------------------------------------------------------------------ figure 3: three more tests, the step gives the change
TESTS = [("abrupt-2xCO2", "CO2 jumps to 2x and stays"), ("1pctCO2", "CO2 grows by 1 % per year"),
         ("pulse-4xCO2", "CO2 at 4x from year 20 to year 60 only")]  # fmt: skip
fig, axes = plt.subplots(1, 3, figsize=(16, 5.8))
for ax, (test, title) in zip(axes, TESTS):
    fair(ax, test)
    l240, l240_again, lold, _ = names("change")
    line(ax, "in240_change_s1", test, BLUE, l240)
    line(ax, "in240_change_s2", test, LIGHT_BLUE, l240_again)
    line(ax, "old_change_s1", test, ORANGE, lold)
    top = float(c[f"FaIR|{test}|p84"].max())
    ax.set_title(title, fontsize=11.5)
    ax.set_xlabel("years since the start of the test")
    ax.set_xticks([1, 20, 40, 60, 80, 100])
    ax.grid(alpha=0.3)
    ax.set_ylim(-1.15 * top, 1.25 * top)
    ax.set_yticks(np.arange(0, 1.25 * top, 1.0))  # the room below 0 K only holds the legend, so no ticks there
    ax.legend(loc="lower center", fontsize=9, frameon=True, ncol=1)
axes[0].set_ylabel("warming of the global mean temperature (K)")
fig.suptitle("Three more tests. Both models answer with the change of temperature in one month, trained on all of Julien's FaIR runs",
             fontsize=13)  # fmt: skip
fig.tight_layout()
fig.savefig(HERE / "fair240_other_tests.png", dpi=150)
plt.close(fig)
print("wrote", HERE / "fair240_other_tests.png")

# ------------------------------------------------------------------ figure 4: which months the model looks at
# The 720 inputs come in this order: temperature of the months 240 .. 1 back, CO2 of the months 239 .. 0 back, CH4 of
# the months 239 .. 0 back. The attention is the share of each input in the weighted average the step works with.
STRETCHES = [(0, 1, "this month\nor last month"), (2, 12, "2 to 12\nmonths back"), (13, 60, "1 to 5\nyears back"),
             (61, 120, "5 to 10\nyears back"), (121, 240, "10 to 20\nyears back")]  # fmt: skip
back_t, back_g = 240 - np.arange(240), 239 - np.arange(240)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
for ax, (form, title) in zip(axes, FORMS):
    att = c[f"in240_{form}_s1|attention"]
    # The colours of the three kinds of input are those of the pictures of draw_architecture.py (red, teal, purple).
    # Blue and orange stay reserved for "Julien's model" and "our model" in the three other figures.
    parts = (("past temperatures", att[:240], back_t, "#C44536"), ("CO2", att[240:480], back_g, "#2A7F86"),
             ("CH4", att[480:], back_g, "#7D4E9E"))  # fmt: skip
    parts = tuple((f"weight on the {lab}" if lab.startswith("past") else f"weight on the past {lab} values", v, b, col)
                  for lab, v, b, col in parts)  # fmt: skip
    x = np.arange(len(STRETCHES))
    for k, (label, values, back, colour) in enumerate(parts):
        share = [float(values[(back >= lo) & (back <= hi)].sum()) for lo, hi, _ in STRETCHES]
        ax.bar(x + (k - 1) * 0.27, share, width=0.25, color=colour, label=f"{label} (all months together: {sum(share):.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels([s[2] for s in STRETCHES], fontsize=9.5)
    ax.set_title(title, fontsize=11.5)
    ax.set_ylim(-0.42, 1.0)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.axhline(0, color="#555555", lw=0.8)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(loc="lower center", fontsize=9.5, frameon=True, ncol=1)
axes[0].set_ylabel("share of the attention weight (all inputs together = 1)")
fig.suptitle("Which past months Julien's model gives its attention weight to (trained on all of Julien's FaIR runs)", fontsize=13)
fig.tight_layout()
fig.savefig(HERE / "fair240_attention.png", dpi=150)
plt.close(fig)
print("wrote", HERE / "fair240_attention.png")
