"""aq2: where the slow answer to aerosols enters the model - as it is now, and the proposed change.

Draws architecture_aerosol_input.png. No data are read; the boxes follow the code:
- 48 local latents are read from the temperature map (encoder) and give the next map (decoder);
- the global latent z2 is read from the local latents; its next value comes from its own last 5 months, CO2, CH4 and
  the 3-layer ocean response numbers (attention_global.py);
- the next value of every local latent comes from the local latents' last 5 months, this month's z2 and the part of
  the black-carbon and SO2 maps above its own region (TransitionModelParamSharing, map_aerosol_to_climate).

Usage: python draw_architecture_options.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, GREY, BLUE, ORANGE, PALE = "#141414", "#6b6b6b", "#0072B2", "#D55E00", "#f3f3f3"


def box(ax, x, y, w, h, text, fc=PALE, ec=GREY, lw=1.4, size=12.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, fontweight=weight,
            linespacing=1.25)


def arrow(ax, p, q, color=GREY, lw=1.8, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=3))


def line(ax, pts, color, lw):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=3)


def note(ax, x, y, text, color=GREY, ha="left", size=10.8):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color, linespacing=1.2)


def panel(ax, proposed):
    ax.set_xlim(0, 15.3)
    ax.set_ylim(0, 10.4)
    ax.axis("off")
    # inputs
    box(ax, 0.2, 8.5, 4.0, 1.2, "temperature maps,\nlast 5 months")
    box(ax, 0.2, 6.5, 4.0, 1.2, "black-carbon and SO$_2$\nmaps")
    box(ax, 0.2, 4.2, 4.0, 1.2, "CO$_2$ and CH$_4$,\nlast 5 years")
    box(ax, 0.2, 2.5, 4.0, 1.2, "slow ocean's answer\nto CO$_2$ and CH$_4$")
    box(ax, 0.2, 0.5, 4.0, 1.2, "slow ocean's answer to\nglobal black carbon, SO$_2$",
        ec=ORANGE if proposed else GREY, lw=2.4 if proposed else 1.4)
    # latents and output
    box(ax, 6.8, 6.5, 4.1, 3.2, "48 local latents\n(one per region),\nnext month", fc="#e6f0f8", ec=BLUE, lw=2.0,
        size=13.5, weight="bold")
    box(ax, 6.8, 2.5, 3.3, 2.0, "global latent z2\n(one number),\nnext month", fc="#e6f0f8", ec=BLUE, lw=2.0,
        size=13.5, weight="bold")
    box(ax, 12.0, 7.4, 3.2, 1.4, "temperature map,\nnext month", size=12)
    # arrows that are the same in both panels
    arrow(ax, (4.2, 9.1), (6.8, 9.1))
    arrow(ax, (4.2, 7.1), (6.8, 7.1))
    note(ax, 4.4, 7.95, "each latent sees\nthe part above\nits own region", size=9.8)
    arrow(ax, (4.2, 4.8), (6.8, 4.1))
    arrow(ax, (4.2, 3.1), (6.8, 3.4))
    arrow(ax, (7.8, 4.5), (7.8, 6.5), color=BLUE, lw=2.4)
    note(ax, 7.95, 5.5, "the same number\nfor every region", color=BLUE, size=9.8)
    arrow(ax, (10.9, 8.1), (12.0, 8.1))
    if not proposed:
        arrow(ax, (4.2, 1.1), (7.1, 2.5))
        note(ax, 6.5, 1.2, "added to z2: one global\npattern, shared with CO$_2$", size=9.8)
    else:
        line(ax, [(4.2, 1.1), (10.5, 1.1), (10.5, 6.2)], ORANGE, 3.0)
        arrow(ax, (10.5, 6.0), (10.5, 6.5), color=ORANGE, lw=3.0)
        note(ax, 10.7, 3.6, "new: goes to every\nlocal latent, each with\nits own learned\nstrength", color=ORANGE,
             size=10.8)
    ax.set_title("Proposed" if proposed else "Now", fontsize=16, color=INK, fontweight="bold", loc="left", pad=6)


fig, axes = plt.subplots(1, 2, figsize=(17.28, 6.6), dpi=200)
panel(axes[0], False)
panel(axes[1], True)
fig.subplots_adjust(left=0.01, right=0.995, top=0.93, bottom=0.02, wspace=0.03)
out = Path(__file__).parent / "architecture_aerosol_input.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
