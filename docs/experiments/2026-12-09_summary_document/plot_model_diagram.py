"""Diagram of Shan's hierarchical model as used here: what goes in each month, what the model computes, what comes out.

The box with the red outline (the global step) is the only part the experiments of 24 Nov - 9 Dec 2026 change.
Usage: python plot_model_diagram.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

X = Path(__file__).parent
GREY, BLUE, RED, INK = "#EEF0F2", "#DCEAF7", "#C0392B", "#1A1A1A"

fig, ax = plt.subplots(figsize=(13.4, 6.2))
ax.set_xlim(0, 13.4)
ax.set_ylim(0, 6.2)
ax.axis("off")


def box(x, y, w, h, title, body, face, edge="#8A8F98", lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=face, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + (h - 0.45) / 2, body, ha="center", va="center", fontsize=9.6, color="#333333", linespacing=1.35)


def arrow(p, q, text=None, tx=0.0, ty=0.0, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.5, color="#444444", connectionstyle=f"arc3,rad={rad}")
    )
    if text:
        ax.text((p[0] + q[0]) / 2 + tx, (p[1] + q[1]) / 2 + ty, text, ha="center", va="center", fontsize=8.8, color="#444444")


ax.text(1.75, 5.95, "GIVEN EVERY MONTH", ha="center", fontsize=10, color="#555555", weight="bold")
ax.text(7.05, 5.95, "COMPUTED BY THE MODEL", ha="center", fontsize=10, color="#555555", weight="bold")
ax.text(11.75, 5.95, "RESULT", ha="center", fontsize=10, color="#555555", weight="bold")

box(0.2, 4.15, 3.1, 1.45, "CO$_2$ and CH$_4$", "one global value each;\nsix values per gas that cover\nthe last 5 years", GREY)
box(0.2, 2.25, 3.1, 1.45, "Temperature maps", "the last 5 months,\n3072 grid points each\n(only to start a rollout)", GREY)
box(0.2, 0.35, 3.1, 1.45, "Aerosol maps", "black carbon and SO$_2$,\nthe last 5 months,\n3072 grid points each", GREY)

box(5.1, 4.0, 3.9, 1.75, "Global step: z2", "one number per month.\nNext z2 = from z2 of the last 5 months\nand from CO$_2$ and CH$_4$", BLUE, edge=RED, lw=2.6)
box(5.1, 0.9, 3.9, 1.95, "Local step: 48 local latents", "48 numbers per month, about one per region.\nNext values = from their own last 5 months,\nfrom z2 of this month,\nand from the aerosol maps", BLUE)

box(10.25, 0.9, 3.0, 1.95, "Temperature map", "next month,\n3072 grid points,\ncomputed from the\n48 local latents", "#FFFFFF", edge=INK, lw=1.6)

arrow((3.32, 4.87), (5.08, 4.87))
arrow((3.32, 2.95), (5.08, 2.2), "encoded into the\nlocal latents", tx=-0.1, ty=-0.5)
arrow((3.32, 1.07), (5.08, 1.45))
arrow((7.5, 3.98), (7.5, 2.87), "z2 of this month goes to\nevery local latent", tx=1.75, ty=0.0)
arrow((6.0, 2.87), (6.0, 3.98), "past z2 is read from\nthe past local latents", tx=-1.5, ty=0.0)
arrow((9.02, 1.87), (10.23, 1.87))

ax.text(
    11.3,
    4.87,
    "Red outline: the only step\nthe experiments change.\nThe question in every experiment:\nhow do CO$_2$ and CH$_4$ enter z2?",
    ha="center",
    va="center",
    fontsize=9.8,
    color=RED,
    linespacing=1.4,
)
fig.tight_layout(pad=0.4)
fig.savefig(X / "model_diagram.png", dpi=150)
