"""Pictures of the model versions of the FaIR test, drawn as boxes, nodes and arrows.

Five pictures, written next to this file:
    architecture_A_whole_model.png   the whole model and the one box the FaIR test covers
    architecture_B_shan.png          Shan's global step (the baseline; not part of the FaIR test)
    architecture_C_ours.png          our model: the global step until today
    architecture_D_julien.png        Julien's model
    architecture_E_change.png        Julien's model, answering with the change (my addition)

Every size is read from the code: climatem/model/attention_global.py (AttentionTransitionGlobal),
climatem/model/tsdcd_latent_hierarchy_raw.py (TransitionModelGlobal, HierarchicalLatentTSDCD) and
scripts/fair240_train.py. The numbers of learned values were checked by building the modules: 754 (Shan's step),
1114 (attention, 17 inputs), 12362 (attention, 720 inputs). The attention weights in pictures C to E are the
"attention_share" entries in summary.json of the runs trained on all of Julien's paths.

Usage: python docs/experiments/2026-12-11_global_step_240_fair/draw_architecture.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, GREY, LINE = "#1B2B34", "#5F6B73", "#9AA5AB"
TEMP, CO2, CH4 = "#C44536", "#2A7F86", "#7D4E9E"
TINT = {TEMP: "#FBECEA", CO2: "#E6F3F4", CH4: "#F1EAF6"}
NODE = "#2F6F6B"
YELLOW, YELLOW_EDGE, BROWN = "#FFEFB0", "#E0A800", "#7A4F00"
PANEL = "#F3F5F6"

Y0, H = 1.20, 5.85  # bottom and height of the main row of boxes
GH = 1.78  # height of one input group
GROUPS = [(TEMP, 5.27), (CO2, 3.235), (CH4, 1.20)]  # colour and bottom of the three input groups
AX0, AW = 0.3, 3.5  # left edge and width of the input column
MID = Y0 + H / 2


# ------------------------------------------------------------------ small drawing helpers
def rbox(ax, x, y, w, h, fc="white", ec=INK, lw=1.5, r=0.1, z=2):
    ax.add_patch(
        FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, zorder=z)
    )


def halo(ax, x, y, w, h, pad=0.14):
    """Yellow marker behind the part that is new in this picture."""
    rbox(ax, x - pad, y - pad, w + 2 * pad, h + 2 * pad, fc=YELLOW, ec=YELLOW_EDGE, lw=1.4, r=0.14, z=1)


def txt(ax, x, y, s, size=11, weight="normal", color=INK, ha="center", va="center", style="normal", z=6):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, fontstyle=style, zorder=z,
            linespacing=1.3)  # fmt: skip


def arrow(ax, p0, p1, color=INK, lw=2.2, ls="-", z=3, ms=18):
    ax.add_patch(
        FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, ls=ls, zorder=z, shrinkA=0,
                        shrinkB=0)  # fmt: skip
    )


def path_arrow(ax, pts, color=GREY, lw=1.5, ls="--"):
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, ls, color=color, lw=lw, zorder=3)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ms=14)


def node_column(ax, x, yc, n_draw, spacing, r=0.085, dots=False, colour=NODE, square=False):
    """Draws a column of nodes and returns their heights.

    With dots, the middle place shows three dots: more than drawn.
    """
    places = n_draw + (1 if dots else 0)
    ys = []
    for i in range(places):
        y = yc + (i - (places - 1) / 2) * spacing
        if dots and i == places // 2:
            for dy in (-0.055, 0.0, 0.055):
                ax.add_patch(Circle((x, y + dy), 0.014, fc=colour, ec=colour, zorder=5))
            continue
        if square:
            ax.add_patch(Rectangle((x - r, y - r), 2 * r, 2 * r, fc="white", ec=colour, lw=1.3, zorder=5))
        else:
            ax.add_patch(Circle((x, y), r, fc=colour, ec="white", lw=0.8, zorder=5))
        ys.append(y)
    return ys


def wires(ax, x0, ys0, x1, ys1, colour=LINE, lw=0.55, alpha=0.8):
    for a in ys0:
        for b in ys1:
            ax.plot([x0, x1], [a, b], "-", color=colour, lw=lw, alpha=alpha, zorder=2)


def canvas(title, strip, new=True):
    fig = plt.figure(figsize=(16, 9), dpi=140)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    txt(ax, 0.3, 8.62, title, size=19, weight="bold", ha="left")
    rbox(ax, 0.3, 7.86, 15.4, 0.46, fc=YELLOW if new else PANEL, ec=YELLOW_EDGE if new else LINE, lw=1.2, r=0.08)
    txt(ax, 0.5, 8.09, strip, size=12.5, ha="left", color=BROWN if new else INK, weight="bold")
    return fig, ax


def save(fig, name):
    fig.savefig(HERE / name)
    plt.close(fig)
    print("wrote", HERE / name)


# ------------------------------------------------------------------ the input column, shared by pictures B to E
def inputs(ax, kind):
    old = ["60", "12-59*", "5-11*", "2-4*", "1", "0"]
    new = ["239", "238", "237", "· · ·", "2", "1", "0"]
    if kind == "old":
        spec = [
            ("TEMPERATURE of the last 5 months", ["5", "4", "3", "2", "1"], "each box: how many months ago",
             "(real model: the global latent z2)"),
            ("CO2: 6 values from the last 5 years", old, "each box: how many months ago", "(0 = this month;  * see the note below)"),
            ("CH4: 6 values from the last 5 years", old, "each box: how many months ago", "(0 = this month;  * see the note below)"),
        ]
    else:
        spec = [
            ("TEMPERATURE of the last 240 months", ["240", "239", "238", "· · ·", "3", "2", "1"],
             "one box for each month: how many months ago", "(20 years; real model: the global latent z2)"),
            ("CO2 of the last 240 months", new, "one box for each month: how many months ago", "(0 = this month)"),
            ("CH4 of the last 240 months", new, "one box for each month: how many months ago", "(0 = this month)"),
        ]  # fmt: skip
    for (colour, y0), (head, labels, cap, cap2) in zip(GROUPS, spec):
        rbox(ax, AX0, y0, AW, GH, fc=TINT[colour], ec=colour, lw=1.6)
        txt(ax, AX0 + AW / 2, y0 + GH - 0.3, head, size=10.8, weight="bold", color=colour)
        n, gap = len(labels), 0.05
        w = (AW - 0.3 - gap * (n - 1)) / n
        for i, lab in enumerate(labels):
            x = AX0 + 0.15 + i * (w + gap)
            ax.add_patch(Rectangle((x, y0 + 0.72), w, 0.48, fc="white", ec=colour, lw=1.5, zorder=4))
            txt(ax, x + w / 2, y0 + 0.96, lab, size=8.6 if len(lab) > 3 else 10.5, color=colour, weight="bold")
        txt(ax, AX0 + AW / 2, y0 + (0.47 if cap2 else 0.38), cap, size=9.5, color=GREY)
        if cap2:
            txt(ax, AX0 + AW / 2, y0 + 0.2, cap2, size=9.2, color=GREY, style="italic")
    if kind == "old":
        txt(ax, AX0, 0.74, "* 12-59 means one value from 12 to 59 months ago: a random month of these in training, their average in tests",
            size=9.3, color=GREY, ha="left")  # fmt: skip


def group_mid(k):
    return GROUPS[k][1] + GH / 2


# ------------------------------------------------------------------ picture A: the whole model
def whole_model():
    fig, ax = canvas(
        "Picture A. The whole model, and the one box all of this is about",
        "Julien's proposal and my addition change only the yellow box. Everything else stays as it is.",
    )
    lx, rx, w = 0.9, 12.0, 3.3
    cx, cw = 6.2, 3.6
    g_y, l_y = 6.11, 4.0  # heights of the global row and of the local row
    txt(ax, lx + w / 2, 7.35, "THE LAST 5 MONTHS  (known)", size=11.5, weight="bold", color=GREY)
    txt(ax, rx + w / 2, 7.35, "NEXT MONTH  (predicted)", size=11.5, weight="bold", color=GREY)
    rows = [(g_y - 0.75, 1.5, "global latent z2", "1 number per month"),
            (l_y - 0.625, 1.25, "48 local latents", "48 numbers per month"),
            (1.0, 1.25, "temperature map", "3072 grid points per month")]  # fmt: skip
    for y, h, a, b in rows:
        for x in (lx, rx):
            rbox(ax, x, y, w, h, fc=PANEL, ec=INK)
            txt(ax, x + w / 2, y + h - 0.4, a, size=13, weight="bold")
            txt(ax, x + w / 2, y + h - 0.8, b, size=10.5, color=GREY)
            if a.startswith("global"):
                txt(ax, x + w / 2, y + 0.32, "training pushes it to equal the\nglobal mean temperature", size=8.8,
                    color=GREY, style="italic")  # fmt: skip
    # reading the maps (left) and writing the map (right)
    arrow(ax, (lx + w / 2, 2.25), (lx + w / 2, l_y - 0.625))
    txt(ax, lx + w / 2 + 0.15, 2.82, "encoder: map to latents", size=10, color=GREY, ha="left")
    arrow(ax, (lx + w / 2, l_y + 0.625), (lx + w / 2, g_y - 0.75))
    txt(ax, lx + w / 2 + 0.15, 5.0, "second encoder", size=10, color=GREY, ha="left")
    arrow(ax, (rx + w / 2, l_y - 0.625), (rx + w / 2, 2.25))
    txt(ax, rx + w / 2 + 0.15, 2.82, "decoder: latents to map", size=10, color=GREY, ha="left")
    # the two steps
    halo(ax, cx, g_y - 0.6, cw, 1.2)
    rbox(ax, cx, g_y - 0.6, cw, 1.2, fc="white", ec=INK, lw=2.0)
    txt(ax, cx + cw / 2, g_y + 0.2, "GLOBAL STEP", size=14, weight="bold")
    txt(ax, cx + cw / 2, g_y - 0.25, "predicts z2 of next month", size=10.5, color=GREY)
    rbox(ax, cx, l_y - 0.6, cw, 1.2, fc="white", ec=INK, lw=2.0)
    txt(ax, cx + cw / 2, l_y + 0.2, "LOCAL STEP", size=14, weight="bold")
    txt(ax, cx + cw / 2, l_y - 0.25, "predicts the 48 local latents of next month", size=10.5, color=GREY)
    arrow(ax, (lx + w, g_y), (cx - 0.14, g_y))
    arrow(ax, (cx + cw + 0.14, g_y), (rx, g_y))
    arrow(ax, (lx + w, l_y), (cx, l_y))
    txt(ax, (lx + w + cx) / 2, l_y + 0.2, "through the", size=9.3, color=GREY)
    txt(ax, (lx + w + cx) / 2, l_y - 0.22, "learned graph", size=9.3, color=GREY)
    arrow(ax, (cx + cw, l_y), (rx, l_y))
    arrow(ax, (rx + 0.6, g_y - 0.75), (cx + cw, l_y + 0.45), lw=1.8)
    txt(ax, 10.2, 5.15, "z2 of next month", size=9.5, color=GREY)
    # what comes in from outside
    rbox(ax, cx + 0.2, 7.3, cw - 0.4, 0.42, fc=TINT[CO2], ec=CO2, lw=1.5, r=0.08)
    txt(ax, cx + cw / 2, 7.51, "CO2 and CH4: global numbers", size=10.5, weight="bold", color=CO2)
    arrow(ax, (cx + cw / 2, 7.3), (cx + cw / 2, g_y + 0.74), color=CO2, lw=1.8, ms=14)
    rbox(ax, cx + 0.2, 2.48, cw - 0.4, 0.42, fc=TINT[CH4], ec=CH4, lw=1.5, r=0.08)
    txt(ax, cx + cw / 2, 2.69, "aerosol maps: black carbon, SO2", size=10.5, weight="bold", color=CH4)
    arrow(ax, (cx + cw / 2, 2.9), (cx + cw / 2, l_y - 0.6), color=CH4, lw=1.8, ms=14)
    # the note on the FaIR test
    rbox(ax, 4.75, 0.35, 6.5, 1.45, fc=YELLOW, ec=YELLOW_EDGE, lw=1.4)
    txt(ax, 8.0, 1.44, "The FaIR test is only the yellow box.", size=12, weight="bold", color=BROWN)
    txt(ax, 8.0, 0.86, "FaIR has no maps. So FaIR's global temperature takes the place of z2.\n"
        "Pictures B to E show what is inside the box.", size=10.5, color=BROWN)  # fmt: skip
    save(fig, "architecture_A_whole_model.png")


# ------------------------------------------------------------------ picture B: Shan's global step
def shan():
    fig, ax = canvas(
        "Picture B. Shan's global step (the baseline)",
        "The starting point: three small networks. No attention. Not part of the FaIR test.",
        new=False,
    )
    inputs(ax, "old")
    # the two gas networks: 6 values -> 16 nodes -> 8 nodes
    for k, colour, name in ((1, CO2, "CO2"), (2, CH4, "CH4")):
        yc = group_mid(k)
        src = [yc + (i - 2.5) * 0.2 for i in range(6)]
        a = node_column(ax, 4.85, yc, 6, 0.2, dots=True, colour=colour)
        b = node_column(ax, 6.05, yc, 8, 0.185, colour=colour)
        wires(ax, AX0 + AW, src, 4.85, a, colour=colour)
        wires(ax, 4.85, a, 6.05, b, colour=colour)
        txt(ax, 4.85, yc + 0.84, "16 nodes", size=9.5, color=colour, weight="bold")
        txt(ax, 6.05, yc + 0.84, "8 nodes", size=9.5, color=colour, weight="bold")
        arrow(ax, (6.05 + 0.1, yc), (7.05, yc), color=colour, lw=1.8, ms=14)
    arrow(ax, (AX0 + AW, group_mid(0)), (7.05, group_mid(0)), color=TEMP, lw=1.8, ms=14)
    txt(ax, 5.45, group_mid(0) + 0.22, "5 numbers, as they are", size=9.5, color=TEMP, weight="bold")
    # the 21 numbers side by side
    txt(ax, 7.8, 7.35, "21 numbers side by side", size=11, weight="bold")
    for (colour, y0), lab in zip(GROUPS, ("5\nfrom the\ntemperature", "8\nfrom the\nCO2 network", "8\nfrom the\nCH4 network")):
        rbox(ax, 7.05, y0, 1.5, GH, fc=TINT[colour], ec=colour, lw=1.6)
        txt(ax, 7.8, y0 + GH / 2, lab, size=10.5, color=colour, weight="bold")
    # the last network: 21 -> 8 -> 8 -> 1
    src = [1.7 + i * 0.6 for i in range(9)]
    a = node_column(ax, 9.9, MID, 8, 0.3, r=0.1)
    b = node_column(ax, 11.2, MID, 8, 0.3, r=0.1)
    o = node_column(ax, 12.4, MID, 1, 0.3, r=0.12)
    wires(ax, 8.55, src, 9.9, a)
    wires(ax, 9.9, a, 11.2, b)
    wires(ax, 11.2, b, 12.4, o)
    for x, lab in ((9.9, "8 nodes"), (11.2, "8 nodes"), (12.4, "1 node")):
        txt(ax, x, MID + 1.4, lab, size=10, weight="bold", color=NODE)
    txt(ax, 10.55, MID - 1.45, "last network", size=9.5, color=GREY)
    arrow(ax, (12.52, MID), (13.3, MID))
    rbox(ax, 13.3, MID - 0.9, 2.4, 1.8, fc=PANEL, ec=INK, lw=2.0)
    txt(ax, 14.5, MID + 0.55, "ANSWER", size=10.5, weight="bold", color=NODE)
    txt(ax, 14.5, MID + 0.05, "temperature\nof next month", size=12.5, weight="bold")
    txt(ax, 14.5, MID - 0.6, "(real model: z2 of next month)", size=9, color=GREY, style="italic")
    ax.add_patch(Circle((8.9, 0.74), 0.085, fc=NODE, ec="white", zorder=5))
    txt(ax, 9.08, 0.74, "one node: adds up its inputs, each multiplied by a learned weight",
        size=9.3, color=GREY, ha="left")  # fmt: skip
    txt(ax, 15.7, 0.3, "Learned numbers in total: 754   (CO2 network 248, CH4 network 248, last network 257, "
        "and 1 for the uncertainty of the answer)", size=10.5, weight="bold", ha="right")  # fmt: skip
    save(fig, "architecture_B_shan.png")


# ------------------------------------------------------------------ pictures C, D, E: the attention step
def attention_step(name, title, strip, kind, marked, shares, share_note, total, change):
    fig, ax = canvas(title, strip)
    n = "17" if kind == "old" else "720"
    b_x, b_w, c_x, c_w, d_x, d_w, e_x, e_w = 4.15, 2.5, 7.05, 3.1, 10.55, 2.7, 13.65, 1.95
    if marked == "steps":
        halo(ax, b_x, Y0, d_x + d_w - b_x, H)
    elif marked == "inputs":
        halo(ax, AX0, Y0, AW, H)
    elif marked == "end":
        halo(ax, e_x, 3.3, e_w, Y0 + H - 3.3)
    inputs(ax, kind)
    for k in range(3):
        arrow(ax, (AX0 + AW, group_mid(k)), (b_x, group_mid(k)), color=GROUPS[k][0], lw=2.0, ms=15)

    # ---- step 1: every number becomes a list of 16 numbers
    rbox(ax, b_x, Y0, b_w, H)
    bm = b_x + b_w / 2
    txt(ax, bm, Y0 + H - 0.3, "STEP 1", size=10.5, weight="bold", color=NODE)
    txt(ax, bm, Y0 + H - 0.88, "Every number becomes\na list of 16 numbers", size=13, weight="bold")
    ax.add_patch(Rectangle((b_x + 0.18, 5.22), 0.5, 0.36, fc="white", ec=INK, lw=1.3, zorder=4))
    txt(ax, b_x + 0.43, 5.4, "0.82", size=8.5, weight="bold")
    arrow(ax, (b_x + 0.72, 5.4), (b_x + 0.95, 5.4), lw=1.4, ms=10)
    for i in range(16):
        ax.add_patch(Rectangle((b_x + 0.98 + i * 0.084, 5.31), 0.07, 0.18, fc=NODE, ec="none", zorder=4))
    txt(ax, b_x + 0.2, 4.2, "The list carries:\n•  the value\n•  what it is: temperature,\n    CO2 or CH4\n•  which month it is from",
        size=10.5, ha="left")  # fmt: skip
    txt(ax, bm, 2.85, f"{n} numbers  →  {n} lists", size=11.5, weight="bold")
    learned = "368" if kind == "old" else "11,616"
    if marked == "inputs":
        rbox(ax, b_x + 0.12, 1.27, b_w - 0.24, 0.66, fc=YELLOW, ec=YELLOW_EDGE, lw=1.0, r=0.06, z=3)
    txt(ax, bm, 1.6, f"learned numbers: {learned}\n(96 for the three kinds,\n16 for each of the {n} inputs)", size=8.8,
        color=BROWN if marked == "inputs" else GREY, weight="bold" if marked == "inputs" else "normal")  # fmt: skip
    arrow(ax, (b_x + b_w, MID), (c_x, MID))

    # ---- step 2: attention
    rbox(ax, c_x, Y0, c_w, H)
    cm = c_x + c_w / 2
    txt(ax, cm, Y0 + H - 0.3, "STEP 2: ATTENTION", size=10.5, weight="bold", color=NODE)
    txt(ax, cm, Y0 + H - 0.88, "One weighted average\nof all the lists", size=13, weight="bold")
    txt(ax, cm, 5.15, "A learned 'question' gives every\ninput a weight. All weights\ntogether are 100 %. The lists are\naveraged with these weights.",
        size=10.5)  # fmt: skip
    txt(ax, c_x + 0.2, 4.4, "Weights after training on FaIR", size=9.5, weight="bold", ha="left")
    txt(ax, c_x + 0.2, 4.17, f"{share_note}:", size=9.2, color=GREY, ha="left")
    for i, (label, colour, value, text) in enumerate(shares):
        y = 3.85 - i * 0.27
        txt(ax, c_x + 0.2, y, label, size=9.3, color=colour, ha="left", weight="bold")
        length = max(0.02, 0.75 * value)
        ax.add_patch(Rectangle((c_x + 1.22, y - 0.075), length, 0.15, fc=colour, ec="none", zorder=4))
        txt(ax, c_x + 1.22 + length + 0.07, y, text, size=9.3, color=colour, ha="left", weight="bold")
    txt(ax, cm, 2.85, f"{n} lists  →  1 list of 16 numbers", size=11.5, weight="bold")
    txt(ax, cm, 2.25, "The inputs do not look at each other.\nOne question looks at all of them.", size=9, color=GREY,
        style="italic")  # fmt: skip
    txt(ax, cm, 1.55, "learned numbers: 528\n(the question: 16, two tables of 16 x 16)", size=8.8, color=GREY)
    arrow(ax, (c_x + c_w, MID), (d_x, MID))

    # ---- step 3: the small network 16 -> 8 -> 8 -> 1
    rbox(ax, d_x, Y0, d_w, H)
    dm = d_x + d_w / 2
    txt(ax, dm, Y0 + H - 0.3, "STEP 3", size=10.5, weight="bold", color=NODE)
    txt(ax, dm, Y0 + H - 0.88, "A small network\nmakes the answer", size=13, weight="bold")
    xs = [d_x + 0.4, d_x + 1.1, d_x + 1.8, d_x + 2.4]
    yc = 4.35
    i0 = node_column(ax, xs[0], yc, 6, 0.24, r=0.07, dots=True, square=True)
    a = node_column(ax, xs[1], yc, 8, 0.2)
    b = node_column(ax, xs[2], yc, 8, 0.2)
    o = node_column(ax, xs[3], yc, 1, 0.2, r=0.11)
    wires(ax, xs[0] + 0.07, i0, xs[1], a)
    wires(ax, xs[1], a, xs[2], b)
    wires(ax, xs[2], b, xs[3], o)
    for x, lab in zip(xs, ("the 16\nnumbers", "8\nnodes", "8\nnodes", "1\nnode")):
        txt(ax, x, 5.5, lab, size=8.8, weight="bold", color=NODE)
    txt(ax, dm, 2.85, "1 list  →  1 number", size=11.5, weight="bold")
    txt(ax, dm, 1.6, "learned numbers: 217", size=8.8, color=GREY)

    # ---- the answer
    em = e_x + e_w / 2
    if not change:
        arrow(ax, (xs[3] + 0.11, yc), (e_x, yc))
        rbox(ax, e_x, yc - 0.95, e_w, 1.9, fc=PANEL, ec=INK, lw=2.0)
        txt(ax, em, yc + 0.62, "ANSWER", size=10.5, weight="bold", color=NODE)
        txt(ax, em, yc + 0.1, "temperature\nof next month", size=12.5, weight="bold")
        txt(ax, em, yc - 0.6, "(real model:\nz2 of next month)", size=8.8, color=GREY, style="italic")
        top = yc + 0.95
    else:
        arrow(ax, (xs[3] + 0.11, yc), (e_x, yc))
        rbox(ax, e_x, yc - 1.05, e_w, 1.6, fc="white", ec=BROWN, lw=2.0)
        txt(ax, em, yc + 0.25, "NEW", size=10.5, weight="bold", color=BROWN)
        txt(ax, em, yc - 0.35, "the network gives\nthe change\nin one month", size=10.8, weight="bold")
        plus = (e_x + 0.6, 5.6)
        arrow(ax, (plus[0], yc + 0.55), (plus[0], plus[1] - 0.2), lw=1.8, ms=13)
        ax.add_patch(Circle(plus, 0.2, fc="white", ec=BROWN, lw=2.0, zorder=5))
        txt(ax, plus[0], plus[1] - 0.01, "+", size=16, weight="bold", color=BROWN)
        ax.add_patch(Rectangle((e_x + 1.25, plus[1] - 0.22), 0.44, 0.44, fc="white", ec=TEMP, lw=1.5, zorder=4))
        txt(ax, e_x + 1.47, plus[1], "1", size=10.5, color=TEMP, weight="bold")
        arrow(ax, (e_x + 1.25, plus[1]), (plus[0] + 0.2, plus[1]), color=TEMP, lw=1.8, ms=13)
        txt(ax, e_x + 1.3, plus[1] - 0.44, "last month's\ntemperature", size=8.3, color=TEMP, weight="bold")
        arrow(ax, (plus[0], plus[1] + 0.2), (plus[0], 6.12), lw=1.8, ms=13)
        rbox(ax, e_x, 6.12, e_w, 0.93, fc=PANEL, ec=INK, lw=2.0)
        txt(ax, em, 6.86, "ANSWER", size=9.5, weight="bold", color=NODE)
        txt(ax, em, 6.45, "temperature\nof next month", size=11, weight="bold")
        top = 7.05
    # in a long run the answer is fed back in
    path_arrow(ax, [(em + 0.5, top), (em + 0.5, 7.45), (2.05, 7.45), (2.05, 7.05)])
    txt(ax, 8.6, 7.62, "In a 100-year run every answer goes back in as the newest temperature: 1,200 answers in a row.",
        size=9.8, color=GREY, style="italic")  # fmt: skip
    txt(ax, 15.7, 0.3, total, size=10.5, weight="bold", ha="right")
    save(fig, name)


whole_model()
shan()
attention_step(
    "architecture_C_ours.png",
    "Picture C. Our model: the global step until today",
    "Changed against picture B: the three small networks are gone. Steps 1 to 3 take their place. What goes in is the same.",
    "old", "steps",
    [("temperature", TEMP, 0.912, "91 %"), ("CO2", CO2, 0.083, "8 %"), ("CH4", CH4, 0.005, "0.5 %")],
    "(one training)",
    "Learned numbers in total: 1,114   (368 + 528 + 217, and 1 for the uncertainty of the answer)",
    False,
)  # fmt: skip
attention_step(
    "architecture_D_julien.png",
    "Picture D. Julien's model",
    "Changed against picture C: only what goes in. 17 numbers become 720. Steps 1 to 3 are built the same way.",
    "240", "inputs",
    [("temperature", TEMP, 0.998, "99.6 to 99.9 %"), ("CO2", CO2, 0.002, "0.1 to 0.3 %"), ("CH4", CH4, 0.0003, "below 0.1 %")],
    "(three trainings)",
    "Learned numbers in total: 12,362   (11,616 + 528 + 217, and 1 for the uncertainty of the answer)",
    False,
)  # fmt: skip
attention_step(
    "architecture_E_change.png",
    "Picture E. Julien's model, answering with the change (my addition)",
    "Changed against picture D: only the end. The network gives the change, last month's temperature is added. Julien did not ask for this.",
    "240", "end",
    [("temperature", TEMP, 0.02, "1 to 3 %"), ("CO2", CO2, 0.975, "96 to 99 %"), ("CH4", CH4, 0.01, "about 1 %")],
    "(three trainings)",
    "Learned numbers in total: 12,362   (the same as in picture D)",
    True,
)  # fmt: skip
