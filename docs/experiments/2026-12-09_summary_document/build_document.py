"""Build the summary document (Word file with figures) that is uploaded to Google Drive as a Google Doc.

Usage: python build_document.py <output.docx> <folder for the downscaled figures>
Needs python-docx and Pillow. All numbers come from the experiment READMEs under docs/experiments/.
"""

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

OUT, IMG = Path(sys.argv[1]), Path(sys.argv[2])
IMG.mkdir(parents=True, exist_ok=True)
E = Path(__file__).resolve().parents[1]

doc = Document()
for s in doc.sections:
    s.left_margin = s.right_margin = Inches(1)
    s.top_margin = s.bottom_margin = Inches(1)
normal = doc.styles["Normal"]
normal.font.name = "Arial"
normal.font.size = Pt(11)
normal.paragraph_format.space_after = Pt(8)
normal.paragraph_format.line_spacing = 1.15
for name in ("Title", "Subtitle", "Heading 1", "Heading 2"):
    doc.styles[name].font.name = "Arial"
    doc.styles[name].font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)

FIG = [0]


def runs(par, text, size=None, italic=False):
    """Add text to a paragraph; **...** marks bold."""
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not part:
            continue
        r = par.add_run(part)
        r.bold = i % 2 == 1
        r.italic = italic
        if size:
            r.font.size = Pt(size)
    return par


def p(text):
    return runs(doc.add_paragraph(), text)


def bullet(text):
    return runs(doc.add_paragraph(style="List Bullet"), text)


def number(text):
    return runs(doc.add_paragraph(style="List Number"), text)


def h1(text):
    doc.add_heading(text, level=1)


def h2(text):
    doc.add_heading(text, level=2)


def formula(text):
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = par.add_run(text)
    r.font.size = Pt(10.5)
    r.bold = True


def figure(rel, caption):
    FIG[0] += 1
    src = E / rel
    im = Image.open(src).convert("RGB")
    if im.width > 2000:
        im = im.resize((2000, round(im.height * 2000 / im.width)), Image.LANCZOS)
    small = IMG / f"fig{FIG[0]:02d}_{src.name}"
    im.save(small, optimize=True)
    doc.add_picture(str(small), width=Inches(6.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    par = doc.add_paragraph()
    runs(par, f"**Figure {FIG[0]}.** {caption}", size=9.5, italic=True)
    par.paragraph_format.space_after = Pt(14)


def table(header, rows, widths=None, size=9.5):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c, text in zip(t.rows[0].cells, header):
        c.paragraphs[0].paragraph_format.space_after = Pt(2)
        runs(c.paragraphs[0], f"**{text}**" if text else "", size=size)
    for row in rows:
        cells = t.add_row().cells
        for c, text in zip(cells, row):
            c.paragraphs[0].paragraph_format.space_after = Pt(2)
            runs(c.paragraphs[0], text, size=size)
    if widths:
        for row in t.rows:
            for c, w in zip(row.cells, widths):
                c.width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


# ---------------------------------------------------------------- title
doc.add_paragraph("Forcing effects in Shan's hierarchical model", style="Title")
doc.add_paragraph("What I tried between 24 November and 9 December 2026, and what it shows", style="Subtitle")
p("Ilija Trajković, 9 December 2026")

# ---------------------------------------------------------------- summary
h1("Summary")
p(
    "The goal is a model that gives the right warming from each forcing (CO₂, CH₄, aerosols) and that predicts an "
    "unseen scenario well because of that. No version I have trained does this yet. The main findings are these."
)
bullet(
    "Shan's model and my attention version follow ssp370 well (yearly error 0.14 to 0.19 K) and fail on "
    "abrupt-4×CO₂. They stay between 1.3 and 1.8 K for 85 years. NorESM2-LM warms to 3.6 K."
)
bullet(
    "In ssp370 these models put 33 to 49 % of the warming of this century on the aerosol maps. A rough forcing "
    "estimate gives 2 to 4 %."
)
bullet(
    "I measured the effect of each gas in twelve attention models. None has CH₄ right. Seven give about zero and "
    "five give a cooling of 0.3 to 1.25 K. The reference is a warming of 0.22 K."
)
bullet(
    "The versions that match abrupt-4×CO₂ match it because I computed the warming from CO₂ and CH₄ beforehand, with "
    "FaIR's three-layer ocean, and gave it to the model as an input. In these versions the model does not learn how "
    "fast or how much the climate warms from CO₂. I treat them as diagnostics, not as results."
)
bullet(
    "With that input, CH₄ warms and almost no warming is left on the aerosols only when two extra NorESM2-LM runs "
    "are added to the training data. In those runs the forcings do not rise together. The size of the CO₂ effect "
    "still differs by 0.65 K between two seeds."
)
p(
    "Two problems are open. First, the model does not learn from historical, ssp126 and ssp245 how fast and how much "
    "temperature answers to CO₂. Second, it cannot separate forcings that rise together in those runs."
)
p("Section 11 has the answers to your questions. Section 12 has my questions for you.")

h2("Words used in this document")
table(
    ["Word", "Meaning"],
    [
        ["z2", "The one global latent of Shan's model. One number per month."],
        ["local latents", "The 48 latents that the decoder turns into the temperature map."],
        [
            "usual runs",
            "historical, ssp126 and ssp245 of NorESM2-LM, first member. The training data of Shan's paper.",
        ],
        [
            "extra runs",
            "Two more NorESM2-LM experiments that some of my models also train on. The first is hist-GHG followed by "
            "ssp245-GHG: greenhouse gases as in historical and ssp245, aerosols kept at 1850. The second is "
            "ssp370-lowNTCF, 2015 to 2054: CO₂ and CH₄ as in ssp370, with cleaner air.",
        ],
        [
            "rollout",
            "The model runs alone for 1027 months (85 years) with the particle filter. It gets the true temperature "
            "only to start, and the forcings for every month.",
        ],
        [
            "the ocean equation",
            "FaIR's three-layer ocean model with seven numbers that I fixed before training. It turns the history of "
            "one gas into global warming in kelvin.",
        ],
        [
            "warming curve",
            "The output of the ocean equation for one gas in one scenario: one value in kelvin for every month.",
        ],
        ["strength", "A number that the model learns and multiplies a warming curve with."],
        [
            "effect of a gas",
            "The warming in kelvin that disappears from an ssp370 rollout when that gas is held at its value of "
            "January 2015. Measured over the last ten years of the rollout.",
        ],
        ["seed", "Same model and same data, different random start of the training."],
    ],
    widths=[1.4, 5.1],
)

# ---------------------------------------------------------------- 1
h1("1. The model, the data and the tests")
h2("The model")
p(
    "I use Shan's code (branch sz_forcing_dev) on NorESM2-LM monthly surface temperature at 3072 HEALPix points. "
    "Figure 1 shows what the model does every month. There are three steps."
)
bullet(
    "**Global step.** z2 of the next month is computed from z2 of the last 5 months and from CO₂ and CH₄. In Shan's "
    "model a small neural network does this. It reads 17 numbers: 5 months of z2, 6 values of CO₂ and 6 values of "
    "CH₄. The six values of a gas cover the last 60 months: the current month, the month before, one value from each "
    "of the ranges 2 to 4, 5 to 11 and 12 to 59 months back, and the month 60 months back."
)
bullet(
    "**Local step.** Each of the 48 local latents is computed from the 48 local latents of the last 5 months, from "
    "z2 of this month, and from the aerosol maps (black carbon and SO₂, summed onto the 48 regions)."
)
bullet("**Decoder.** The temperature map at 3072 points is computed from the 48 local latents.")
p(
    "z2 of the past months is read from the past local latents. Almost all my experiments change only the global "
    "step, that is, how CO₂ and CH₄ enter z2."
)
figure(
    "2026-12-09_summary_document/model_diagram.png",
    "What Shan's model does every month. Grey boxes on the left are given. Blue boxes are computed by the model. "
    "The red outline marks the global step, the part that my experiments change.",
)

h2("The data")
p(
    "Every model trains on the usual runs: historical, ssp126 and ssp245, about 3000 training samples. Some models "
    "also train on the two extra runs. Figure 2 shows all runs."
)
p("There are two test runs.")
bullet(
    "**ssp370.** CO₂ reaches 3.0 times its 1850 level by 2100. The highest CO₂ in the usual runs is 2.1 times "
    "(ssp245 in 2100). CH₄ reaches 3373 ppb, where the highest value in the usual runs is about 2050 ppb. So from "
    "about 2060 on, ssp370 has more CO₂ than anything in the training data, and more CH₄ from about 2030 on."
)
bullet(
    "**abrupt-4×CO₂.** CO₂ jumps to 4 times its 1850 level in the first month and stays there. That is almost twice "
    "the highest CO₂ in training. No model was trained on this run, and I did not use it to choose between designs."
)
figure(
    "2026-12-08_per_gas_with_aerosols/training_runs.png",
    "The NorESM2-LM runs. Each row is one run: CO₂ as a multiple of its 1850 level (blue), CH₄ (orange), SO₂ as the "
    "example for the aerosols (purple) and NorESM's global mean temperature (black). Blue rows: training data of "
    "every model. Orange rows: the two extra runs. Grey rows: the tests. In the blue rows CO₂, CH₄ and the aerosols "
    "all change at the same time. In the orange rows they do not.",
)

h2("The tests")
bullet(
    "**Rollout.** The model starts from the true temperature and then runs alone for 1027 months, for ssp370 and for "
    "abrupt-4×CO₂. I compare its global mean temperature with NorESM."
)
bullet(
    "**Effect of each gas.** Four rollouts of ssp370: as it is, with CO₂ held at its value of January 2015, with "
    "CH₄ held, and with both held. The effect of CO₂ is the mean of the last ten years of the first rollout minus "
    "the same mean of the second."
)
bullet(
    "**Aerosols.** ssp370 with the aerosol maps held at 2015, and NorESM's aerosol-only run hist-aer (section 8)."
)
p(
    "As a reference for the effect of each gas I use the ocean equation alone. For the same question it gives "
    "+1.58 K for CO₂ and +0.22 K for CH₄. This reference is FaIR-type physics fitted to NorESM. It is not a NorESM "
    "experiment, so it is a guide and not the truth."
)

# ---------------------------------------------------------------- 2
h1("2. Shan's model and the attention version (24 November)")
p(
    "I trained Shan's model as it is, and two attention versions. In an attention version the small network of the "
    "global step is replaced by attention over the same 17 inputs. The second attention version also has one "
    "learned gate per input (0 means the input is closed, 1 means open). All three were trained for 200,000 "
    "iterations."
)
table(
    ["Global warming at abrupt-4×CO₂ (K)", "years 1–10", "years 11–20", "years 41–50", "years 76–85"],
    [
        ["NorESM2-LM", "2.68", "3.26", "3.05", "3.59"],
        ["Shan's model", "1.62", "1.78", "1.77", "1.80"],
        ["attention version, no gates", "1.47", "1.45", "1.43", "1.47"],
        ["attention version with gates", "1.28", "1.34", "1.28", "1.35"],
    ],
    widths=[2.5, 1.0, 1.0, 1.0, 1.0],
)
p(
    "All three follow ssp370. The yearly error is 0.19 K for Shan's model and 0.14 K for both attention versions."
)
p(
    "All three fail on abrupt-4×CO₂ in the same way. The first year is right, because the rollout starts from the "
    "truth (1.4 K). After that the models stay at that level while NorESM keeps warming for decades."
)
p(
    "z2 moves during the first five years of the rollout and is constant afterwards. After 60 months of constant "
    "CO₂ all six CO₂ inputs have the same value and no longer change."
)
figure(
    "2026-12-09_summary_document/first_test.png",
    "The first test. Black: NorESM2-LM. Orange: Shan's model. Green: attention version with gates. Left: "
    "abrupt-4×CO₂. Right: ssp370. Both models follow ssp370 and both stay near their starting level at 4×CO₂.",
)

# ---------------------------------------------------------------- 3
h1("3. Longer memory of CO₂ and CH₄ (26 to 28 November)")
p(
    "To let the model look further back than 60 months, I gave the attention version four more inputs per gas: the "
    "mean of the gas over the last 1, 10, 30 and 100 years. That makes 25 inputs instead of 17."
)
bullet(
    "At abrupt-4×CO₂ the first jump is larger, 2.4 K and 1.7 K in two seeds instead of 1.3 K. After the jump the "
    "temperature is constant again."
)
bullet(
    "z2 itself keeps rising for 80 years. But one unit of z2 changes the global temperature by only 0.2 to 0.3 K, "
    "so the rise does not show."
)
bullet("Both seeds ignore the 100-year mean. The two seeds differ by 0.7 K.")
p(
    "This is the closest I came to your suggestion of 240 monthly values. I have not tried 240 single monthly "
    "values (section 12)."
)

# ---------------------------------------------------------------- 4
h1("4. The aerosol maps take over the warming (28 November to 1 December)")
p(
    "I rolled out ssp370 with the aerosol maps held at their 2015 values. If aerosols matter little for the warming "
    "of this century, the rollout should hardly change. Instead the models lose 33 to 49 % of the warming. A rough "
    "forcing estimate of my own gives 2 to 4 % (change from 2015 to 2100: CO₂ +3.73 W/m², CH₄ +0.49 W/m², aerosols "
    "+0.09 to +0.16 W/m²)."
)
p(
    "My reading of why, not tested: in ssp126 and ssp245 the aerosol emissions fall while CO₂ rises, so both tell "
    "the model the same thing. And the aerosol maps reach all 48 local latents directly, while CO₂ reaches them "
    "only through the single number z2."
)
p(
    "I then trained the same models with the aerosol inputs set to zero. All of them still follow ssp370. At "
    "abrupt-4×CO₂ they now warm, but by very different amounts."
)
table(
    ["Trained without aerosol maps", "Warming at abrupt-4×CO₂"],
    [
        ["Shan's model, three seeds", "about 3.0 K in two seeds, a cooling of 0.7 K in the third"],
        ["attention version with gates", "6.4 K"],
        ["attention version with the long means, three seeds", "5, 7 and 10 K"],
        ["NorESM2-LM", "3.6 K at the end"],
    ],
    widths=[3.0, 3.5],
)
p("Four changes did not help:")
bullet("giving CO₂ as its logarithm,")
bullet("a direct link from z2 to the temperature map (the model learned a negative weight for it),")
bullet("a limit on the weight of the sparsity penalty,")
bullet(
    "training length: one run, rolled out from its saved states at 60,000, 80,000, 100,000 and 120,000 iterations, "
    "gives 14, 22, 5 and 5 K."
)
p(
    "So without the aerosol maps the warming does go on CO₂. But the training data stop at 2.1 times the 1850 CO₂ "
    "level, and each training gives a different answer above that. The blue lines in Figure 6 show this for Shan's "
    "model."
)

# ---------------------------------------------------------------- 5
h1("5. Do the gates show the effect of a gas? (7 December)")
p(
    "For twelve attention models from sections 3 and 4 I measured the effect of each gas with the held-gas rollouts "
    "and compared it with the gates and the attention weights (Figure 4)."
)
bullet(
    "**CO₂.** 1.0 to 2.0 K in the six models with aerosol maps, 0.9 to 4.4 K in the six models without. The "
    "reference is 1.58 K."
)
bullet(
    "**CH₄.** No model has it right. Seven give about zero and five give a cooling of 0.3 to 1.25 K. The reference "
    "is a warming of 0.22 K."
)
bullet(
    "A closed CH₄ gate (two models) does mean no CH₄ effect, at most 0.05 K. An open gate tells nothing: the effect "
    "is anywhere between +0.06 and −1.25 K."
)
bullet("The attention weight on CH₄ follows the size of its effect (rank agreement 0.86) but not its sign.")
bullet(
    "With both gases held, the models without aerosol maps stay within 0.06 K. The models with aerosol maps still "
    "change by +0.5 to +1.2 K (one by −0.6 K). That is the warming that sits on the aerosol maps."
)
bullet("In five models the effect of one gas changes by more than 1 K depending on whether the other gas is held.")
p(
    "So gates and attention weights cannot be read as effects. Since then I measure the effect of each forcing in "
    "kelvin with held-gas rollouts."
)
figure(
    "2026-12-07_attention_vs_effect/attention_vs_effect.png",
    "Twelve attention models, one column each. Blue is CO₂, orange is CH₄. Top: the learned gates of the inputs of "
    "that gas (dot: mean, bar: lowest to highest input). Middle: attention weight on the inputs of that gas. "
    "Bottom: the effect of the gas from the held-gas rollouts; the dashed lines are the ocean equation's answer. "
    "'memory' means the long means of section 3, 'log CO₂' means CO₂ given as its logarithm, 'link to map' means "
    "z2 also goes directly to the temperature map. An open gate or a large attention weight tells neither the size "
    "nor the sign of the effect.",
)

# ---------------------------------------------------------------- 6
h1("6. Giving the model the response to CO₂ and CH₄ (1 to 2 December)")
p(
    "The model did not learn how temperature answers to CO₂. So I tried two versions in which part of that answer "
    "is given. Both were trained without aerosol maps."
)
h2("6.1 A formula with two learned numbers")
formula(
    "z2 (next month) = [learned mix of z2 over the last 5 months] + a · ln(CO₂ / CO₂ in 1850) + "
    "b · (√(CH₄ / CH₄ in 1850) − 1)"
)
p("The model learns a and b during training.")
table(
    ["", "a", "b", "4×CO₂, years 1–10", "years 11–20", "years 41–50", "ssp370, years 41–50"],
    [
        ["seed 1", "0.80", "0.50", "3.35", "3.40", "3.41", "1.95"],
        ["seed 2", "0.99", "0.26", "3.66", "3.75", "3.76", "2.36"],
        ["NorESM2-LM", "", "", "2.68", "3.26", "3.05", "1.68"],
    ],
    widths=[1.1, 0.6, 0.6, 1.2, 0.9, 0.9, 1.2],
)
p(
    "The level at 4×CO₂ is now in the right region, and the two seeds are 0.35 K apart instead of several kelvin. "
    "But the full warming is there in year 2, where NorESM needs decades. And ssp370 is 0.3 to 0.7 K too warm in "
    "years 41 to 50. A formula without an ocean cannot give the slow part of the warming."
)

h2("6.2 The ocean equation as input")
p(
    "This is the version I described badly before, so I describe it step by step. Before training, for every "
    "scenario and separately for CO₂ and CH₄:"
)
bullet(
    "The concentration is turned into a forcing with a fixed formula: 5.35 · ln(C / C in 1850) W/m² for CO₂ and "
    "0.036 · (√M − √M in 1850) W/m² for CH₄, with M in ppb."
)
bullet("The forcing is run through FaIR's three-layer ocean with seven fixed numbers. This is the ocean equation.")
bullet(
    "The output is one value in kelvin for every month: the global warming that this gas alone has caused up to "
    "that month. This is the warming curve of that gas (Figure 5, middle column)."
)
p(
    "Every month the model is given the value of the CO₂ warming curve and the value of the CH₄ warming curve of "
    "that month, instead of the concentrations. The global step becomes:"
)
formula(
    "z2 (next month) = [learned mix of z2 over the last 5 months] + strength × (CO₂ value + CH₄ value of that month)"
)
p(
    "An example. In year 5 of abrupt-4×CO₂ the CO₂ warming curve has the value 2.52 K and the CH₄ warming curve "
    "has the value 0 K. Seed 1 learned a strength of 0.285. So in that month the model adds 0.285 × (2.52 + 0) = "
    "0.72 to z2."
)
table(
    ["Given to the model, fixed before training", "Learned in training"],
    [
        [
            "How strongly each gas changes the energy balance (the two forcing formulas).",
            "One strength: how much z2 moves per kelvin of the two warming curves.",
        ],
        [
            "How fast and how much the global temperature answers (the seven ocean numbers; they give an equilibrium "
            "climate sensitivity of 2.22 K and a transient climate response of 1.55 K).",
            "How z2 depends on its own last 5 months.",
        ],
        [
            "With these two, also the share of CO₂ and of CH₄ in the warming.",
            "Everything after z2: the local latents and the temperature map.",
        ],
    ],
    widths=[3.4, 3.1],
)
p(
    "**Where the seven numbers come from.** I fitted them in October to the yearly global mean temperature of "
    "NorESM2-LM: historical 1850 to 2014 and ssp126, ssp245, ssp370 and ssp585 (761 yearly values, with a prior taken from the "
    "841 calibrated FaIR members). Two things follow. The fit has seen the global mean of "
    "ssp370, so ssp370 is not an independent test for this version. The fit has never seen abrupt-4×CO₂."
)
p(
    "In my earlier message I called this \"giving the model the timing from outside\". That was too weak. The input "
    "holds the size of the warming in kelvin as well as the timing. The model only rescales it."
)
figure(
    "2026-12-08_per_gas_with_aerosols/how_ocean_curves_enter_shared.png",
    "How the warming curves are made and used, shown for historical + ssp245. Left: the concentration of the gas, "
    "which Shan's model is given. Middle: the warming curve that the ocean equation computes from it, which the "
    "changed model is given instead. Right: how z2 of the next month is formed. The numbers on the curves are "
    "their values in 2015 and in 2100.",
)
p("Results for three seeds, trained without aerosol maps:")
table(
    [
        "",
        "strength",
        "4×CO₂, years 1–10",
        "years 11–20",
        "years 41–50",
        "ssp370 yearly error",
        "effect of CO₂",
        "effect of CH₄",
    ],
    [
        ["seed 1", "0.285", "2.41", "2.86", "3.02", "0.21", "+1.73", "+0.26"],
        ["seed 2", "0.147", "2.23", "3.70", "3.76", "0.49", "+3.02", "+0.19"],
        ["seed 3", "0.257", "2.33", "3.07", "3.18", "0.20", "+2.02", "+0.24"],
        ["the ocean equation alone", "", "2.31", "2.79", "2.93", "", "+1.58", "+0.22"],
        ["NorESM2-LM", "", "2.68", "3.26", "3.05", "", "", ""],
    ],
    widths=[1.3, 0.7, 0.85, 0.7, 0.7, 0.8, 0.7, 0.75],
    size=9,
)
p(
    "How to read this. The ocean equation alone, given the CO₂ jump, is already close to NorESM: 2.93 K against "
    "3.05 K in years 41 to 50 (dashed line in Figure 7). The models that are given the warming curves lie on or "
    "above that line. So their agreement with NorESM at 4×CO₂ comes from the input. The model did not learn it. "
    "Seed 2 also shows that the one learned strength is not safe: it gives CO₂ almost twice the reference effect."
)
figure(
    "2026-11-26_forcing_memory/gmst_three_variants_both_tests.png",
    "Three versions trained without aerosol maps. Black: NorESM2-LM. Blue: Shan's model (section 4). Orange: the "
    "formula with learned a and b (section 6.1). Green: warming curves as input (section 6.2). Line style and the "
    "number at the end of a line give the seed. Left: abrupt-4×CO₂, first 15 years. Middle: all 85 years. Right: "
    "ssp370. Shan's model reaches a level after five years that depends on the seed. The formula reaches its "
    "final level in year 2. Only the version that is given the warming curves rises slowly like NorESM.",
)
figure(
    "2026-12-08_fair_4xco2_check/fair_4xco2_check.png",
    "abrupt-4×CO₂. Black: NorESM2-LM. Grey dashed: the ocean equation alone, given the same CO₂ jump. Orange: "
    "Shan's model. Green: attention version. Blue: warming curves as input, one strength, no aerosol maps, three "
    "seeds. Pink: warming curves as input, one strength per gas, aerosol inputs and both extra runs, two seeds "
    "(section 9). The blue and pink lines lie close to the dashed line: their agreement with NorESM comes from "
    "the input.",
)

# ---------------------------------------------------------------- 7
h1("7. Aerosol maps back in, and two extra runs (4 to 5 December)")
p(
    "**Every model in sections 7 to 9 is given the warming curves as input. None of them learned how fast or how "
    "much the climate answers to CO₂.** What these sections test is the second problem: can the model split the "
    "warming correctly between CO₂, CH₄ and aerosols."
)
p(
    "With the aerosol maps back in and the usual runs as training data, the problem of section 4 returns. The "
    "models are 1.1 to 1.6 K too cold at 4×CO₂ and put 36 to 70 % of the ssp370 warming on the aerosol maps."
)
p("NorESM2-LM has runs in which the forcings do not move together (orange rows in Figure 2). I added two:")
bullet(
    "**hist-GHG followed by ssp245-GHG** (DAMIP). Greenhouse gases as in historical and ssp245, aerosols kept at "
    "1850. 3012 months, 2279 training samples."
)
bullet(
    "**ssp370-lowNTCF** (AerChemMIP), 2015 to 2054. CO₂ and CH₄ as in ssp370, with cleaner air. 480 months, 372 "
    "training samples. With this run in training, the CO₂ and CH₄ of my test scenario ssp370 are no longer unseen "
    "up to 2054."
)
table(
    [
        "Training data (seeds 1 / 3 / 4)",
        "4×CO₂, years 11–50 (K)",
        "4×CO₂, years 51–85 (K)",
        "ssp370 warming, 2015–24 to 2090–99 (K)",
        "Share of that warming that needs the aerosol maps",
    ],
    [
        ["usual runs", "2.04 / 1.55 / 1.65", "", "2.31 / 2.24 / 5.07", "46 / 36 / 70 %"],
        ["usual runs + greenhouse-gas-only run", "2.99 / 2.90 / 2.74", "", "2.44 / 1.94 / 3.12", "22 / 14 / 29 %"],
        [
            "usual runs + both extra runs",
            "2.90 / 3.00 / 3.39",
            "3.02 / 3.15 / 3.57",
            "1.90 / 2.19 / 2.60",
            "−2 / 15 / 12 %",
        ],
        ["NorESM2-LM", "3.17", "3.51", "2.10", ""],
    ],
    widths=[1.7, 1.2, 1.2, 1.3, 1.1],
    size=9,
)
p(
    "With both extra runs the 4×CO₂ level is within 0.3 K of NorESM in years 11 to 50 and the aerosol maps carry at "
    "most 15 % of the ssp370 warming. With the greenhouse-gas-only run alone the maps still carry 14 to 29 %, and "
    "seed 4 is 1.0 K too warm in ssp370 by 2090 to 2099."
)
p(
    "The model is unchanged in this step. What changed is the training data: it now holds runs in which the causes "
    "are separated."
)
figure(
    "2026-12-04_single_forcing_runs/gmst_before_after_single_forcing.png",
    "Warming curves as input, aerosol maps included. Black: NorESM2-LM. Purple: trained on the usual runs. Green: "
    "usual runs plus the greenhouse-gas-only run. Blue: usual runs plus both extra runs. Line style and the number "
    "at the end of a line give the seed. Trained on the usual runs, the model is more than 1 K too cold at 4×CO₂ "
    "and one seed is 3 K too warm in ssp370. With the extra runs it comes close to NorESM in both tests.",
)

# ---------------------------------------------------------------- 8
h1("8. Aerosols alone (5 to 7 December)")
p(
    "NorESM2-LM has an aerosol-only run, hist-aer (DAMIP, three members): the aerosol emissions change as in the "
    "historical run and the greenhouse gases stay at 1850. It is not in the training data. I rolled the models of "
    "section 7 out from 1929 to 2014 with the historical aerosol maps and with CO₂ and CH₄ held at 1850."
)
bullet(
    "NorESM cools by 0.78 K by 1995 to 2014. The models trained with both extra runs cool in the right direction "
    "until about 1970 and stop cooling after about 1980. In 1995 to 2014 they reach 0.56 of NorESM's cooling."
)
bullet(
    "Trained on the usual runs only, the models reach about a third of NorESM's cooling (0.12 to 0.40 K), and one "
    "seed ends above zero."
)
bullet(
    "I then gave the model one more input: the ocean equation applied to global black carbon and SO₂, each with a "
    "learned strength. The share of NorESM's cooling rises from 0.56 to 0.66."
)
bullet(
    "Sending that input to every local latent instead of z2 adds nothing. I also designed that variant while "
    "looking at this test run, so it could not count as a result anyway."
)
bullet(
    "Over Europe and North America SO₂ has been falling since the 1970s. NorESM stays cold there. The model warms "
    "back."
)
figure(
    "2026-12-05_effect_tests/aerosol_only_slide.png",
    "Aerosols alone, 1929 to 2014. Black: NorESM2-LM hist-aer, mean of three members. Grey band: range of the "
    "three members. Coloured lines: the model with greenhouse gases held at 1850, one line per seed. The 'new "
    "runs' in the panel titles are the two extra runs. Right: temperature change by latitude in 1995 to 2014. "
    "With both extra runs the model follows NorESM's cooling until about 1970 and then stops, while NorESM keeps "
    "cooling. North of 30°N the model cools far too little.",
)

# ---------------------------------------------------------------- 9
h1("9. One strength per gas (7 to 9 December)")
p(
    "With one strength for the sum of the two warming curves, the share of CO₂ and of CH₄ is fixed by the ocean "
    "equation. To let the model decide the share, I gave each gas its own learned strength:"
)
formula(
    "z2 (next month) = [learned mix of z2 over the last 5 months] + strength for CO₂ × CO₂ value + "
    "strength for CH₄ × CH₄ value"
)
p(
    "The table gives the effect of each gas from the held-gas rollouts. The same numbers are drawn in Figure 11. "
    "Several values in one cell are several seeds."
)
table(
    [
        "Aerosol inputs",
        "Training data",
        "Effect of CO₂ (K)",
        "Effect of CH₄ (K)",
        "Change left with both gases held (K)",
        "4×CO₂, years 41–50 (K)",
        "ssp370, years 41–50 (K)",
    ],
    [
        [
            "no",
            "usual runs",
            "+2.00 / +2.68 / +2.70",
            "−0.34 / −0.18 / −0.30",
            "−0.04 / +0.03 / −0.06",
            "3.60 / 4.54 / 4.41",
            "1.59 / 2.74 / 1.91",
        ],
        ["no", "usual + both extra runs", "+1.93", "+0.07", "+0.02", "3.54", "1.85"],
        ["yes", "usual runs", "+1.36 / +1.33", "+0.02 / +0.02", "+0.85 / +1.14", "1.93 / 1.34", "1.90 / 2.06"],
        ["yes", "usual + greenhouse-gas-only run", "+0.77", "+0.01", "+1.36", "3.14", "1.65"],
        ["yes", "usual + ssp370-lowNTCF", "+1.55", "+0.12", "+0.65", "2.26", "1.86"],
        ["yes", "usual + both extra runs", "+1.79 / +2.44", "+0.16 / +0.09", "−0.19 / +0.13", "3.16 / 3.08", "1.66 / 2.00"],
        ["", "reference", "+1.58", "+0.22", "", "3.05", "1.68"],
    ],
    widths=[0.7, 1.4, 1.0, 1.0, 0.9, 0.8, 0.8],
    size=8.5,
)
p(
    "**Usual runs, no aerosol input.** In all three seeds the model learns a negative strength for CH₄ (−0.40, "
    "−0.25, −0.34, against +0.35, +0.32, +0.39 for CO₂). CH₄ then cools by 0.2 to 0.3 K, CO₂ gets too much (2.0 to "
    "2.7 K against 1.58 K), and 4×CO₂ is 0.5 to 1.5 K too warm."
)
p(
    "**This comes from the data, not from the network.** I fitted NorESM's global mean temperature of the usual "
    "runs with the two warming curves by ordinary least squares, with no model involved. A strength of 1 would "
    "mean exactly the ocean equation's answer. The fit gives +1.48 for CO₂ and −2.00 for CH₄. Over 1850 to 2014 "
    "alone it gives +3.81 and −8.49, because the two curves are almost the same there (correlation 0.98). Over "
    "2015 to 2100 it gives +1.27 and −0.62."
)
p(
    "Figure 10 shows where the negative sign comes from. Between about 1950 and 2000 NorESM is colder than the two "
    "gases alone would give: in 1971 to 1980 it is at −0.06 K where the two warming curves give +0.46 K. That gap "
    "is the cooling by aerosols. CH₄ rises steeply in the same decades. A fit that has no aerosol input explains "
    "the missing warming with CH₄. When I add global SO₂ and black carbon curves to the fit, the CH₄ strength "
    "moves to −1.02 (all years) and −0.32 (2015 to 2100). It stays negative."
)
figure(
    "2026-12-07_per_gas_strength/simple_fit_training_data.png",
    "The two training scenarios, global means. Black: NorESM2-LM temperature. Blue: warming from CO₂ alone "
    "according to the ocean equation. Orange: the same for CH₄. Grey dashed: the two together. Between about "
    "1950 and 2000 NorESM is colder than the two gases alone would give.",
)
p(
    "**Aerosol inputs, usual runs.** CH₄ is about zero (+0.02 K) and CO₂ a little low (+1.35 K). But 0.85 to "
    "1.14 K of warming remains when both gases are held. That warming sits on the aerosol maps. 4×CO₂ is 1.1 to "
    "1.7 K too cold."
)
p(
    "**Aerosol inputs, both extra runs (two seeds).** CH₄ warms (+0.16 and +0.09 K against +0.22 K). Almost "
    "nothing is left when both gases are held (−0.19 and +0.13 K). 4×CO₂ is at 3.16 and 3.08 K against 3.05 K. "
    "The effect of CO₂ is +1.79 and +2.44 K, so the two seeds still differ by 0.65 K."
)
p(
    "**One extra run alone is not enough (one seed each).** With only the greenhouse-gas-only run the model matches "
    "4×CO₂ (3.14 K) but gives CO₂ only +0.77 K in ssp370 and leaves 1.36 K on the aerosols. I do not understand "
    "this yet. With only ssp370-lowNTCF the effects are closer (+1.55 and +0.12 K), but 0.65 K is left on the "
    "aerosols and 4×CO₂ is 0.8 K too cold."
)
p(
    "**No aerosol input, both extra runs (one seed).** CH₄ changes from a cooling of 0.3 K to a warming of 0.07 K."
)
figure(
    "2026-12-09_summary_document/effect_of_each_gas.png",
    "The effect of each gas in the models of sections 6.2 and 9. One dot per trained model. Columns: warming from "
    "CO₂, warming from CH₄, change left when both gases are held, and abrupt-4×CO₂ in years 41 to 50. Dashed "
    "lines: the ocean equation's answer (first two columns) and NorESM2-LM (last column). Top row: one learned "
    "strength for both gases. All other rows: one learned strength per gas. Only the bottom row has CH₄ warming, "
    "nothing left on the aerosols and 4×CO₂ matched at the same time.",
)

# ---------------------------------------------------------------- 10
h1("10. Where this leaves the work")
table(
    ["What I tried", "Given to the model from outside", "Outcome", "Kind of step"],
    [
        [
            "Shan's model and the attention version (sections 2, 5)",
            "Nothing",
            "ssp370 followed. 4×CO₂ stays at 1.3 to 1.8 K. A third to a half of the warming sits on the aerosol "
            "maps. CH₄ wrong in all twelve models.",
            "Starting point",
        ],
        [
            "Long means of the gases (section 3)",
            "Inputs built by hand (means over 1 to 100 years)",
            "4×CO₂ still constant after the first jump.",
            "Hand-built input",
        ],
        [
            "No aerosol maps (section 4)",
            "Nothing; the aerosol inputs are removed",
            "4×CO₂ anywhere between −0.7 and 22 K, depending on seed and training length.",
            "Finding about the model and data",
        ],
        [
            "Formula with learned a and b (section 6.1)",
            "The form ln(CO₂) and √CH₄",
            "4×CO₂ at 3.4 to 3.8 K, but reached in year 2.",
            "Physics from outside, numbers learned",
        ],
        [
            "Warming curves as input (section 6.2)",
            "The forcing formulas and all seven ocean numbers",
            "4×CO₂ close to NorESM in two of three seeds. The agreement comes from the input.",
            "Physics from outside, numbers fixed. Diagnostic only.",
        ],
        [
            "The two extra runs (sections 7, 9)",
            "As above, plus training runs with the causes separated",
            "Aerosol maps carry at most 15 % of the warming. CH₄ warms. CO₂ effect differs by 0.65 K between seeds.",
            "Extra data",
        ],
        [
            "One strength per gas (section 9)",
            "As in section 6.2",
            "From the usual runs alone CH₄ cools. A simple fit of the data without any model does the same.",
            "Finding about the data",
        ],
    ],
    widths=[1.6, 1.5, 2.2, 1.2],
    size=9,
)
p("The two open problems, stated once more:")
bullet(
    "**How fast and how much the climate answers to CO₂.** Not learned by any version. Every version that matches "
    "abrupt-4×CO₂ was given that answer."
)
bullet(
    "**Separating forcings that rise together.** Not solved from the usual runs. It works with the two extra runs, "
    "and so far only together with the warming curves as input."
)
p(
    "One rule for all runs from now on: every training is followed by the held-gas rollouts, and I report the "
    "effect of each forcing in kelvin before any prediction score. A run that cannot give these effects is not "
    "used."
)

# ---------------------------------------------------------------- 11
h1("11. Answers to your questions")
p(
    "**\"What do you mean by giving the model the timing from outside, you still trained a model?\"** Yes. It is "
    "Shan's model with attention in the global step, trained as always. Only the input for CO₂ and CH₄ is "
    "different: the model gets the two warming curves of section 6.2 instead of the concentrations, and learns one "
    "strength for them. \"Timing\" was the wrong word, because the curves also hold the size of the warming."
)
p(
    "**Which data for training?** Only NorESM2-LM. historical, ssp126, ssp245 and ssp370 are the files in your "
    "ESMValTool folder on the Mila cluster. I downloaded abrupt-4×CO₂, hist-GHG, ssp245-GHG, ssp370-lowNTCF and "
    "hist-aer myself. No model has been trained on your FaIR dataset."
)
p(
    "**Have you tested on FaIR 4×CO₂?** No model has been trained or tested on FaIR data. The nearest thing is "
    "Figure 7: the ocean equation (FaIR's three-layer ocean with the numbers fitted to NorESM) given the 4×CO₂ "
    "jump, next to NorESM and the models. Shan's model and the attention version stay 1.2 to 1.7 K below it in "
    "years 41 to 50. One point about your FaIR dataset: with CO₂ held at 1200 ppm it warms by 6.60 K after 100 "
    "years on average, where the ocean equation fitted to NorESM gives 3.12 K after 100 years at 4×CO₂. And its "
    "CH₄ only spans 729 to 800 ppb."
)
p(
    "**Inputs of the attention models?** The same 17 inputs as Shan's model: 5 months of z2 and 6 values each of "
    "CO₂ and CH₄ from the last 60 months. As in Shan's code, each of the six values is one month drawn at random "
    "from its range in training, and the mean over its range in validation and testing. The memory variant of "
    "section 3 adds four long means per gas. I have not tried 240 monthly values. The temperature history is 5 "
    "months in every run."
)

# ---------------------------------------------------------------- 12
h1("12. Questions for you")
number(
    "The FaIR test. Did you mean the comparison of Figure 7, or training the models on FaIR data first and moving "
    "to NorESM afterwards? If the second: on your dataset, or on FaIR with the numbers fitted to NorESM?"
)
number("Should the next run be the one with 240 monthly values of CO₂, CH₄ and temperature?")
number(
    "Which help from outside may the thesis use? A physics formula whose numbers are learned in training (section "
    "6.1)? Single-forcing runs in the training data (section 7)? I no longer count physics with numbers fixed "
    "outside training (section 6.2) as a result."
)
number(
    "One version I have not built: the ocean equation inside the model, with its numbers learned in training (the "
    "heat capacities, the heat exchange between the layers and one strength per forcing), the same way a and b are "
    "learned in section 6.1. Then how fast and how much the climate answers to each forcing would be learned from "
    "NorESM, and could be checked with the held-gas rollouts. Is that worth building, or do you expect it to fail "
    "for the same reason as the fit in section 9?"
)
number(
    "Seeds. In most settings one seed in two or three goes wrong, for example the third seed of Shan's model "
    "without aerosol maps, which cools at 4×CO₂. Should I report all seeds, the best of three, or first work on "
    "making the training stable?"
)

# ---------------------------------------------------------------- appendix
h1("Appendix: the ocean equation and where things are")
h2("The seven fixed numbers")
table(
    ["Quantity", "Value"],
    [
        ["Heat capacity of the three ocean layers", "3.60, 14.55, 144.5"],
        ["Heat transfer of the three layers", "1.84, 1.21, 2.29"],
        ["Deep-ocean efficacy", "1.075"],
        ["CO₂ in 1850 (as global mass)", "1.4536 × 10¹⁵ kg"],
        ["CH₄ in 1850", "808.27 ppb"],
        ["Answer to a 4×CO₂ jump after 1 / 2 / 5 / 10 / 20 / 50 / 100 years", "0.87 / 1.80 / 2.52 / 2.72 / 2.82 / 2.95 / 3.12 K"],
    ],
    widths=[3.6, 2.9],
)
p(
    "The values are in FaIR's units. The first three rows hold the seven numbers. The two 1850 levels are needed "
    "in the forcing formulas. The fit is stored in data/fair/cmip6/NorESM2-LM/fits_scenarios/20261026-231257_hist-ssp."
)
h2("Folders")
p(
    "The notes, scripts and figures are in my working copy of branch ilija_thesis under docs/experiments. They are "
    "not pushed yet. Each folder has a README with the full numbers."
)
table(
    ["Section", "Folder"],
    [
        ["2", "2026-11-24_attention_vs_baseline"],
        ["3, 4, 6", "2026-11-26_forcing_memory"],
        ["7", "2026-12-04_single_forcing_runs"],
        ["8", "2026-12-05_effect_tests"],
        ["5", "2026-12-07_attention_vs_effect"],
        ["9", "2026-12-07_per_gas_strength, 2026-12-08_per_gas_with_aerosols"],
        ["Figure 7", "2026-12-08_fair_4xco2_check"],
        ["This document", "2026-12-09_summary_document"],
    ],
    widths=[1.4, 5.1],
)

doc.save(OUT)
print("figures:", FIG[0], "| saved", OUT)
