# 2026-12-07 — do the gates and the attention weights say what the model does? (item az1)

Question: the global transition with attention was built so that its inside can be read as "which input matters and
how much": one gate per input (0 = closed, 1 = open) and one attention weight per input. Does that reading agree
with what the model does when an input is changed?

Models: the 12 trained models in which CO2 and CH4 pass through the attention (120000 iterations each): six trained
with the aerosol maps, six without. The later models with the ocean timing from FaIR are not part of this, because
there CO2 and CH4 do not pass through the attention.

## What was done

For every model, on the test scenario ssp370 (2015-2100):

1. Read from the trained model along its own rollout: the gate of each CO2 and CH4 input, and the attention weight
   on each (mean over the last 10 years; the weights of all 25 inputs sum to 1, the rest is on z2's own last 5
   months).
2. Four rollouts: inputs as they are; all CO2 inputs held at their January-2015 values; all CH4 inputs held at their
   January-2015 values; both held. "Effect of a gas" = global mean of the last 10 years with the inputs as they
   are, minus the same with that gas held. The rollouts are repeatable: a second rollout with unchanged inputs
   gives the same numbers as the first to two decimals in every model, so the differences are not noise.
3. Physics reference: the 3-layer ocean (FaIR, fitted to NorESM2-LM) driven by each gas alone, as the loader
   computes it for the later models: CO2 +1.58 K and CH4 +0.22 K by the last 10 years of ssp370.

Files: `attention_vs_effect.py` (numbers), `plot_attention_vs_effect.py` (figure), `attention_vs_effect.png`,
`attention_vs_effect_models.csv` (one row per model), `attention_vs_effect_inputs.csv` (one row per model and input).

## Result

| trained | model | CH4 gates closed (of 10, or 6) | attention on CO2 / CH4 inputs | effect of CO2 [K] | effect of CH4 [K] |
|---|---|---|---|---|---|
| with maps | memory, seed 1 | 0 | 0.32 / 0.06 | +2.02 | -0.05 |
| with maps | memory, seed 2 | 10 | 0.39 / 0.00 | +1.40 | +0.05 |
| with maps | memory, log CO2, seed 1 | 0 | 0.33 / 0.06 | +1.54 | -0.02 |
| with maps | memory, log CO2, seed 2 | 10 | 0.34 / 0.00 | +1.78 | +0.01 |
| with maps | memory, link to map, seed 1 | 0 | 0.26 / 0.25 | +1.85 | -1.25 |
| with maps | memory, link to map, seed 2 | 0 | 0.38 / 0.36 | +1.03 | -0.34 |
| without maps | no memory, seed 1 | 0 | 0.49 / 0.16 | +4.39 | -0.43 |
| without maps | memory, seed 1 | 0 | 0.52 / 0.11 | +3.76 | -0.05 |
| without maps | memory, seed 2 | 0 (3 CO2 gates closed) | 0.32 / 0.23 | +1.88 | -0.74 |
| without maps | memory, seed 3 | 0 | 0.31 / 0.03 | +3.53 | +0.06 |
| without maps | memory, log CO2, seed 1 | 0 | 0.34 / 0.37 | +0.89 | -1.05 |
| without maps | memory, log CO2, seed 2 | 0 | 0.30 / 0.11 | +2.97 | -0.11 |
| physics reference | | | | +1.58 | +0.22 |

What it shows:

1. **A closed gate tells the truth, an open gate tells nothing.** In the two models whose CH4 gates are closed
   (0.10 to 0.44), holding CH4 changes the result by 0.05 K or less. In the other ten models all CH4 gates are open
   (0.81 to 0.97), and the effect of CH4 there is anything between +0.06 K and -1.25 K.
2. **The attention weight tells the size of the effect, not its direction.** The five models with the most
   attention on CH4 (0.16 to 0.37) are the five with the largest CH4 effects (0.34 to 1.25 K in size); across the
   12 models the rank agreement between "attention on CH4" and "size of the CH4 effect" is 0.86. But every one of
   those five effects is a cooling, and nothing in the weights says so.
3. **No model has the effect of CH4 right.** The physics reference is a warming of 0.22 K. Seven models give about
   zero, five give a cooling of 0.3 to 1.25 K.
4. **The effect of CO2 depends on the seed.** With the maps it is 1.0 to 2.0 K (reference 1.58 K). Without the maps
   it is 0.9 to 4.4 K. The two models with log CO2 and no maps differ by a factor of three.
5. Inside one model, the inputs with more attention are mostly the inputs whose change moves the next z2 more (rank
   agreement over the 20 CO2 and CH4 inputs: 0.75 to 0.96 in nine models, 0.16 to 0.57 in the three others).

Reading (ours, not tested): in the training scenarios CH4 does not rise together with temperature after 2015 (it
falls in ssp126 and levels off and falls in ssp245) while CO2 and temperature keep rising, so a model can fit them
with a CH4 effect of zero or of the wrong sign. In ssp370 CH4 keeps rising to far above anything in the training
(the model's CH4 input goes from 1.9 to 6.5 in its own units), which turns a small wrong sensitivity into a large
cooling. The CH4 paths of the scenarios are quoted from the scenario definitions; they were not re-read from our
input files for this note.

Limits: one test scenario; "held at 2015" is an input pattern the models never saw (a flat history); the physics
reference contains only CO2 and CH4, while NorESM's ssp370 also has other gases, ozone and aerosols.

## Addition: the effect of one gas depends on what the other gas does

A fourth rollout per model holds both gases at their January-2015 values. With it, the effect of each gas can be
measured twice: with the other gas rising as in ssp370, and with the other gas held. In the physics reference the
two answers are the same, because the ocean's answers to the two gases add up.

Last 10 years of ssp370, kelvin (numbers computed from `gmst_cache/`, scenario `custom-bothfix`):

| trained | model | both held: change over the century | CO2 effect, CH4 rising / held | CH4 effect, CO2 rising / held |
|---|---|---|---|---|
| with maps | memory, seed 1 | +0.47 | +2.02 / +2.26 | -0.05 / +0.19 |
| with maps | memory, seed 2 | +0.79 | +1.40 / +1.36 | +0.05 / +0.01 |
| with maps | memory, log CO2, seed 1 | +0.65 | +1.54 / +1.67 | -0.02 / +0.11 |
| with maps | memory, log CO2, seed 2 | +0.52 | +1.78 / +1.79 | +0.01 / +0.02 |
| with maps | memory, link to map, seed 1 | -0.62 | +1.85 / +3.02 | -1.25 / -0.08 |
| with maps | memory, link to map, seed 2 | +1.15 | +1.03 / +1.39 | -0.34 / +0.02 |
| without maps | no memory, seed 1 | -0.03 | +4.39 / +2.99 | -0.43 / -1.82 |
| without maps | memory, seed 1 | +0.02 | +3.76 / +2.29 | -0.05 / -1.53 |
| without maps | memory, seed 2 | -0.05 | +1.88 / +2.85 | -0.74 / +0.23 |
| without maps | memory, seed 3 | -0.02 | +3.53 / +3.18 | +0.06 / -0.29 |
| without maps | memory, log CO2, seed 1 | +0.06 | +0.89 / +2.62 | -1.05 / +0.67 |
| without maps | memory, log CO2, seed 2 | +0.02 | +2.97 / +3.03 | -0.11 / -0.05 |

What it shows:
- With both gases held, the models trained without the maps stay where they are (-0.05 to +0.06 K over the
  century). So the models do not wander by themselves, and the numbers above are effects of the inputs. The models
  trained with the maps still change by +0.5 to +1.2 K (one by -0.6 K): that is what their aerosol maps do.
- In the two models with closed CH4 gates the answers agree (CO2 +1.40 / +1.36 and +1.78 / +1.79 K): with CH4 shut
  out, CO2 has one effect.
- In most of the others "the effect of CH4" is not one number. It changes by more than 1 K with what CO2 does in
  five models, and in one of them it changes from a cooling of 1.05 K to a warming of 0.67 K.
- The same holds for CO2: in the models without the maps its effect differs by up to 1.7 K between "CH4 rising"
  and "CH4 held".

Reading (ours): in this design all inputs share one set of attention weights that sum to 1, so more weight on one
input means less on the others; the effect of one gas can then not be separated from the level of the other.
