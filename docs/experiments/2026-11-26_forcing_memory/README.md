# 2026-11-26 — forcing-memory inputs ("a1"): abrupt-4xCO2 rollout

**Question.** Baseline, A and B2 (24 Nov) all step once in abrupt-4xCO2 and then stay flat, because CO2 reaches the
global transition only through six values from the last 60 months. Does giving the model inputs that summarise the
whole forcing history let it keep warming?

**Change (opt-in, `data_params.global_memory_years = [1, 10, 30, 100]`).** For CO2 and CH4, four extra inputs per
month: exponentially weighted running means with time constants 1, 10, 30 and 100 years
(m_t = m_{t-1} + (x_t - m_{t-1}) / (12 T), started at the first month of the record; SSP samples carry all of
historical, abrupt-4xCO2 the first 60 months of historical as in Shan's setup). They never exceed the largest CO2 seen,
so 4xCO2 extrapolates no further than CO2 itself. Appended after the six lag values; the gated attention gets 25
tokens instead of 17 (`CO2 mem30y` ...), the MLP baseline's co2_net/ch4_net take 10 values instead of 6.
Code: `climatem/data_loader/{cmip6_dataset,causal_datamodule}.py`, `climatem/model/{tsdcd_latent_hierarchy_raw,
attention_global}.py`, `scripts/{main_picabu,rollout_bf}.py`. Defaults reproduce the old behaviour.

**Run.** B2 config + memory (`configs/attention_B_mem.json`), 120k iterations (the 24 Nov runs: 180-200k), job
11915690, 5 h 08 on an RTX 8000 (~0.16 s/it, twice the 24 Nov rate). Final readout `readouts/`: CO2 mem30y is the
most-attended CO2 token (0.034), lag0 the least (0.021); gates hardly moved (CO2 0.94-0.95, CH4 mem30y 0.84 lowest).

**abrupt-4xCO2 rollout (NorESM2-LM r1i1p1f1, held out; same filter and forcing files as 24 Nov)** —
`rollouts_4xco2/`, decade means of the global-mean anomaly vs piControl [K]:

| | years 1-10 | 11-20 | 41-50 | annual RMSE |
|---|---|---|---|---|
| NorESM2-LM | 2.68 | 3.26 | 3.05 | |
| baseline (24 Nov) | 1.62 | 1.78 | 1.77 | 1.53 |
| A (24 Nov) | 1.47 | 1.45 | 1.43 | 1.83 |
| B2 (24 Nov) | 1.28 | 1.34 | 1.28 | 1.95 |
| **B2 + memory** | **2.40** | **2.47** | **2.48** | **0.84** |

Year by year, B2+memory: 2.15 (y1), 2.41 (y2), then 2.4-2.5 for the remaining 83 years; truth 1.43, 2.03, 2.37, 2.9
(y4), 3.1 (y10), 3.5-3.65 (y60-85). So the immediate response is now about the right size (the first 3 years match),
but the slow rise is still missing: from year 4 on the prediction is flat 0.6-1.2 K below the truth.

**What the memory inputs did in the rollout** (`shan_plot_B2mem.png`): the fed CO2 100-year average climbs from
-1.1 to 15.6 normalised units over the 85 years (correct: the memory starts at pre-industrial and relaxes toward the
4x level); the global latent jumps 3.1 -> 3.7 in the first five years and then drifts 3.7 -> 3.9 over 85 years. The
drift is real but far too small to show in the decoded temperature.

**Reading (mine).** The model used the memory inputs to size the step, not to continue the warming: in the training
data the memories rise together with CO2, so they carry no separate signal about delayed warming (the caveat stated
before the run). An in-range check (ssp370, job 11920700) and the baseline+memory run (job 11915691, rollout 11920701)
are pending; one run per variant, no seeds, so the size of the step gain (1.3 -> 2.4 K) is not yet separated from
run-to-run variation.

**ssp370 in-range rollout (job 11920700, same setup as 24 Nov)** — `rollouts_ssp370/`, decade means [K]:

| | y1-10 | y21-30 | y41-50 | y61-70 | y76-85 | trend [K/decade] | annual RMSE |
|---|---|---|---|---|---|---|---|
| NorESM2-LM | 0.81 | 1.18 | 1.68 | 2.41 | 2.92 | 0.29 | |
| B2 (24 Nov) | 0.78 | 1.26 | 1.78 | 2.36 | 2.87 | 0.28 | 0.14 |
| **B2 + memory** | 0.80 | 1.16 | 1.71 | 2.63 | **3.41** | 0.35 | 0.23 |

In range the memory run tracks the truth for the first 50 years and then warms too fast: +0.5 K by 2091-2100, trend
0.35 vs 0.29 K/decade (B2 0.28). Same direction as the 4xCO2 result: the run is more sensitive to CO2 at high
concentrations, without a delayed component. One run, no seeds.

## Update 2026-11-28: second seed, baseline, and a probe of the trained transitions

**Second seed of B2 + memory (seed 2, job 11921367, 120k).** abrupt-4xCO2 decade means 1.67 / 1.69 / 1.71 K
(seed 1: 2.40 / 2.47 / 2.48; truth 2.68 / 3.26 / 3.05), RMSE 1.59 (seed 1: 0.84). ssp370: 0.96 / 1.95 / 2.54 / 3.06 K
for y1-10 / 41-50 / 61-70 / 76-85 (truth 0.81 / 1.68 / 2.41 / 2.92), trend 0.28 K/decade (truth 0.29), RMSE 0.22.
Two seeds of the same setup are 0.7 K apart on the 4xCO2 step, so the step gain reported above is not established.
The shape is identical in every run: a step in years 1-2, then flat.

**Baseline + memory (job 11915691)** crashed with KL = NaN after its 100k checkpoint (the baseline config has no
`sparsity_mu_max`); the rollout from the 100k checkpoint predicts 0.26 / 0.25 / 0.01 K, i.e. the model was already
broken there. No usable baseline+memory result yet; rerun with the mu cap.

**Probe of the two trained global transitions** (z2 history held fixed, CH4 at pre-industrial, CO2 inputs set by
hand; output = predicted next z2, in latent units):

| | seed 1 | seed 2 |
|---|---|---|
| move of z2 for pre-industrial -> ssp245-2100 inputs (in range) | +0.25 | +0.23 |
| move for 4xCO2 inputs at month 1 / 60 / 1020 | +1.05 / +1.93 / +2.07 | +0.44 / +1.43 / +1.83 |
| same, relative to the in-range move | 4.1 / 7.6 / 8.2 x | 1.9 / 6.3 / 8.0 x |
| sum of one-input-at-a-time moves at month 1020 vs the joint move | +10.4 vs +2.07 | +5.0 vs +1.83 |
| in range: sum of single moves vs joint | +0.28 vs +0.25 | +0.27 vs +0.23 |

Reading: (1) the transitions of the two seeds agree on the CO2 response once it is scaled by their own in-range
response (8.2x vs 8.0x), so the seed gap in kelvin does not come from the transition's CO2 pathway. (2) Out of range
the response saturates: each input alone would move z2 by 1 unit, all together only by 2; in range the moves add up.
4xCO2 is 27.8 normalised units against a training maximum near 10. (3) The memory inputs do what they were built for
on the latent: z2 keeps rising after year 5 (+0.28 seed 1, +0.34 seed 2 over 80 years; old B2 +0.02), but 1 latent
unit decodes to only 0.2-0.3 K of global mean after year 5, so the temperature stays flat. mem100y contributes
almost nothing in either seed.

**Where the seed gap sits:** in the first five years seed 1's z2 rises +0.44 and its global mean +1.05 K; seed 2's z2
rises +0.97 and its global mean only +0.38 K. The opposite ordering says the gap is in how the latents are decoded
to temperature (and in the local latents driven from z2), not in the forcing response. Consistent with Shan's
constant-forcing test and the 24 Nov variability finding: in range, most of the warming reaches the maps through the
spatial aerosol fields, and the CO2 -> z2 -> temperature path is weak.

## 2026-11-28: aerosol-freeze test (where does the in-range warming come from?)

ssp370 rollouts with the BC and SO2 maps held at their 2015 values, month by month (seasonal cycle kept, trend
removed; `rollout_bf.py --freeze-spatial-forcings`, opt-in); CO2 and CH4 follow ssp370 as usual. Folder
`rollouts_ssp370_frozenaer/`. Century rise of the global mean, years 1-10 to 76-85 [K]:

| | normal rollout | aerosol maps frozen | share of the rise via the aerosol maps |
|---|---|---|---|
| NorESM2-LM | 2.10 | | |
| baseline (24 Nov) | 1.78 | 1.20 | 33 % |
| B2 (24 Nov) | 2.09 | 1.08 | 48 % |
| B2 + memory, seed 1 | 2.61 | 1.76 | 33 % |

So in all three models most of the in-range warming goes through CO2/CH4 and the model's own dynamics, not through
the aerosol maps; the attention model B2 leans on the aerosols most (half), the memory run has the strongest
CO2-driven rise (1.76 K with aerosols frozen, truth 2.10). The curves separate only after ~year 50, when the ssp370
aerosols fall. This is a weaker aerosol dependence than Shan's constant-forcing test showed for her run.

## 2026-11-29: log-CO2 input (two seeds) and the capped baseline

**Log-CO2 + memory** (`data_params.global_forcing_log = ["co2mass"]`, on top of the memory inputs; CO2 enters as
ln(co2mass), normalised with its own statistics, so 4xCO2 is 14.4 units against a training maximum of 7.2 instead
of 27.8 against 9.6). Two seeds, 120k, jobs 11948909/10. abrupt-4xCO2 decade means [K]:

| | y1-10 | y11-20 | y41-50 | RMSE |
|---|---|---|---|---|
| NorESM2-LM | 2.68 | 3.26 | 3.05 | |
| B2 + memory, seed 1 / seed 2 (raw CO2) | 2.40 / 1.67 | 2.47 / 1.69 | 2.48 / 1.71 | 0.84 / 1.59 |
| **B2 + memory + log-CO2, seed 1 / seed 2** | 2.28 / 1.63 | 2.36 / 1.67 | 2.40 / 1.70 | 0.92 / 1.60 |

The log transform changed nothing: each log run reproduces its raw-CO2 twin with the same seed to within 0.1 K,
and both are flat after year 2. So the step level is set by the random initialisation, not by the input scale,
and halving the extrapolation distance did not help. In range (ssp370): seed 1 0.89 / 1.95 / 3.08 K, seed 2
0.95 / 1.97 / 3.20 K (y1-10 / 41-50 / 76-85; truth 0.81 / 1.68 / 2.92), trends 0.30 / 0.31 K/decade, RMSE 0.23 /
0.26 — both slightly warm throughout, like the raw-CO2 memory seeds. The fed inputs were checked on the rollout
panel: the CO2 100-year average rises from -1.1 to 7.8 normalised log units over the 85 years, as expected.

**Baseline + memory with the sparsity cap** (`sparsity_mu_max` 1e4, job 11949807, completed at 120k): the 4xCO2
rollout from the 100k checkpoint predicts 0.27 / 0.25 / 0.04 K and the one from the final model 0.41 / 0.34 /
0.01 K: the MLP transition with the ten CO2 inputs does not warm under 4xCO2, cap or no cap. In range it is the best
run so far: ssp370 0.92 / 1.83 / 2.95 K (truth 0.81 / 1.68 / 2.92), trend 0.29 K/decade, RMSE 0.15. So this model
is not broken; it is the cleanest case of a perfect in-range fit with no response to CO2 out of range.

**Aerosol freeze for the capped baseline + memory** (job 11966176): century rise 2.02 K normal, 1.04 K with the
BC/SO2 maps frozen, so 49 % of its in-range warming comes through the aerosol maps (baseline without memory: 33 %,
B2: 48 %, B2 + memory: 33 %). The other half comes through CO2, CH4 and the dynamics in range, yet the same model
gives no warming under 4xCO2.
