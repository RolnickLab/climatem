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

### How much do the aerosol inputs actually change? (2026-11-29)

Grid means of the model inputs (ClimateSet arrays on the 96x144 grid, simple mean, mixing ratios), first decade
vs last decade of each scenario:

| | BC (mmrbc) | SO2 | CO2 | CH4 |
|---|---|---|---|---|
| ssp370 (test) 2015-24 -> 2091-2100 | x0.96 (peak ~2050, then -12 %) | x0.93 | x2.0 | x1.7 |
| ssp126 (train) | x0.26 | x0.37 | | |
| ssp245 (train) | x0.29 | x0.55 | | |
| historical (train) 1850s -> 2005-14 | x3.9 | x3.8 | | |

So in the test scenario the aerosol maps hardly move, while CO2 doubles. Freezing those nearly flat maps still
removes 33-49 % of each model's warming. Reading (mine): the models learned an aerosol sensitivity far larger than
the physics (NorESM's whole present-day aerosol cooling is about 1.3 W m-2, against +3.7 W m-2 from doubling CO2),
because in the SSP training runs the aerosol maps fall by half to three quarters while CO2 rises, and the maps are a
3072-pixel input read directly by the local latents, whereas CO2 is one number routed through z2. The aerosol
"unmasking" is a real effect in low-emission scenarios, not the size seen here in ssp370.

## 2026-11-30: without the aerosol maps the CO2 response flips from too weak to too strong

**No aerosol maps** (`data_params.spatial_forcing_zero = true`: the BC and SO2 windows are replaced by zeros, i.e.
the historical mean, in training and in the rollouts; everything else = B2 + memory). Two seeds, 120k, jobs
11973708/9.

| abrupt-4xCO2 [K] | y1-10 | y11-20 | y41-50 | RMSE | year by year |
|---|---|---|---|---|---|
| NorESM2-LM | 2.68 | 3.26 | 3.05 | | 1.4, 2.0, 2.4 (y1-3), 3.1 (y10), 3.6 (y85) |
| B2 + memory, seed 1 / 2 (with maps) | 2.40 / 1.67 | 2.47 / 1.69 | 2.48 / 1.71 | 0.84 / 1.59 | flat after y2 |
| **no aerosol maps, seed 1** | 4.78 | 4.91 | 4.97 | 1.72 | 4.0, 4.7, 4.8 (y1-3), 4.9 (y10), 5.0 (y85) |
| **no aerosol maps, seed 2** | 6.02 | 6.52 | 6.70 | 3.36 | 4.8, 5.5, 5.6 (y1-3), 6.5 (y10), 6.8 (y85) |

In range both are fine: ssp370 RMSE 0.19 (seed 1) and 0.24 (seed 2), trends 0.28 and 0.26 K/decade (truth 0.29).
So the aerosol maps were not needed to fit the scenarios, and without them the whole warming is carried by the
CO2/CH4 path. That path then extrapolates far too strongly: 5-7 K at 4xCO2 against 3.6 K (NorESM's equilibrium
response is about 5 K). Seed 2 is the first run with a continuing rise after the step (+0.6 K from year 5 to 85).
Reading (mine): with the confound removed the model's CO2 sensitivity is linear in the CO2 amount, as the training
range allows, whereas the physics is logarithmic; the log-CO2 input, which changed nothing while the aerosols
carried the load, should now matter. Not yet run: no-aerosol + log-CO2.

**Direct route from the global latent to the map** (`model_params.global_to_map = "offset"`: the decoded map gets
+ w[pixel] * z2, w learned from 0; everything else = B2 + memory; two seeds, 120k, jobs 11973796/7). It did not help:

| | 4xCO2 y1-10 / 11-20 / 41-50 [K] | 4xCO2 RMSE | ssp370 y1-10 / 41-50 / 76-85 | ssp370 RMSE | learned w: mean / min / max |
|---|---|---|---|---|---|
| seed 1 | 1.97 / 2.15 / 2.11 (flat) | 1.18 | 0.85 / 2.20 / 1.87 (rises, then falls) | 0.56 | -0.13 / -2.29 / +0.73 |
| seed 2 | 1.45 / 1.28 / 1.23 (cools) | 2.05 | 0.80 / 1.92 / 2.82 | 0.21 | -0.19 / -2.13 / +1.11 |

Both seeds learned a negative mean weight, so a rising global latent cools most pixels through the direct route;
under 4xCO2 seed 2 cools from 1.7 K to 1.2 K over the run. The route learned whatever residual pattern fitted the
scenarios, not a CO2 warming path. Reading (mine): the sign and scale of z2 are arbitrary and its effect already
reaches the map through the local latents, so an unconstrained extra route has nothing to learn except noise.
A constrained version (one global scalar, forced positive) was not tried.

**Checkpoint check (no-aerosol seed 1): the 4xCO2 answer is not stable over training.** The same run rolled out
from its 60k checkpoint gives 9.9 / 13.8 / 13.9 K (year 5: 10.2 K, year 10 on: 13.7-13.9 K); from the final 120k
model 4.78 / 4.91 / 4.97 K. In range both fit. So 60k iterations are not enough, and the 120k numbers may still be
moving: the out-of-range response is whatever the current weights extrapolate to, and nothing in training pins it.
The full trajectory of this run (decade means y1-10 / 11-20 / 41-50): 60k 9.9 / 13.8 / 13.9 K; 80k 17.4 / 21.5 / 21.6 K;
100k 5.1 / 5.3 / 5.4 K; 120k 4.8 / 4.9 / 5.0 K. Year 1 is 4.0 K at every checkpoint (set by the initial state and the
filter); the later level swings between 5 and 22 K before the sparsity phase (which runs from roughly 70k) and then
settles: 100k and 120k agree within 0.4 K. So the number to report is the one after the sparsity phase, and a
run must go past 100k; 20k/60k checkpoints say nothing about the final 4xCO2 response.

## 2026-12-01: no aerosol maps + log-CO2 (two seeds)

Same as the no-aerosol runs plus `global_forcing_log = ["co2mass"]` (jobs 11982514/5, 120k). Folder `rollouts_noaer_log/`.

| abrupt-4xCO2 [K] | y1-10 | y11-20 | y41-50 | RMSE | ssp370 trend / RMSE |
|---|---|---|---|---|---|
| NorESM2-LM | 2.68 | 3.26 | 3.05 | | 0.29 / |
| no aerosol maps, seed 1 / 2 (raw CO2) | 4.78 / 6.02 | 4.91 / 6.52 | 4.97 / 6.70 | 1.72 / 3.36 | 0.28 / 0.19, 0.26 / 0.24 |
| no maps + log-CO2, seed 1 / 2 | 5.03 / 4.38 | 5.23 / 4.73 | 5.27 / 4.88 | 2.00 / 1.57 | 0.20 / 0.30, 0.42 / 0.57 |

The log scale brings the two seeds closer together (4.4-5.3 K instead of 4.8-6.7 K) and the average down a
little, but the jump is still 1.5-2 K too high at year 10 and the line is still flat afterwards (seed 2 +0.3 K
from year 5 to 85). In range it is worse than without the log: seed 1 warms too slowly (trend 0.20 K/decade),
seed 2 too fast (0.42), RMSE 0.30 / 0.57 against 0.19 / 0.24. So the log input did not fix the size of the
response, and the in-range fit got noisier. Two seeds each, 120k; the no-aerosol seed-1 row uses the 120k rollout
(the 80k checkpoint rollout in the same folder gives 17-22 K; the evaluation script picks the newest folder unless
the rollout folder is named explicitly).

## 2026-12-01: without the aerosol maps, Shan's MLP model gets the 4xCO2 level nearly right; the attention variants overshoot

Three more runs without the aerosol maps (BC/SO2 inputs zeroed), 120k, jobs 11988948-50; folder `rollouts_noaer_all/`.

| abrupt-4xCO2 [K] | y1-10 | y11-20 | y41-50 | RMSE | ssp370 trend / RMSE |
|---|---|---|---|---|---|
| NorESM2-LM | 2.68 | 3.26 | 3.05 | | 0.29 / |
| **Shan's MLP model, no maps** (mu cap 1e4) | 1.36 | 2.95 | 2.96 | 0.76 | 0.23 / 0.25 |
| attention + gates, no maps | 6.21 | 6.38 | 6.38 | 3.12 | 0.32 / 0.23 |
| attention + gates + memory, no maps, seed 1 / 2 / 3 | 4.78 / 6.02 / 7.31 | 4.91 / 6.52 / 9.59 | 4.97 / 6.70 / 10.08 | 1.72 / 3.36 / 6.68 | 0.28 / 0.19; 0.26 / 0.24; 0.43 / 0.44 |

Year by year, MLP no maps: -0.31, -0.32, -0.41 (y1-3), 0.38 (y5), 2.96 (y10), 2.95 (y20), 2.99 (y40), 2.97 (y85);
truth 1.43, 2.03, 2.37, 2.83, 3.09, 3.54, 3.57, 3.65. So Shan's own model, once the aerosol maps are taken away,
lands at 3.0 K and stays there: 0.1-0.3 K under the truth for years 10-50 and 0.7 K under it at year 85. Its early
years are wrong the other way: it cools to -0.3 K for four years and jumps between years 5 and 10, i.e. when the
60-month lag window has filled with 4x values. The attention variants without maps overshoot by a factor 2-3 and
the three memory seeds spread from 5 to 10 K (seed 3 keeps rising to 10.4 K at year 85).

Reading (mine): the MLP's CO2 path ends in a tanh and cannot produce more than a bounded response, which here
happens to land near the right level; the attention head has no such bound and its out-of-range level is set
by the random init. One MLP seed so far; two more launched (jobs below). The slow rise is missing in every run.

### Seeds 2 and 3 of Shan's MLP model without the maps (2026-12-01 evening): one of three seeds fails

Same config, seeds 2 and 3 (jobs 12000518/9, 120k, 5 h 22 min each); folder `rollouts_noaer_mlp_seeds/`.

| abrupt-4xCO2 [K] | y1-10 | y11-20 | y41-50 | RMSE | ssp370 y1-10 / y11-20 / y41-50 (truth 0.82 / 1.03 / 1.68) |
|---|---|---|---|---|---|
| NorESM2-LM | 2.68 | 3.26 | 3.05 | | |
| seed 1 | 1.36 | 2.95 | 2.96 | 0.76 | 0.85 / 1.04 / 1.73 |
| seed 2 | -0.67 | -0.71 | -0.70 | 3.97 | 0.32 / 0.53 / 1.41 |
| seed 3 | 1.38 | 2.80 | 2.80 | 0.78 | 0.41 / 0.59 / 1.43 |

Year by year at 4xCO2 (y1, 2, 3, 5, 10, 20, 40, 85): seed 2 gives -0.14, -0.66, -0.76, -0.83, -0.70, -0.73, -0.69,
-0.71; seed 3 gives 0.07, 0.00, 0.00, 0.46, 2.80, 2.82, 2.77, 2.83; truth 1.43, 2.03, 2.37, 2.83, 3.09, 3.54, 3.57,
3.65. So seeds 1 and 3 agree (3.0 and 2.8 K, flat from year 10), and seed 2 cools by 0.7 K instead of warming.

Why seed 2 fails: I fed each trained global transition the same CO2 level on all six input months, with the
global latent's history at zero and CH4 at its 1850 value, and read how far the global latent moves compared with
280 ppm. Seed 1 moves it by 0.21 / 0.56 / 1.21 at 450 / 600 / 1120 ppm, seed 3 by 0.19 / 0.33 / 0.66, seed 2 by
0.14 / 0.14 / 0.13. Seed 2 stops responding to CO2 above about 450 ppm: the same input gives the same output from
450 ppm up. It is also the weakest of the three in range (ssp370 years 1-10: 0.32 K, truth 0.82 K), so this is not
only an out-of-range problem; the fit itself is poor. The 4xCO2 cooling of 0.7 K comes from the rest of the model
(the local latents and the particle filter), not from the CO2 input.

What this changes: the 3.0 K of seed 1 is not a property of Shan's model; two of three seeds give it, one gives
nothing. Together with the attention runs (5 to 10 K across seeds) the picture is the same for both model types:
how the model answers to CO2 beyond the training range is not fixed by the training data, so it varies from seed
to seed. That is the reason for the fixed-shape response (a times log CO2) now being tested in two seeds.

## 2026-12-01 late evening: fixed response shape (a x log CO2 + b x sqrt CH4), seed 2 at the 100k checkpoint

Config `attention_B_mem_noaer_phys` = attention + gates + memory, no aerosol maps, `forcing_response: physics`.
The model's answer to the forcings is a fixed formula: a times the log of CO2 over its 1850 value, plus b times
(square root of CH4 over its 1850 value, minus 1). Only the two strengths a and b and the lag weights are learned.
Seeds 1 and 2 running (jobs 12002622/3, 120k); this is seed 2's checkpoint at 100k iterations (post-sparsity),
rollouts 12006444/5; folder `rollouts_physics/`.

| [K] | y1-10 | y11-20 | y41-50 | RMSE |
|---|---|---|---|---|
| abrupt-4xCO2, NorESM2-LM | 2.68 | 3.26 | 3.05 | |
| abrupt-4xCO2, physics seed 2 @100k | 3.40 | 3.45 | 3.45 | 0.39 |
| ssp370, NorESM2-LM | 0.82 | 1.03 | 1.68 | |
| ssp370, physics seed 2 @100k | 0.95 | 1.41 | 2.30 | 0.48 |

Year by year at 4xCO2 (y1, 2, 3, 5, 10, 20, 40, 85): 2.81, 3.53, 3.47, 3.47, 3.43, 3.46, 3.37, 3.49; truth 1.43, 2.03,
2.37, 2.83, 3.09, 3.54, 3.57, 3.65. The level is right for the first time: 3.45 K against 3.1-3.6 K, the lowest
4xCO2 error of every run so far (previous best 0.76 K, Shan's MLP seed 1). The learned strengths at 100k: a = 1.00,
b = 0.31, so one doubling of CO2 moves the global latent by a x ln 2 = 0.69 units and two doublings by exactly 1.38.

In range it is worse than before: on ssp370 it warms 1.41 K in years 11-20 where NorESM warms 1.03 K, and 2.30 K in
years 41-50 against 1.68 K, i.e. about 35 % too much; the MLP seed 1 got these to within 5 %. Whether this
improves by 120k is open (the final numbers come with the full run).

The timing is still a step. Why, measured: feeding the trained global transition the exact CO2 inputs of the 4xCO2
rollout with the global latent's history at zero gives the same output, +1.57, at month 0, 12, 120 and 1000. The
readout file says the CO2 weight sits entirely on the 100-year running mean (which rises slowly, 289 ppm at month 0,
369 at month 120, 769 at month 1000), but the weights depend on the token values themselves (the keys are computed
from the CO2 values), and once a token holds 1137 ppm the weight moves to it. So in the 4xCO2 test the model
reads the instantaneous CO2 from month 0, and the warming is 0.19 (the no-forcing output) + 1.00 x ln(1137/284) =
1.57 units, at once. The fixed shape sets the size of the response; which lag the model reads is still chosen by
the data, and the training data (CO2 rising slowly, all lags nearly equal) do not pin it down.

### Seed 2 final (120k, 00:28 CET 2 Dec): higher than at 100k

Rollouts 12002652/3, files `summary_*_final_s2.*`, `gmst_physics_s2_final_4x/370.npz`. a = 0.99, b = 0.26 at 120k.

| [K] | y1-10 | y11-20 | y41-50 | RMSE |
|---|---|---|---|---|
| abrupt-4xCO2, NorESM2-LM | 2.68 | 3.26 | 3.05 | |
| abrupt-4xCO2, seed 2 @100k | 3.40 | 3.45 | 3.45 | 0.39 |
| abrupt-4xCO2, seed 2 @120k | 3.66 | 3.75 | 3.76 | 0.58 |
| ssp370, NorESM2-LM | 0.82 | 1.03 | 1.68 | |
| ssp370, seed 2 @100k | 0.95 | 1.41 | 2.30 | 0.48 |
| ssp370, seed 2 @120k | 0.89 | 1.15 | 2.36 | 0.53 |

Year by year at 4xCO2 (y1, 2, 3, 5, 10, 20, 40, 85): 2.86, 3.72, 3.76, 3.75, 3.75, 3.78, 3.71, 3.73; truth 1.43, 2.03,
2.37, 2.83, 3.09, 3.54, 3.57, 3.65. Still a step in year 2; level now 0.1-0.7 K above the truth (0.2-0.4 K above at
100k). The strength a hardly moved (1.00 -> 0.99), so the extra 0.3 K comes from the rest of the model (local
latents / decoder), not from the CO2 term. In range the first 20 years improved (1.15 vs 1.41 K for y11-20), the
years 41-50 did not (2.36 K, truth 1.68). Seed 1 (12002622) lands ~03:45 CET.

### Seed 1 final (120k, 03:42 CET 2 Dec): the better of the two seeds

Job 12002622. The 4xCO2 rollout 12005320 died after 2 min on a GPU with a hardware memory error ("uncorrectable ECC
error"), rerun as 12009149; ssp370 rollout 12005321. Files `summary_*_final_s1.*`, `gmst_physics_s1_final_4x/370.npz`.
Learned strengths: a = 0.80, b = 0.50 (seed 2: 0.99 / 0.26), so one doubling of CO2 moves the global latent by
0.80 x ln 2 = 0.56 units.

| [K] | y1-10 | y11-20 | y41-50 | RMSE |
|---|---|---|---|---|
| abrupt-4xCO2, NorESM2-LM | 2.68 | 3.26 | 3.05 | |
| abrupt-4xCO2, seed 1 @120k | 3.35 | 3.40 | 3.41 | 0.37 |
| abrupt-4xCO2, seed 2 @120k | 3.66 | 3.75 | 3.76 | 0.58 |
| ssp370, NorESM2-LM | 0.82 | 1.03 | 1.68 | |
| ssp370, seed 1 @120k | 0.77 | 0.96 | 1.95 | 0.37 |
| ssp370, seed 2 @120k | 0.89 | 1.15 | 2.36 | 0.53 |

Year by year at 4xCO2 (y1, 2, 3, 5, 10, 20, 40, 85): 2.69, 3.48, 3.42, 3.40, 3.42, 3.41, 3.39, 3.35; truth 1.43, 2.03,
2.37, 2.83, 3.09, 3.54, 3.57, 3.65. Same picture as seed 2 with a lower level: the full warming arrives in year 2,
then stays flat at 3.4 K, which is 0.2 K below the NorESM value after year 20 and 1-1.5 K above it in years 1-5.
In range seed 1 is the best of all attention runs: years 1-20 within 0.1 K of NorESM, years 41-50 16 % too warm
(seed 2: 40 %). The two seeds differ by 0.35 K at 4xCO2 and 0.4 K at ssp370 years 41-50, so the level is still
seed-dependent at the 10 % scale. Both seeds confirm: the fixed shape fixes the size, not the timing.

## 2026-12-02: timing from the FaIR ocean model (`forcing_response: ebm`), three seeds

Config `attention_B_noaer_ebm` = attention + gates, no aerosol maps, no running-mean inputs; the loader runs FaIR's
three-layer ocean energy-balance model (parameters from the NorESM2-LM historical+SSP fit of 2026-10-26, which never
saw 4xCO2) on the CO2 and CH4 forcing and hands the model its surface-temperature answer as one extra input per gas.
The global transition adds a x (ocean answer for CO2 + ocean answer for CH4) with ONE learned strength a; the rest
of the global transition only sees the global latent's own past. So the timing of the response is fixed by the ocean
model and only its size is learned. Seeds 1 and 2 (jobs 12007655/12007666, 120k, 5 h), rollouts 12007700/1 and
12007752/3; seed 3 (job 12018308, hit the 6 h limit after the 120k checkpoint, rollouts 12023147/8 from
`training_results/model_120000.pth`); folder `rollouts_ebm/`. Learned strengths: a = 0.285 (seed 1), 0.147 (seed 2),
0.257 (seed 3).

| [K] | y1-10 | y11-20 | y41-50 | RMSE |
|---|---|---|---|---|
| abrupt-4xCO2, NorESM2-LM | 2.68 | 3.26 | 3.05 | |
| abrupt-4xCO2, ebm seed 1 | 2.42 | 2.86 | 3.02 | 0.36 |
| abrupt-4xCO2, ebm seed 2 | 2.23 | 3.70 | 3.76 | 0.54 |
| abrupt-4xCO2, ebm seed 3 | 2.33 | 3.07 | 3.18 | 0.27 |
| ssp370, NorESM2-LM | 0.82 | 1.03 | 1.68 | |
| ssp370, ebm seed 1 | 0.90 | 1.13 | 1.81 | 0.21 |
| ssp370, ebm seed 2 | 0.56 | 0.75 | 1.52 | 0.49 |
| ssp370, ebm seed 3 | 0.77 | 1.01 | 1.86 | 0.20 |

Year by year at 4xCO2 (y1, 2, 3, 5, 10, 20, 40, 85), truth 1.43, 2.03, 2.37, 2.83, 3.09, 3.54, 3.57, 3.65:
- seed 1: 0.89, 1.62, 2.24, 2.62, 2.83, 2.88, 3.04, 3.27
- seed 2: 0.56, 1.18, 1.53, 2.02, 3.55, 3.75, 3.76, 3.87
- seed 3: 0.74, 1.45, 1.90, 2.51, 2.91, 3.19, 3.17, 3.36

For the first time the warming rises over years instead of arriving in year 2. Seed 1 follows NorESM to within
0.5 K in every year (0.5 K too cold in year 1, 0.3-0.5 K too cold from year 10 on) and is the best run so far on
both tests: ssp370 decade means within 0.15 K of NorESM over all 85 years (0.90/0.81, 1.13/1.03, 1.33/1.18,
1.54/1.42, 1.80/1.68, 2.04/2.10, 2.39/2.41, 2.66/2.75), RMSE 0.21 K (previous best 0.37). Seed 2 starts too slowly
(0.56 K in year 1), then keeps rising through year 10 to 3.6 K and stays 0.2-0.4 K too warm; in range it is 30 %
too cold in the first 20 years and runs away after year 60 (3.15 K vs 2.41 in years 61-70). The two seeds share the
ocean input, so their difference (a = 0.29 vs 0.15, and the different shape) comes from the rest of the model: the
local latents and the global latent's own history. The seed-dependence seen in every earlier variant is still there.

Seed 3 (added 2026-12-04) behaves like seed 1: the warming rises over the first ten years (0.7 K in year 1, 2.9 K in
year 10) and then stays 0.3-0.4 K below NorESM. In range it is the best run so far: every decade mean within 0.2 K of
NorESM (0.77/0.81, 1.01/1.03, 1.27/1.18, 1.50/1.42, 1.86/1.68, 2.21/2.10, 2.42/2.41, 2.77/2.75), RMSE 0.20 K. So two
of three seeds give the gradual rise and a good in-range fit, and their learned strengths agree (0.29 and 0.26); seed 2
(strength 0.15) is the odd one. Figure: `gmst_three_variants_both_tests.png` (script `plot_three_variants.py`).

Note on seed 3: it was launched without `train_params.max_iteration=120000` (seeds 1 and 2 had it), so it ran on
towards 200000 and hit the 6 h limit; its rollouts use the checkpoint written at 120k. This is the same treatment as
seeds 1 and 2: the same 120k training steps, and `scripts/rollout_bf.py` itself turns the graph into kept / dropped
links (weights above 0.5 kept) right after loading any model. At 120k none of seed 3's 11,520 graph weights lies
between 0.02 and 0.98, so that step changes no link. A rerun with the 120k setting (job 12052947) was started and
cancelled after 18 minutes as redundant; its folder `attention_B_noaer_ebm_seed3_120k/` holds nothing useful.


## 2026-12-04: FaIR ocean timing WITH the aerosol maps back in, three seeds

Question: once the ocean timing fixes the speed of the CO2 answer, do the aerosol maps still take part of the warming?
Config `attention_B_ebm` = the `attention_B_noaer_ebm` config with `spatial_forcing_zero: false`, nothing else
changed. Seeds 1, 3, 4 (seed 4 stands in for seed 2, on the user's request), jobs 12053138/39/40, 120k iterations,
5 h each. Rollouts 12053169-74; rollouts with the BC and SO2 maps held at their 2015 values
(`--freeze-spatial-forcings`) 12057774-76. Folder `rollouts_ebm_maps/`. Script `plot_ebm_maps.py`.
Figures: `gmst_ebm_maps_vs_nomaps.png`, `gmst_ebm_maps_frozen.png`.

| [K] | y1-10 | y11-20 | y41-50 | RMSE |
|---|---|---|---|---|
| abrupt-4xCO2, NorESM2-LM | 2.68 | 3.26 | 3.05 | |
| abrupt-4xCO2, maps seed 1 | 1.78 | 2.02 | 2.05 | 1.25 |
| abrupt-4xCO2, maps seed 3 | 1.44 | 1.55 | 1.55 | 1.74 |
| abrupt-4xCO2, maps seed 4 | 1.54 | 1.64 | 1.65 | 1.63 |
| ssp370, NorESM2-LM | 0.82 | 1.03 | 1.68 | |
| ssp370, maps seed 1 | 0.91 | 1.09 | 2.20 | 0.38 |
| ssp370, maps seed 3 | 0.86 | 0.98 | 1.92 | 0.22 |
| ssp370, maps seed 4 | 1.16 | 1.73 | 4.43 | 2.42 |
| ssp370, maps held at 2015, seed 1 | 0.90 | 1.05 | 1.60 | 0.42 |
| ssp370, maps held at 2015, seed 3 | 0.85 | 0.99 | 1.73 | 0.33 |
| ssp370, maps held at 2015, seed 4 | 0.98 | 1.20 | 1.86 | 0.29 |

Year by year at 4xCO2 (y1, 2, 3, 5, 10, 20, 40, 85), truth 1.43, 2.03, 2.37, 2.83, 3.09, 3.54, 3.57, 3.65:
- maps seed 1: 0.99, 1.73, 1.80, 1.84, 2.15, 2.11, 2.04, 2.10
- maps seed 3: 1.03, 1.39, 1.48, 1.51, 1.59, 1.60, 1.55, 1.64
- maps seed 4: 0.89, 1.45, 1.59, 1.63, 1.71, 1.66, 1.58, 1.77

What it shows:
- At 4xCO2 all three runs with maps give 1.6-2.1 K where NorESM has 3.6 K, about half. Without maps the same setup
  gives 3.3-3.9 K. The warming also stops rising after year 2-3 instead of rising for ten years.
- On ssp370 the rise from 2015-24 to 2090-99 is 2.31 / 2.24 / 5.07 K (seeds 1 / 3 / 4; NorESM 2.10 K). With the maps
  held at 2015 it is 1.25 / 1.42 / 1.54 K. So the maps carry 46 % / 36 % / 70 % of the model's in-range warming
  (before the ocean timing: 33-49 %; physics says 2-4 %).
- Seed 4 runs away on ssp370 (6.2 K in 2090-99, NorESM 2.9 K); with the maps held at 2015 it is 2.5 K, so the
  runaway comes through the maps.
- The learned strength of the ocean input is NOT lower with maps: 0.248 / 0.276 / 0.298 (seeds 1 / 3 / 4) against
  0.285 / 0.147 / 0.257 without maps (seeds 1 / 2 / 3). The strength alone therefore does not tell how much warming
  CO2 gets: the 4xCO2 answer halves while the strength stays the same. Why is not yet looked at (the size of the
  global latent's footprint on the temperature map is the first thing to compare).

Conclusion: the ocean timing does not stop the maps from taking the warming. Same picture as before it: with maps
the in-range test looks fine in two of three seeds, and the held-out 4xCO2 test is half too weak in all three.

### Why the 4xCO2 answer falls with maps although the learned strength is the same (read from the trained models)

No new training. Scripts `z2_vs_map_extract.py`, `z2_keep_curve.py`, `plot_z2_vs_map.py`; data `z2_vs_map/`;
figure `z2_vs_map.png`. The global latent z2 is trained to equal the normalised global mean of the map (gmst loss),
and the rollout saves it every month, so both convert to kelvin the same way.

| 4xCO2, mean of years 11-50 [K] | global latent z2 | temperature map |
|---|---|---|
| NorESM2-LM | | 3.17 |
| no maps, seeds 1 / 2 / 3 | 2.96 / 3.75 / 3.13 | 2.95 / 3.75 / 3.13 |
| with maps, seeds 1 / 3 / 4 | 2.16 / 1.93 / 1.96 | 2.04 / 1.55 / 1.65 |

| ssp370, 2090-99 [K] | z2, real maps | z2, maps held at 2015 |
|---|---|---|
| with maps, seeds 1 / 3 / 4 | 3.21 / 3.12 / 6.40 | 2.21 / 2.46 / 2.57 |

Measured:
- Without maps the map follows z2 to within 0.01 K. With maps z2 itself is about a third lower at 4xCO2 (2.0 K
  against 3.3 K on average), and the map is another 0.1-0.4 K below z2.
- The rule that moves z2 forward is not weaker with maps. Its learned strength is 0.25-0.30 in both sets, and the
  ocean input needed to hold z2 at 3 K (constant history, `z2_keep_curve.py`) is 2.0 / 2.7 / 2.9 without maps and
  2.3 / 2.9 / 2.7 with maps (model units).
- z2 moves with the aerosol maps although its own rule sees only its past, CO2 and CH4: holding the maps at 2015
  lowers z2 in 2090-99 by 1.0 / 0.7 / 3.8 K.

From the code: z2's past is not its own earlier prediction; every month it is read back from the local latents
(`encode_global`), and the local latents receive the aerosol maps. And the 4xCO2 rollout is given piControl (1850)
aerosol maps (`cmip6_dataset.py`, comment at the x4 block).

Inference, not yet tested: the maps reach z2 through that read-back. In training, high CO2 always came with
modern aerosol maps and the model let the maps explain part of the warming; at 4xCO2 the maps are at 1850 values,
that part is missing, and it pulls z2 down every month. Test that would settle it: the 4xCO2 rollout of the
with-maps models with the aerosol maps set to 2015 values instead of 1850. If the answer returns towards 3 K, the
explanation holds. Needs a small opt-in switch in the rollout script.

### Test of that inference: 4xCO2 rollout with the 2015 aerosol maps (2026-12-04, late)

New opt-in switch `--spatial-forcings-npz <gt_all_y_*.npz>` in `scripts/rollout_bf.py` (argument defined in
`climatem/utils.py`, default off = unchanged behaviour): the BC and SO2 windows of every step are read from the npz
that another rollout saved; output folder suffix `_aerswap`. Here: the 4xCO2 rollout of each with-maps model, given
the maps of its own ssp370 rollout with maps held at 2015 (`gt_all_y_ssp370_frozenaer.npz`, same shape
(1027, 1, 6, 3072)). Jobs 12059351-53, 5 min each. Check of the inputs: mean normalised BC is -0.21 in the 4xCO2
rollout (piControl maps) and 0.57 at 2015; SO2 -0.19 and 0.15. Files `rollouts_ebm_maps/gmst_mapebm_s*_4xaer2015.npz`,
`summary_abrupt-4xCO2_aer2015.*`, `z2_vs_map/maps_s*_4xaer2015.npz`; third (orange) bar in `z2_vs_map.png`.

| 4xCO2, mean of years 11-50 [K] | seed 1 | seed 3 | seed 4 |
|---|---|---|---|
| NorESM2-LM | 3.17 | 3.17 | 3.17 |
| with maps, test's own 1850 maps | 2.04 | 1.55 | 1.65 |
| with maps, 2015 maps instead | 2.20 | 2.31 | 2.60 |
| gained by the 2015 maps | 0.16 | 0.76 | 0.95 |
| still missing | 0.97 | 0.86 | 0.57 |

Year by year with 2015 maps (y1, 2, 3, 5, 10, 20, 40, 85): seed 1 0.90, 1.56, 1.88, 2.03, 2.18, 2.18, 2.22, 2.29;
seed 3 1.03, 1.70, 2.08, 2.23, 2.29, 2.33, 2.33, 2.28; seed 4 0.94, 1.75, 2.24, 2.40, 2.53, 2.60, 2.62, 2.68.

Result: the inference holds in part. The 1850 maps of the test cost 0.8-0.9 K in seeds 3 and 4 (about half of the
shortfall) and 0.2 K in seed 1. In no seed does the answer return to 3 K: 0.6-1.0 K is still missing with 2015 maps.
That remainder matches what the same models lack in range when the maps are held at 2015: ssp370 2090-99 gives
2.14 / 2.27 / 2.51 K against NorESM 2.92 K (0.4-0.8 K short). So, once the maps are available in training, the
CO2 + CH4 part of the model carries only about 70-85 % of the warming, and the maps' later change supplies the rest;
a 4xCO2 test cannot supply that rest whatever maps it is given.

## 2026-12-04: single-forcing runs of NorESM2-LM in the CMIP6 archive (search only, nothing downloaded)

Why: in historical + ssp126/245 the aerosol maps and CO2 change over the same decades, so temperature can be fitted
through either. Runs in which only one of them changes would let the temperature loss separate them. Search of the
ESGF index (ORNL bridge) for NorESM2-LM, variables ts, co2mass, ch4global (Amon), mmrbc, so2 (AERmon); full table in
`noresm2lm_single_forcing_search.csv`.

| experiment | what changes | members with monthly ts | years | all five variables published |
|---|---|---|---|---|
| hist-GHG (DAMIP) | greenhouse gases as in history, aerosols stay at 1850 | 3 | 1850-2020 | yes |
| ssp245-GHG (DAMIP) | its continuation on ssp245 | 1 | 8 decade files, to 2100 | yes |
| hist-aer (DAMIP) | aerosols as in history, gases stay at 1850 | 3 | 1850-2020 | only ts and ch4global |
| ssp245-aer (DAMIP) | its continuation on ssp245 | 1 | 8 decade files, to 2100 | yes |
| hist-piAer (AerChemMIP) | history with aerosol emissions held at 1850 | 2 (r2, r3) | 17 decade files, to 2014 | yes |
| hist-piNTCF (AerChemMIP) | history with aerosols and ozone precursors held at 1850 | 2 (r2, r3) | 17 decade files, to 2014 | yes |
| ssp370-lowNTCF (AerChemMIP) | ssp370 gases, strongly reduced aerosol emissions | 3 | 5 decade files, 2015 to about 2055 | yes |
| 1pctCO2 (CMIP) | CO2 only, +1 % per year, 4x after 140 years | 1 | 150 years | yes |

Not usable: the runs with prescribed sea-surface temperature (piClim-*, histSST-*, ssp370SST-*), because the surface
temperature cannot answer the forcing there.
On disk today for NorESM2-LM: historical, ssp126, ssp245, ssp370, ssp585 (three members) and abrupt-4xCO2 (r1).
Open points: hist-aer has no mmrbc / so2 / co2mass under these names in the index (its maps would have to be taken
from `historical`, which has the same emissions); 1pctCO2 reaches the CO2 levels of the held-out abrupt-4xCO2 test,
so training on it changes what that test proves (level seen, only the speed unseen).
