# 2026-12-05: are the model's effects right, not only its predictions?

Asked by the user: the prediction is now good, but is the effect of each forcing estimated correctly?
Two tests with a NorESM2-LM answer. Model = hierarchical model with aerosol maps + FaIR ocean timing, seeds 1, 3, 4.
- "without the new runs": trained on historical, ssp126, ssp245 (`attention_B_ebm_seed*`).
- "with both new runs": also hist-GHG+ssp245-GHG and ssp370-lowNTCF (`attention_B_ebm_sf_seed*`).
- "with the greenhouse-gas-only run": also hist-GHG+ssp245-GHG only (`attention_B_ebm_ghg_seed*`), finished at
  midnight CET on 2026-12-05/06.

## ac3: where the 4xCO2 warming happens (held-out run, years 11-50)

`pattern_4xco2.py` -> `pattern_4xco2.png`, `pattern_4xco2_numbers.csv`, `pattern_4xco2_maps.npz`.
Each map = mean over 20 particles and the 480 months of years 11-50, in K above the piControl climate.
Land = pixels inside the Natural Earth 110m land outline (29 % of the 3072 equal-area pixels).

Warming in K (seeds 1 / 3 / 4):

| | NorESM | without the new runs | with both new runs |
|---|---|---|---|
| globe | 3.17 | 2.04 / 1.55 / 1.65 | 2.90 / 3.00 / 3.39 |
| land | 5.04 | 3.02 / 2.25 / 2.52 | 4.26 / 4.42 / 5.25 |
| ocean | 2.42 | 1.64 / 1.27 / 1.29 | 2.35 / 2.43 / 2.63 |
| Arctic, north of 60N | 7.15 | 4.18 / 2.52 / 3.50 | 5.80 / 6.00 / 8.08 |
| 30-60N | 4.65 | 2.70 / 1.72 / 2.06 | 3.68 / 3.84 / 5.12 |
| tropics, 30S-30N | 3.01 | 1.81 / 1.55 / 1.53 | 2.93 / 2.97 / 2.97 |
| 30-60S | 1.29 | 1.30 / 0.99 / 0.89 | 1.46 / 1.57 / 1.84 |
| south of 60S | 1.83 | 1.90 / 1.65 / 1.61 | 1.80 / 2.01 / 1.67 |
| agreement of the two maps (correlation over pixels) | | 0.84 / 0.72 / 0.86 | 0.95 / 0.96 / 0.94 |
| typical error per pixel (RMSE, K) | | 1.73 / 2.30 / 2.06 | 0.81 / 0.73 / 0.91 |

Reading:
- With the new runs the map of the warming matches NorESM: land warms 1.5 times the global mean (NorESM 1.6), the
  Arctic 2.0-2.4 times (NorESM 2.25), the cool patch in the North Atlantic is there.
- What is left: seeds 1 and 3 warm the Arctic and the northern continents about 1 K too little; all three seeds
  warm the Southern Ocean belt (30-60S) 0.2-0.5 K too much.
- Without the new runs the map was too weak nearly everywhere north of 30S, by 2-4 K in the Arctic.

With the greenhouse-gas-only run alone (added 2026-12-06), seeds 1 / 3 / 4: globe 2.99 / 2.90 / 2.74, land
4.45 / 4.33 / 4.13, ocean 2.39 / 2.32 / 2.18, Arctic 6.28 / 6.17 / 6.31, 30-60N 3.73 / 3.87 / 3.77, tropics
2.95 / 2.76 / 2.53, 30-60S 1.50 / 1.54 / 1.43, south of 60S 2.09 / 1.92 / 1.75; agreement of the maps
0.96 / 0.97 / 0.97, typical error per pixel 0.67 / 0.67 / 0.75 K. This is the best match of the three training
sets; the Arctic and the northern continents are still about 1 K too cool in every seed.

## ac1: what cleaner air does to global temperature

NorESM: ssp370-lowNTCF minus ssp370 (same CO2 and methane, fewer aerosols and ozone-forming gases), three members
each. `noresm_cleaner_air_effect.py` -> `noresm_cleaner_air.npz`. ts of ssp370 r2, r3 was fetched for this
(`$SCRATCH/cmip6_extra/CMIP6/ScenarioMIP`, 2015-2054).
- Mean of three members: +0.09 K in 2031-40, +0.24 K in 2041-54.
- Any lowNTCF member minus any ssp370 member, 2041-54: +0.12 to +0.34 K. Two members of the same scenario differ by
  up to 0.18 K, so a single pair cannot pin the effect better than that.

Model: ssp370 rollout with the lowNTCF aerosol maps minus the rollout with ssp370's own maps, same trained model.
`build_lowntcf_maps.py` writes the maps in the rollout's layout (`$SCRATCH/effect_tests/ssp370_with_lowNTCF_maps.npz`;
checked: the same procedure applied to ssp370 reproduces the maps of a real ssp370 rollout exactly). Rollouts with
`--rollout-scenarios ssp370 --spatial-forcings-npz <that file>` (folder suffix `_ssp370_aerswap`); only 2015-2054 is
meaningful, later months use ssp370's own maps. `cleaner_air_effect.py` -> `cleaner_air_effect.png`;
series in `rollouts_cleaner_air/`.

Warming from cleaner air, K (seeds 1 / 3 / 4):

| | 2031-40 | 2041-54 |
|---|---|---|
| NorESM, 3-member mean | +0.09 | +0.24 (range +0.12 to +0.34) |
| without the new runs | -0.01 / +0.16 / -0.49 | -0.16 / +0.05 / -1.45 |
| with both new runs (this run was in their training) | +0.13 / +0.08 / +0.22 | +0.05 / +0.07 / +0.13 |
| with the greenhouse-gas-only run (fair test) | +0.01 / +0.14 / -0.05 | -0.08 / +0.12 / -0.18 |

Reading:
- Without the new runs the aerosol effect is wrong: two of three seeds cool when the air gets cleaner, seed 4 by
  1.45 K. That is the other side of the earlier finding that the maps carried 36-70 % of the warming: these models
  had learned "more aerosol, warmer".
- With both new runs the sign is right in all three seeds and the size is a quarter to a half of NorESM's (+0.05 to
  +0.13 against +0.24, NorESM range +0.12 to +0.34). These models saw ssp370-lowNTCF in training, so this is not a
  held-out test.
- The model's own two rollouts differ by about 0.1 K from year to year for no reason (random draws), about 0.03 K in
  a 14-year mean. So the model numbers are firm to about 0.05 K; the NorESM number is the less certain one.
- NorESM's difference also contains the ozone-forming gases; the model only sees black carbon and SO2. So even a
  perfect model need not reach the full +0.24 K.

## ad2: what the aerosols alone do to global temperature (1929-2014)

Truth: NorESM2-LM `hist-aer` (DAMIP), the historical period with only the aerosol emissions changing and the
greenhouse gases held at 1850; surface temperature of three members (r1-r3) fetched with
`scripts/fetch_noresm_single_forcing.py`. hist-aer published no black-carbon or SO2 maps, so the model gets the maps
of the historical run (same emissions).

Model: two rollouts per trained model, 86 years from January 1929, both with CO2 and CH4 held at their 1850 level
(the ocean-response input is then 0 K) and both started from the hist-aer state of January 1929:
- with the black-carbon and SO2 maps of 1929-2014,
- control: the maps of 1850 repeated every year.
The difference is what the aerosol maps do in the model. Files: `build_aerosol_only_scenario.py` writes the two
scenario files (checked: the same procedure applied to ssp370 reproduces the truth and the start state of a real
ssp370 rollout to 2e-6). Rollouts with the new opt-in switch `--rollout-scenarios ssp370 --custom-scenario-npz
<file>` (folders `*_custom-aeronly`, `*_custom-ctrl1850`). `aerosol_only_effect.py` -> `aerosol_only_effect.png`,
`aerosol_only_numbers.csv`; series in `rollouts_aerosol_only/`.

Temperature change from aerosols alone, K (seeds 1 / 3 / 4):

| | 1929-48 | 1970-89 | 1995-2014 |
|---|---|---|---|
| NorESM hist-aer, mean of 3 members (members) | -0.12 (-0.17 / -0.08 / -0.12) | -0.62 (-0.74 / -0.49 / -0.64) | -0.78 (-0.83 / -0.81 / -0.71) |
| without the new runs | -0.19 / -0.10 / -0.02 | -0.43 / -0.41 / -0.35 | -0.40 / -0.22 / -0.12 |
| with both new runs | -0.21 / -0.19 / -0.23 | -0.59 / -0.45 / -0.42 | -0.54 / -0.43 / -0.35 |
| with the greenhouse-gas-only run | -0.13 / -0.26 / -0.18 | -0.32 / -0.51 / -0.41 | -0.25 / -0.45 / -0.31 |

Control rollouts (everything at 1850) stay within 0.07 K of zero in all six models.

Reading:
- All six models cool when only the aerosols rise. Until about 1975 they follow NorESM (the models with both new
  runs lie inside the range of the three members).
- After about 1980 the models stop cooling and drift back, while NorESM keeps cooling to -0.8 K. By 1995-2014 the
  models with both new runs reach 45-70 % of NorESM's cooling, the models without them 15-50 %.
- Measured: the global mean of the SO2 input peaks in the 1980s (+0.29 in model units) and then falls to +0.21,
  while black carbon keeps rising (+0.22 to +0.55). The model's cooling has the shape of the SO2 input.
- Inference (not tested): NorESM keeps cooling after the SO2 peak because its ocean remembers the earlier cooling
  and because the emissions move to Asia; the model has an ocean-memory input only for CO2 and CH4, none for
  aerosols.
- Limits: the model's annual values are 12-month means that start in June 1929, NorESM's are calendar years. The
  period 1929-2014 of the historical run was in the training of every model (with the greenhouse gases rising), so
  the maps are not new to the models; what is new is the combination with CO2 at 1850.

## ag3: where the cooling from aerosols alone happens

`pattern_aerosol_only.py` -> `pattern_aerosol_only.png` (maps for 1995-2014, model minus NorESM, change by latitude),
`pattern_aerosol_only_numbers.csv` (all regions, both periods, every seed and member), `pattern_aerosol_only_maps.npz`.
NorESM: mean of the period minus the member's own 1850-1900, three members. Model: historical-maps rollout minus
1850-maps rollout, mean over 20 particles. `slide_aerosol_only.py` -> `aerosol_only_slide.png` (deck slide 12).

Share of NorESM's cooling that the model reaches (mean over the three seeds):

| | globe | land | ocean | north. hemisphere | south. hemisphere | Arctic | 30-60N | tropics | Europe + N. America, land | S + E Asia, land |
|---|---|---|---|---|---|---|---|---|---|---|
| 1970-89, without the new runs | 0.63 | 0.70 | 0.57 | 0.59 | 0.93 | 0.36 | 0.73 | 0.54 | 0.70 | 0.75 |
| 1970-89, with both new runs | 0.78 | 0.78 | 0.77 | 0.70 | 1.23 | 0.40 | 0.78 | 0.80 | 0.83 | 0.84 |
| 1995-2014, without the new runs | 0.31 | 0.31 | 0.30 | 0.24 | 0.54 | -0.04 | 0.35 | 0.30 | 0.38 | 0.49 |
| 1995-2014, with both new runs | 0.56 | 0.52 | 0.59 | 0.48 | 0.86 | 0.20 | 0.54 | 0.60 | 0.58 | 0.65 |

Change from 1970-89 to 1995-2014, K:

| | globe | land | ocean | Arctic | 30-60N | tropics | Europe + N. America, land | S + E Asia, land |
|---|---|---|---|---|---|---|---|---|
| NorESM, mean of 3 | -0.16 | -0.15 | -0.16 | -0.38 | +0.00 | -0.18 | +0.03 | -0.19 |
| without the new runs | +0.15 | +0.35 | +0.07 | +0.47 | +0.49 | +0.11 | +0.52 | +0.24 |
| with both new runs | +0.05 | +0.18 | -0.01 | +0.15 | +0.31 | +0.02 | +0.41 | +0.11 |

Reading:
- In 1995-2014 the model reaches about half of NorESM's cooling almost everywhere (land 0.52, ocean 0.59, tropics
  0.60, Europe and North America 0.58, South and East Asia 0.65, with both new runs). The miss is not confined to
  Asia. The Arctic is the exception (0.20): NorESM cools it by 1.5 K, the model by 0.3 K.
- Between the two periods NorESM does not warm back over Europe and North America (+0.03 K) although the emissions
  there fell; the model warms back by 0.4-0.5 K there. Over the ocean NorESM cools a further 0.16 K, the model does
  not move.
- This is what one expects if NorESM keeps a memory of the earlier cooling (ocean, sea ice) and the model answers
  only to the aerosol maps of the last months. It is an inference from the pattern, not a test: the same pattern
  would also appear if cooling made over Asia spreads over the whole northern hemisphere in NorESM and the model
  only cools where the aerosols are. A test that separates the two: give the model an ocean-memory input for the
  aerosols and repeat this rollout.
- Pattern correlation with NorESM, 1995-2014: 0.54 / 0.66 / 0.48 with both new runs, 0.61 / 0.13 / 0.09 without.

## Added 2026-12-06: the models with the greenhouse-gas-only run alone, on the two aerosol tests

- Cleaner air (fair test, these models never saw ssp370-lowNTCF): 2041-54 effect -0.08 / +0.12 / -0.18 K against
  +0.24 K in NorESM. Two of three seeds have the wrong sign. So the greenhouse-gas-only run fixes the CO2 effect but
  does not teach the model what the aerosols do after 2015; the right sign in the "both new runs" models came from
  having ssp370-lowNTCF itself in the training.
- Aerosols only, 1929-2014: cooling by 1995-2014 of 0.25 / 0.45 / 0.31 K against 0.78 K in NorESM; share of
  NorESM's cooling reached (seed mean) globe 0.43, land 0.41, ocean 0.44, Arctic 0.13, Europe and North America
  0.57, South and East Asia 0.51. Same picture as the other two training sets: right direction, follows NorESM
  until about 1970, then stops.
