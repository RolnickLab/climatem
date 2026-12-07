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

## Added 2026-12-06 (evening): models that also get the ocean response to aerosols

Question: does the cooling from aerosols alone keep growing after 1980, as in NorESM, once the model is told how a
slow ocean would have answered the aerosol history?

What was added (`data_params.spatial_forcing_ebm: true`, off by default): two numbers per month, the FaIR 3-layer
ocean surface response to the global mean of the black-carbon map and of the SO2 map (each minus its 1850 value),
scaled so that 1 is the mean of 1995-2014. The model adds `strength x number` to the global latent z2; the two
strengths are learned and start at 0. Assumption made here: the aerosol effect on the energy balance is proportional
to the global-mean input.

Six trainings (jobs 12081881-86, 120000 iterations, seeds 1, 3, 4): the two training sets from before, each with the
new input. Because the tests change the maps, the two numbers were recomputed for every test
(`build_scenarios_aerosol_memory.py`; its rebuilt ssp370 input equals the loader's to 2.4e-7).

Learned strengths (black carbon | SO2), seeds 1 / 3 / 4: with both new runs +0.02 / +0.04 / +0.04 | -0.08 / -0.09 /
-0.11; with the greenhouse-gas-only run +0.02 / +0.05 / +0.05 | -0.07 / -0.11 / -0.12. So black carbon warms and SO2
cools in all six models.

| test | NorESM2-LM | both new runs | both new runs + aerosol input | greenhouse-gas-only run | greenhouse-gas-only run + aerosol input |
|---|---|---|---|---|---|
| aerosols alone, 1970-89 (K) | -0.62 | -0.59 / -0.45 / -0.42 | -0.58 / -0.48 / -0.59 | -0.32 / -0.51 / -0.41 | -0.43 / -0.42 / -0.49 |
| aerosols alone, 1995-2014 (K) | -0.78 | -0.54 / -0.43 / -0.35 | -0.55 / -0.48 / -0.53 | -0.25 / -0.45 / -0.31 | -0.38 / -0.34 / -0.36 |
| cleaner air, 2041-54 (K) | +0.24 | +0.05 / +0.07 / +0.13 | +0.08 / +0.23 / +0.21 | -0.08 / +0.12 / -0.18 | +0.03 / +0.08 / -0.09 |
| 4xCO2, years 11-50 (K) | 3.17 | 2.90 / 3.00 / 3.39 | 2.95 / 3.26 / 3.55 | 2.99 / 2.90 / 2.74 | 2.94 / 2.92 / 2.53 |
| 4xCO2, years 51-85 (K) | 3.51 | 3.02 / 3.15 / 3.57 | 3.05 / 3.43 / 3.74 | 3.15 / 3.05 / 3.01 | 3.10 / 3.07 / 2.74 |
| ssp370 rise 2015-24 to 2090-99 (K) | 2.10 | 1.90 / 2.19 / 2.60 | 1.92 / 2.34 / 2.97 | 2.44 / 1.94 / 3.12 | 2.64 / 2.01 / 2.77 |
| same with the maps held at 2015 (K) | - | 1.93 / 1.87 / 2.30 | 1.94 / 2.01 / 2.49 | 1.90 / 1.66 / 2.20 | 1.95 / 1.67 / 1.49 |

What it shows:
- The cooling from aerosols alone still stops after about 1980 in all six new models. The new input does not fix it.
- The reason is visible in the input itself: the SO2 number is 0.77 in the 1960s, 1.03 in the 1970s, 1.14 in the
  1980s and about 1.0 afterwards, so it carries no further cooling after 1980. The black-carbon number keeps rising
  (0.51 in the 1970s, 1.19 in 2010-14) and its learned strength is a warming one. NorESM cools by a further 0.16 K
  between 1970-89 and 1995-2014 although the global-mean SO2 input no longer rises, so in NorESM the later cooling
  does not come from the global amount of SO2 with a delay.
- Cleaner air: with both new runs plus the new input, two of three seeds reach NorESM's warming (+0.23, +0.21 against
  +0.24); before, none did. With the greenhouse-gas-only run the warming stays near zero. The year-to-year spread
  of this difference is about 0.08 K, so changes of 0.1 K between single seeds are not safe to read.
- 4xCO2 and ssp370 are about as before; seed 4 gets worse in both groups on one of the two tests.
- Control rollouts with the 1850 maps sit at -0.19 and -0.17 K in 1995-2014 for seeds 1 and 3 of the
  greenhouse-gas-only group with the new input (all other models within 0.07 K of zero). The effect numbers above
  are differences to that control, so they are not shifted by it.

Figures: `aerosol_only_effect_aerosol_input.png`, `cleaner_air_effect_aerosol_input.png`,
`pattern_aerosol_only_aerosol_input.png` (scripts called with `--suffix=_aerosol_input`). Rollout means:
`rollouts_aerosol_only/gmst_{sfaer,ghgaer}_s{n}_{aer,ctrl}.npz`, `rollouts_cleaner_air/gmst_{sfaer,ghgaer}_s{n}_swap.npz`,
`../2026-12-04_single_forcing_runs/rollouts_aerosol_memory/`.

By region (`pattern_aerosol_only_aerosol_input.png`, numbers in `pattern_aerosol_only_numbers_aerosol_input.csv`),
share of NorESM's cooling that the seed mean reaches in 1995-2014, without -> with the new input:
both new runs: globe 0.56 -> 0.66, land 0.52 -> 0.62, ocean 0.59 -> 0.69, Arctic 0.20 -> 0.33, Europe and North
America 0.58 -> 0.70, South and East Asia 0.65 -> 0.69; greenhouse-gas-only run: globe 0.43 -> 0.46, Arctic
0.13 -> 0.24, Europe and North America 0.57 -> 0.60. The new input adds a little cooling everywhere, as expected
from one global number, and does not change the shape of the error: the model still cools too little north of
30N. Change from 1970-89 to 1995-2014 over Europe and North America: NorESM +0.03 K, models +0.34 to +0.41 K with
or without the new input, so the models still warm back there while NorESM does not.

## an1: does a region stay cold in NorESM after the SO2 above it has gone down?

`region_so2_vs_cooling.py` -> `region_so2_vs_cooling.png`, `region_so2_vs_cooling.csv`. Same test as above (only
the aerosols change). For each region: the SO2 the model reads above it (change since 1850, 1 = its highest 5-year
mean), NorESM's temperature change (hist-aer, 3 members) and the model's (trained with both new runs and the ocean
response to aerosols, seeds 1 / 3 / 4).

| region | SO2, 1970-89 -> 1995-2014 | NorESM2-LM (K) | model, seeds 1 / 3 / 4 (K) |
|---|---|---|---|
| Europe and North America, land | 0.93 -> 0.35 | -1.60 -> -1.57 | -1.64 -> -1.33, -1.46 -> -0.91, -1.30 -> -1.06 |
| South and East Asia, land | 0.36 -> 0.82 | -1.27 -> -1.46 | -1.18 -> -1.06, -1.01 -> -0.93, -1.11 -> -1.01 |
| whole globe | 0.97 -> 0.83 | -0.62 -> -0.78 | -0.58 -> -0.55, -0.48 -> -0.48, -0.59 -> -0.52 |

Answer: yes. Over Europe and North America SO2 falls to about a third of its highest value and NorESM stays as cold
as before (+0.03 K); the model warms back by 0.24 to 0.55 K. Over South and East Asia SO2 more than doubles and
NorESM cools by a further 0.19 K; the model does not cool further (+0.08 to +0.11 K). So in NorESM a region's
temperature does not simply follow the SO2 above it, and the model loses cooling where SO2 falls without gaining
any where it rises. Why NorESM behaves this way is not tested here.

## ao3: does the ocean next to Europe and North America stay cold in NorESM?

`region_so2_vs_cooling.py --regions=ocean` -> `region_so2_vs_cooling_ocean.png/.csv`. Same test and same model as
in an1; the land of Europe and North America next to the ocean at the same latitudes.

| region | SO2, 1970-89 -> 1995-2014 | NorESM2-LM (K) | model, seeds 1 / 3 / 4 (K) |
|---|---|---|---|
| Europe and North America, land, 30-65N | 0.93 -> 0.35 | -1.60 -> -1.57 | -1.64 -> -1.33, -1.46 -> -0.91, -1.30 -> -1.06 |
| ocean, 30-65N | 0.98 -> 0.82 | -1.00 -> -1.06 | -0.79 -> -0.64, -0.70 -> -0.55, -0.66 -> -0.50 |
| ocean, 0-65N | 0.86 -> 0.91 | -0.94 -> -1.08 | -0.75 -> -0.66, -0.65 -> -0.62, -0.71 -> -0.59 |

Answer: yes. In NorESM the ocean at 30-65N is 1.0 K colder than in 1850-1900 from the 1970s on and stays there
(-1.06 K in 1995-2014). The SO2 above that ocean has fallen only a little (to 0.82 of its highest value), much less
than above the land (0.35). So the land of Europe and North America stays cold next to an ocean that stays cold.
This fits the idea that the ocean keeps the land cold; it does not prove it, because NorESM offers no run in
which only the land's SO2 changes.
Two things about the model: over this ocean it reaches only 0.7 K of cooling at its coldest (NorESM 1.0 K), so it
cools the northern ocean too little from the 1970s on, not only after 1980; and it warms the ocean back by 0.15 K
in all three seeds while NorESM's ocean does not warm back.

## aq2: would an ocean input per hemisphere help, and what would it change in the model?

Rough check without training: `fit_slow_inputs.py`. For each region NorESM's aerosol-only temperature change
1930-2014 is fitted with (a) the SO2 above the region alone, (b) that plus the 3-layer ocean response to the
global SO2, (c) that plus the ocean response to the SO2 of the region's own hemisphere. "error" is the mean misfit
in K, "change" the fitted change from 1970-89 to 1995-2014.

| region | NorESM change | (a) SO2 above the region | (b) + ocean response, global SO2 | (c) + ocean response, own hemisphere |
|---|---|---|---|---|
| Europe and North America, land | +0.03 | error 0.59, change +1.00 | error 0.19, change +0.04 | error 0.19, change +0.03 |
| South and East Asia, land | -0.19 | error 0.45, change -0.97 | error 0.17, change -0.13 | error 0.17, change -0.13 |
| ocean 30-65N | -0.07 | error 0.14, change +0.17 | error 0.11, change +0.09 | error 0.11, change +0.08 |
| ocean 30S-30N | -0.17 | error 0.12, change -0.28 | error 0.10, change -0.13 | error 0.10, change -0.13 |
| Arctic, north of 65N | -0.47 | error 0.67, change +0.73 | error 0.49, change -0.35 | error 0.49, change -0.35 |
| southern hemisphere | -0.16 | error 0.10, change +0.04 | error 0.09, change -0.03 | error 0.09, change -0.04 |
| globe | -0.16 | error 0.13, change +0.11 | error 0.09, change -0.05 | same as (b) |

What it shows:
- A split by hemisphere adds nothing. Nearly all the SO2 is in the north, so the northern number is the global
  number times 1.9 (correlation 0.9999), and (c) equals (b) in every row.
- NorESM's regions follow the global slow number, not the SO2 above them. For the land of Europe and North America
  the SO2 above it alone gives an error of 0.59 K and a warming back of 1.0 K that NorESM does not have; with the
  global slow number the error is 0.19 K and the weight of the local SO2 drops to zero.
- Each region needs its own strength for that number (fit weights: Europe and North America -10, South and East
  Asia -6, ocean 30-65N -6, tropical ocean -2). The model as it is cannot give that: the number is added to the
  global latent z2, which has one pattern for the whole globe, the same one it uses for CO2.
- The fit does not explain everything: for the globe it gives -0.05 K of the further -0.16 K after 1980.

Proposal (`architecture_aerosol_input.png`, drawn by `draw_architecture_options.py`): give the two numbers that
already exist (ocean response to global black carbon and to global SO2) to every local latent directly, next to z2,
so that each local latent learns its own strength. No new input data and no new test files are needed.
Alternative not chosen first: a second global latent for aerosols. It keeps the two-level structure, but the model
would have to tell two global latents apart from temperature alone, and one seed in three already goes wrong.

Limits of this check: SO2 only (no black carbon); SO2 before 1929 is a straight line from zero in 1850; a fit with
free weights shows what the inputs could explain, not what the trained model will learn. The fit uses the
aerosol-only run, which is our test run: the choice of design is therefore no longer independent of that test.

## ar1: result of the proposal - the ocean response to aerosols sent to every local latent (2026-12-07)

Three new trainings (seeds 1, 3, 4; 120000 iterations), the same as "both new runs + ocean response to aerosols"
except for one switch: `model_params.aerosol_response_target: "local"`. The two numbers (ocean response to global
black carbon and to global SO2) are no longer added to the global latent z2. They are added to the next value of
each of the 48 local latents, with one learned strength per latent and per number (all zero at the start).

Result: it does not help. The regions still follow the SO2 above them, and the global cooling is weaker than before.

Does the land of Europe and North America stay cold after its SO2 falls? Change from 1970-89 to 1995-2014 in the
test with aerosols alone (`region_so2_vs_cooling_local.png`, `.csv`):

| | NorESM2-LM | sent to z2 (seeds 1 / 3 / 4) | sent to every local latent (seeds 1 / 3 / 4) |
|---|---|---|---|
| Europe and North America, land | +0.03 K | +0.31 / +0.55 / +0.24 K | +0.30 / +0.31 / +0.21 K |
| South and East Asia, land | -0.19 K | +0.11 / +0.08 / +0.10 K | +0.19 / -0.00 / +0.06 K |
| ocean 30-65N | -0.07 K | +0.15 / +0.15 / +0.16 K | +0.13 / +0.14 / +0.14 K |

Global mean, the same three tests as before (`aerosol_only_effect_aerosol_local.png`,
`cleaner_air_effect_aerosol_local.png`):

| test | NorESM2-LM | maps only | sent to z2 | sent to every local latent |
|---|---|---|---|---|
| aerosols alone, 1970-89 | -0.62 K | -0.59 / -0.45 / -0.42 | -0.58 / -0.48 / -0.59 | -0.46 / -0.37 / -0.43 |
| aerosols alone, 1995-2014 | -0.78 K | -0.54 / -0.43 / -0.35 | -0.55 / -0.48 / -0.53 | -0.40 / -0.38 / -0.35 |
| cleaner air, 2041-54 | +0.24 K | +0.05 / +0.07 / +0.13 | +0.08 / +0.23 / +0.21 | +0.01 / +0.09 / +0.10 |
| abrupt 4xCO2, years 11-50 | 3.17 K | | 2.95 / 3.26 / 3.55 | 2.93 / 3.12 / 3.57 |
| ssp370, last 10 years minus first 10 | 2.10 K | | 1.92 / 2.34 / 2.97 | 2.08 / 1.90 / 4.10 |

Rollout with the 1850 aerosol maps (should stay at zero), 1995-2014: +0.00 / -0.11 / -0.08 K.
ssp370 with the aerosol maps held at 2015 rises by 1.79 / 2.08 / 2.37 K. Seed 4 runs away after 2070 with the real
maps (4.10 K), as seed 4 of the earlier version did to a smaller degree.

What the trained models hold (`local_aerosol_scale`, 48 latents x 2 numbers, read from `model.pth`):
- SO2: mean +0.02 / +0.11 / +0.11, range -0.62..+0.59 / -1.04..+0.98 / -0.87..+1.63; negative (cooling direction
  of the latent, not yet of the temperature) in 23 / 16 / 21 of 48 latents.
- Black carbon: mean +0.03 / +0.09 / +0.08, range up to -0.61..+0.93.
- Strength of z2's answer to CO2 (`forcing_scale`): 0.296 / 0.308 / 0.257, as in the earlier runs.
The strengths are large and differ in sign from latent to latent. What temperature pattern they add up to has not
been drawn yet (it needs the decoder), so "no common direction" is a statement about the latents only.

Reading (mine) and its test: see the next section, av2. The first half held (the warming back comes from the SO2
map above the region); the second half was wrong (the new link does learn a lasting cooling).

Technical note: one of the 18 rollouts (seed 4, 2015 maps) failed with "pickle data was truncated" while reading the
statistics file, because several rollouts started in the same second and one of them was rewriting that file. It ran
through when started again alone.

`region_so2_vs_cooling.py` got the option `--suffix=_name`, so a second model does not overwrite the first figure.

## av2: which input makes Europe and North America warm back - the aerosol maps or the slow number? (2026-12-07)

Test: in the trained models the two aerosol inputs are switched on one at a time, in the test with aerosols alone
(1929-2014, CO2 and CH4 at 1850). "Maps only" = historical black-carbon and SO2 maps, slow number at zero
(`mapsonly.npz`). "Slow number only" = maps of 1850, historical slow number (`slowonly.npz`). Each is the difference
to the rollout with both at 1850. 12 rollouts: two scenarios x two model versions x seeds 1, 3, 4. Figure
`aerosol_paths_split.png`, numbers `aerosol_paths_split.csv`, script `aerosol_paths_split.py`.

Land of Europe and North America, 1970-89 -> 1995-2014 (NorESM2-LM: -1.60 -> -1.57 K, change +0.03):

| model version | inputs on | seed 1 | seed 3 | seed 4 |
|---|---|---|---|---|
| slow number to local latents | both | -1.41 -> -1.10 (+0.30) | -1.41 -> -1.11 (+0.31) | -1.33 -> -1.12 (+0.21) |
| slow number to local latents | maps only | -0.70 -> -0.32 (+0.38) | -0.30 -> +0.04 (+0.34) | -0.34 -> +0.04 (+0.39) |
| slow number to local latents | slow number only | -0.75 -> -0.74 (+0.01) | -1.18 -> -1.26 (-0.07) | -1.29 -> -1.28 (+0.01) |
| slow number to z2 | both | -1.64 -> -1.33 (+0.31) | -1.46 -> -0.91 (+0.55) | -1.30 -> -1.06 (+0.24) |
| slow number to z2 | maps only | -1.34 -> -1.07 (+0.27) | -1.18 -> -0.73 (+0.45) | -0.88 -> -0.68 (+0.20) |
| slow number to z2 | slow number only | -0.80 -> -0.67 (+0.13) | -0.50 -> -0.35 (+0.15) | -0.92 -> -0.68 (+0.25) |

Whole globe, 1995-2014 (NorESM2-LM -0.78 K):

| model version | both | maps only | slow number only |
|---|---|---|---|
| slow number to local latents | -0.39 / -0.38 / -0.35 | -0.12 / -0.08 / -0.14 | -0.26 / -0.38 / -0.29 |
| slow number to z2 | -0.55 / -0.48 / -0.52 | -0.40 / -0.36 / -0.30 | -0.38 / -0.25 / -0.36 |

What it shows:
- In the version with the slow number sent to the local latents, the slow number alone keeps Europe and North
  America cold after 1980, as NorESM does (change +0.01 / -0.07 / +0.01 K), and it carries most of the cooling there
  (-0.7 to -1.3 K). The new link does what it was built for.
- The warming back comes from the map link alone: with the maps only, the region warms back by 0.34 to 0.39 K, and
  by 1995-2014 the maps cool it by almost nothing. Both inputs together give about the sum of the two.
- In the version with the slow number sent to z2, both inputs warm back (maps +0.20 to +0.45 K, slow number +0.13
  to +0.25 K), and the maps carry most of the regional cooling.
- Globally the two inputs add up in both versions. The version with local latents loses on the global total
  because its maps cool the globe by only about 0.1 K (0.3 to 0.4 K in the z2 version).

Not tested: a model that has the slow number on the local latents and no aerosol maps at all.

## ax2: how our steps compare with Clark et al. 2026 (arXiv 2606.07928) and with ArchesClimate (2026-12-07)

Read through the web tool. Clark et al.: abstract to section 3.1.1 word for word, the later sections not.
ArchesClimate forced-response paper (arXiv 2605.16929): sections 1 to 4.4.1.

Clark et al. (emulator of the SHiELD atmosphere model):
- Problem in their words: the earlier emulators were "trained on datasets where the SST and CO2 are correlated,
  limiting their ability to accurately learn their separate effects".
- Fix 1, new training data: nine 5-year simulations in which CO2 is drawn at random every 30 days between a quarter
  and four times the reference value, while sea surface temperature follows a fixed warming. The random values are
  drawn evenly on a log scale; this is what "logarithmic centering" refers to (it is not a transform of the input).
- Fix 2: the ocean is a simple physics model (slab ocean), not learned. Sea surface temperature is prescribed in
  training.
- Fix 3: after each step a constant is added to the temperature everywhere so that energy is conserved.
- Their training also holds runs at 1x, 2x and 4x CO2, so the abrupt-4xCO2 level is inside their training data.
- The word "causal" does not appear in the part that was read.

ArchesClimate (emulator of IPSL-CM6A-LR): trained on historical, piControl and five SSPs; abrupt-4xCO2 and the
single-forcing runs are tests only. Its main model jumps to near its final state within five years of 4xCO2 and
warms only 0.98 K afterwards. To learn each forcing's own effect it hides forcing inputs at random during training.

Our steps, sorted by kind (the sorting is ours):
| step | kind | counterpart |
|---|---|---|
| historical + SSPs only: fast and slow answer to CO2, and CO2 and aerosols, cannot be told apart | finding | same starting point as Clark |
| ocean timing from FaIR as an input | physics knowledge from outside | Clark's physics ocean |
| greenhouse-gas-only run (and cleaner-air run) in the training | extra data with the causes separated | Clark's random-CO2 runs; ours exist in the CMIP archive |
| slow ocean answer to aerosols as an input, to z2 and then to the local latents | hand-built input; second design chosen while looking at the test run | none |
| (not done) hiding inputs at random during training | training procedure | ArchesClimate |
| (not done) energy correction of the output | correction after the fact | Clark |

Correction of an earlier statement of mine: "CO2 on a log scale is Clark's trick, we tried it" was wrong. Our log-CO2
input (2026-11-29) is a transform of the input; Clark's log scale is only how the random CO2 values are drawn.
