# 2026-12-04: single-forcing NorESM2-LM runs added to the training

Question: the model with aerosol maps gives too little warming at 4xCO2, because during training the maps and CO2
always change together and the maps take part of the warming. Does it help to also train on runs where CO2 rises
while the aerosols stay at their 1850 level?

## Data (downloaded 2026-12-04, job 12059992, 6 minutes)

Source: original ESGF NetCDF files, taken from the ALCF (Globus) and ORNL servers; size and SHA256 of every file
checked against the index. The public cloud copies (Google, AWS) hold only temperature for these runs, so they were
not usable. Script: `scripts/fetch_noresm_single_forcing.py`. 385 files, 21.6 GB, under
`$SCRATCH/cmip6_extra/CMIP6/{DAMIP,AerChemMIP}/NCC/NorESM2-LM/`.

| run | members | years | what changes |
|---|---|---|---|
| hist-GHG (DAMIP) | r1, r2, r3 | 1850-2020 | greenhouse gases as observed, aerosols stay at 1850 |
| ssp245-GHG (DAMIP) | r1 | 2021-2100 | continues hist-GHG along ssp245, aerosols stay at 1850 |
| ssp370-lowNTCF (AerChemMIP) | r1, r2, r3 | 2015-2054 | CO2 and methane of ssp370, cleaner air |

Variables: ts, co2mass, ch4global (Amon), mmrbc, so2 (AERmon). 1pctCO2 was NOT taken (user decision).
Only member r1 is used in training (as for the other scenarios); r2 and r3 are on disk for later.

## Checks (member r1)

`check_downloaded_runs.py` -> `new_runs_global_means.png`, `global_means.npz`;
`check_aerosol_maps.py` -> `new_runs_aerosol_inputs.png`, `aerosol_inputs.npz`.

- hist-GHG + ssp245-GHG: 3012 months, no gap between the two runs, grid 96 x 144. CO2 and methane are identical to
  historical + ssp245.
- ssp370-lowNTCF: 480 months, no gap. CO2 and methane are identical to ssp370 up to 2054.
- Global temperature above 1850-1900 (K):

  | run | 1951-1980 | 1995-2014 | 2041-2054 | 2081-2100 |
  |---|---|---|---|---|
  | historical + ssp245 | 0.01 | 0.56 | 1.34 | 2.04 |
  | historical + ssp370 | 0.01 | 0.56 | 1.36 | 2.80 |
  | hist-GHG + ssp245-GHG | 0.38 | 0.82 | 1.45 | 2.00 |
  | ssp370-lowNTCF | - | - | 1.63 | - |

  Without the aerosol cooling the 20th century is 0.3-0.4 K warmer, as expected.
- Aerosol input as the model sees it (0 = mean of historical, 1 = one standard deviation; global mean):
  hist-GHG + ssp245-GHG stays at -0.21 (black carbon) and -0.18 (SO2) for all 251 years. That is the 1850 level and
  the same value the 4xCO2 test uses. In historical the black carbon input rises from -0.21 to +0.56.
  ssp370-lowNTCF falls from +0.56 to +0.15 by 2054, close to ssp245.

## How the runs enter the training (opt-in)

New data settings `extra_train_runs` and `extra_train_data_dir` (default: none, nothing changes). Each extra run is
one more training scenario:
- `hist-GHG+ssp245-GHG`: the two runs joined into one series 1850-2100, handled like historical (its own CO2 history).
- `ssp370-lowNTCF`: handled like an SSP (CO2 history before 2015 taken from historical).
Temperature has the piControl seasonal cycle removed and everything is scaled with the historical statistics, exactly
like the SSPs. The statistics are NOT recomputed, so kelvin conversion and all earlier runs stay comparable.
The extra runs are never loaded for testing or rollouts.

Training samples: 2279 from hist-GHG+ssp245-GHG and 372 from ssp370-lowNTCF, next to about 3000 from historical,
ssp126 and ssp245. So about half of the training now comes from the new runs.

Code: `climatem/data_loader/cmip6_dataset.py` (`_load_extra_run`), `climatem/data_loader/causal_datamodule.py`
(`_append_samples`, loop in `_setup_train_val`), `climatem/config.py`, `scripts/main_picabu.py`. Not committed.
Config (local): `configs/single_param_file_condition_attention_B_ebm_sf_mila.json` = the model with aerosol maps and
FaIR ocean timing (`attention_B_ebm`) plus the two extra runs.

Note for reading the ssp370 test: ssp370-lowNTCF has the CO2 and methane of ssp370 up to 2054, so the first 40 years
of the ssp370 test are no longer a CO2 path the model has never seen. The 4xCO2 test is untouched.

## Runs (launched 2026-12-04 23:39-23:45 CET)

| seed | training job | folder | rollouts (4xCO2, ssp370, ssp370 with maps held at 2015) |
|---|---|---|---|
| 1 | 12060166 | `attention_B_ebm_sf_seed1` | 12060255, 12060256, 12060257 |
| 3 | 12060224 | `attention_B_ebm_sf_seed3` | 12060273, 12060274, 12060275 |
| 4 | 12060225 | `attention_B_ebm_sf_seed4` | 12060276, 12060277, 12060278 |

120000 iterations each, 5 h 13-19 min. All 12 jobs completed.

## Result (2026-12-05)

Figure: `gmst_before_after_single_forcing.png` (script `plot_before_after.py`). Purple = the same model and seeds
trained without the new runs (`../2026-11-26_forcing_memory/rollouts_ebm_maps`), blue = with them. Numbers in
`rollouts/summary_*.csv`, annual series in `rollouts/gmst_sfebm_s{1,3,4}_{4x,370,370frozen}.npz`.

Held-out 4xCO2, global warming in K (seeds 1 / 3 / 4):

| | years 11-50 | years 51-85 | error over all 85 years (RMSE) |
|---|---|---|---|
| NorESM2-LM | 3.17 | 3.51 | |
| without the new runs | 2.04 / 1.55 / 1.65 | 2.11 / 1.58 / 1.70 | 1.25 / 1.74 / 1.63 |
| with the new runs | 2.90 / 3.00 / 3.39 | 3.02 / 3.15 / 3.57 | 0.43 / 0.33 / 0.27 |

ssp370 (seeds 1 / 3 / 4):

| | rise 2015-24 to 2090-99 | same, aerosol maps held at 2015 | part of the rise that needs the maps | RMSE |
|---|---|---|---|---|
| NorESM2-LM | 2.10 | | | |
| without the new runs | 2.31 / 2.24 / 5.07 | 1.25 / 1.42 / 1.54 | 46 / 36 / 70 % | 0.38 / 0.22 / 2.42 |
| with the new runs | 1.90 / 2.19 / 2.60 | 1.93 / 1.87 / 2.30 | -2 / 15 / 12 % | 0.16 / 0.22 / 0.38 |

Learned strength on the FaIR ocean input: 0.302 / 0.334 / 0.223 (without the new runs 0.248 / 0.276 / 0.298).

What this shows:
- At 4xCO2 the model now reaches 2.9-3.4 K in years 11-50 against 3.17 K in NorESM; before it reached 1.6-2.0 K.
  The error over the 85 years fell by a factor of three to six in every seed.
- Seeds 1 and 3 stay about 0.4 K below NorESM after year 50 (3.0-3.15 against 3.51 K); seed 4 matches (3.57 K).
- On ssp370 the warming no longer depends on the aerosol maps: holding the maps at 2015 changes the rise by at
  most 15 %, before by 36-70 %. Seed 4 no longer runs away (3.4 K in the last decade, NorESM 2.9 K; before 6.2 K).
- The learned strength does not explain the change (it fell in seed 4, whose 4xCO2 answer rose most), as found
  before.

Limits of this result:
- ssp370-lowNTCF has the CO2 and methane of ssp370 up to 2054, so the ssp370 numbers above are not a test on an
  unseen CO2 path any more. The 4xCO2 numbers are not affected.
- Both new runs were added together, so this run does not say which of the two does the work. hist-GHG +
  ssp245-GHG is the one with aerosols at the 1850 level, the same as in the 4xCO2 test (my reading: it is the
  likely cause; not tested).
- The model still sees the 1850 aerosol maps in the 4xCO2 test; no rollout with 2015 maps was made for the new models.

## Second round: only hist-GHG + ssp245-GHG added (launched 2026-12-05 18:00 CET)

Purpose: see which of the two additions does the work, and get the ssp370 test back on a CO2 path the model has not
seen. Config (local): `configs/single_param_file_condition_attention_B_ebm_ghg_mila.json`.

| seed | training job | folder | rollouts (4xCO2, ssp370, ssp370 with maps held at 2015) |
|---|---|---|---|
| 1 | 12074634 | `attention_B_ebm_ghg_seed1` | 12074702, 12074703, 12074704 |
| 3 | 12074635 | `attention_B_ebm_ghg_seed3` | 12074705, 12074706, 12074707 |
| 4 | 12074636 | `attention_B_ebm_ghg_seed4` | 12074708, 12074709, 12074710 |

Results (all 12 jobs COMPLETED, trainings 5 h 15-20 min; evaluated into `rollouts_ghg_only/`, third colour in
`gmst_before_after_single_forcing.png`), seeds 1 / 3 / 4:

| | NorESM | without the new runs | with both new runs | with the greenhouse-gas-only run |
|---|---|---|---|---|
| 4xCO2, years 11-50 (K) | 3.17 | 2.04 / 1.55 / 1.65 | 2.90 / 3.00 / 3.39 | 2.99 / 2.90 / 2.74 |
| 4xCO2, years 51-85 (K) | 3.51 | 2.11 / 1.58 / 1.70 | 3.02 / 3.15 / 3.57 | 3.15 / 3.05 / 3.01 |
| 4xCO2, annual RMSE (K) | | 1.25 / 1.74 / 1.63 | 0.43 / 0.33 / 0.27 | 0.34 / 0.42 / 0.53 |
| ssp370 rise 2015-24 to 2090-99 (K) | 2.10 | 2.31 / 2.24 / 5.07 | 1.90 / 2.19 / 2.60 | 2.44 / 1.94 / 3.12 |
| same, maps held at 2015 (K) | | 1.25 / 1.42 / 1.54 | 1.93 / 1.87 / 2.30 | 1.90 / 1.66 / 2.20 |
| share of the rise that needs the maps | | 46 / 36 / 70 % | -2 / 15 / 12 % | 22 / 14 / 29 % |
| ssp370, annual RMSE (K) | | 0.38 / 0.22 / 2.42 | 0.16 / 0.22 / 0.38 | 0.43 / 0.15 / 0.80 |
| learned strength on the ocean-timing input | | 0.248 / 0.276 / 0.298 | 0.302 / 0.334 / 0.223 | 0.269 / 0.327 / 0.223 |

Reading:
- The greenhouse-gas-only run alone is enough for the 4xCO2 test: all three seeds reach 2.7-3.0 K in years 11-50
  (NorESM 3.17), against 1.5-2.0 K without it. So it is this run, not ssp370-lowNTCF, that fixes 4xCO2.
- ssp370 is now a fair test again (its CO2 path was not in the training). Seeds 1 and 3 are within 0.35 K of
  NorESM's rise; seed 4 is 1.0 K too warm by the end of the century (3.92 K against 2.92 K in 2090-99).
- The maps carry 14-29 % of the ssp370 rise, more than with both new runs (at most 15 %) and less than without
  (36-70 %).
- The effect tests on these models (cleaner air, aerosols only, regional pattern) are in
  `../2026-12-05_effect_tests/README.md`.
