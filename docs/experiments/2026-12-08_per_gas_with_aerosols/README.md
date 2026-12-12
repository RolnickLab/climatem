# 2026-12-08 — does CH4 get the right sign once the model sees the aerosols?

Question: with one learned strength per gas and no aerosol input, all three seeds learned that CH4 cools
(`../2026-12-07_per_gas_strength/`). A fit without any training said the missing aerosols explain about half of
that. So: give the model the aerosols and train again. No new code, only settings.

## What was trained (120000 iterations each)

- A, two seeds: one strength per gas, aerosol maps on, plus the ocean's answer to the global-mean aerosols into z2.
  Training runs as before: historical, ssp126, ssp245.
- B, one seed: the same, plus two more NorESM2-LM runs in training: greenhouse gases only
  (hist-GHG + ssp245-GHG) and cleaner air (ssp370-lowNTCF).

## Result

Learned strength of the ocean's answer to each gas (equal strengths = the split the ocean model gives):

| model | CO2 | CH4 | CH4 / CO2 |
|---|---|---|---|
| no aerosol input, seeds 1 / 2 / 3 (2026-12-07) | +0.35 / +0.32 / +0.39 | -0.40 / -0.25 / -0.34 | -1.16 / -0.79 / -0.85 |
| A: aerosols, seed 1 | +0.43 | +0.03 | 0.07 |
| A: aerosols, seed 2 | +0.39 | +0.12 | 0.31 |
| B: aerosols + the two extra runs, seed 1 | +0.35 | +0.17 | 0.48 |

Tests (global mean, years 41-50, kelvin; from `eval_abrupt-4xCO2/summary.csv` and `eval_ssp370/summary.csv`):

| model | abrupt-4xCO2 (NorESM 3.06) | ssp370 (NorESM 1.68) |
|---|---|---|
| A, seed 1 | 1.93 | 1.90 |
| A, seed 2 | 1.34 | 2.06 |
| B, seed 1 | 3.16 | 1.66 |

What it shows:

1. **With the aerosols as input, CH4 no longer cools.** The CH4 strength is positive in all three new models; without
   the aerosols it was negative in all three.
2. **It is still too weak.** The model gives CH4 7 % and 31 % (A) and 48 % (B) of the weight it gives CO2; the ocean
   model's split would be 100 %.
3. The two extra runs move it further in the right direction (48 % against 7 % and 31 %), from one seed only.
4. A is far too cold in abrupt-4xCO2 (1.3 and 1.9 K against 3.06 K). The earlier models with aerosol maps, the same
   training runs and ONE shared strength were just as cold (1.55 to 2.05 K,
   `../2026-11-26_forcing_memory/rollouts_ebm_maps/summary_abrupt-4xCO2.csv`), so this comes with "aerosol maps and
   only these training runs", not with the per-gas strengths. B is close (3.16 K), as the earlier models with the
   two extra runs were (2.99 to 3.60 K).

## Effect of each gas in kelvin (added 2026-12-08, 14:35 CET)

Four ssp370 rollouts per model: gases as they are, CO2 held at its first month, CH4 held, both held (the aerosol
inputs are left as they are in all four). Effect = global mean of the last 10 years as is, minus the same with the
gas held. Numbers from `../2026-12-07_per_gas_strength/per_gas_strength.csv` (all nine models).

| model | effect of CO2 [K] | effect of CH4 [K] | change over the century with both gases held [K] |
|---|---|---|---|
| ocean model alone | +1.58 | +0.22 | |
| no aerosol input, seeds 1 / 2 / 3 | +2.00 / +2.68 / +2.70 | -0.34 / -0.18 / -0.30 | -0.04 / +0.03 / -0.06 |
| A: aerosols, seed 1 | +1.36 | +0.02 | +0.85 |
| A: aerosols, seed 2 | +1.33 | +0.02 | +1.14 |
| B: aerosols + the two extra runs, seed 1 | +1.79 | +0.16 | -0.19 |

- A: CH4 has no effect (+0.02 K), and with both gases held the model still warms by 0.85 and 1.14 K. That warming
  can only come from the aerosol inputs. So A puts about 1 K of the century's warming on the aerosols and too
  little on CO2 (1.3 K against 1.58 K). This also explains why A is too cold in abrupt-4xCO2, where the aerosols
  do not change (reading, ours).
- B: CH4 warms by 0.16 K (ocean model 0.22 K), CO2 by 1.79 K (1.58 K), and with both gases held the model changes
  by -0.19 K. This is the closest to the ocean model's split of all models that had to find the split themselves.
  One seed; a second seed was started at 14:33 CET.

## Second seed of B (added 2026-12-08, 22:50 CET)

Training job 12126393 (3 h 04 min), folder `attention_B_ebm_sf_aer_pergas_seed2`, six rollouts behind it.

| B: aerosols + the two extra runs | seed 1 | seed 2 | reference |
|---|---|---|---|
| learned strength CO2 / CH4 | +0.35 / +0.17 | +0.30 / +0.16 | |
| learned strength of the two aerosol curves | +0.03 / -0.08 | +0.05 / -0.07 | |
| effect of CO2 in ssp370 [K] | +1.79 | +2.44 | ocean equation +1.58 |
| effect of CH4 in ssp370 [K] | +0.16 | +0.09 | ocean equation +0.22 |
| change with both gases held [K] | -0.19 | +0.13 | |
| abrupt-4xCO2, years 41-50 [K] | 3.16 | 3.08 | NorESM 3.06 |
| ssp370, years 41-50 [K] | 1.66 | 2.00 | NorESM 1.68 |

- Both seeds agree on three things: CH4 warms (the sign is right), CH4 is weaker than in the ocean equation, and
  abrupt-4xCO2 is matched (figure `eval_abrupt-4xCO2/gmst_abrupt-4xCO2_rollouts.png`).
- The seeds do not agree on the size of the CO2 effect in ssp370: +1.79 K and +2.44 K. Seed 2 is 0.3 K too warm
  in ssp370 by years 41-50. The models with one shared strength had the same spread between seeds (+1.73 / +3.02
  / +2.02 K), so this spread is not new with the per-gas strengths.

## Which ingredient does the work? Three more trainings (night of 2026-12-08, evaluated 2026-12-09)

All with one learned strength per gas, seed 1, 120000 iterations. Each changes one thing against B.

| model | effect of CO2 [K] | effect of CH4 [K] | change with both gases held [K] | 4xCO2 years 41-50 [K] | ssp370 years 41-50 [K] |
|---|---|---|---|---|---|
| reference | +1.58 (ocean equation) | +0.22 (ocean equation) | | 3.06 (NorESM) | 1.68 (NorESM) |
| no aerosol input, no extra runs (seeds 1/2/3) | +2.00 / +2.68 / +2.70 | -0.34 / -0.18 / -0.30 | -0.04 / +0.03 / -0.06 | 3.60 / 4.54 / 4.41 | 1.59 / 2.74 / 1.91 |
| no aerosol input + both extra runs | +1.93 | +0.07 | +0.02 | 3.54 | 1.85 |
| aerosols, no extra runs (A, seeds 1/2) | +1.36 / +1.33 | +0.02 / +0.02 | +0.85 / +1.14 | 1.93 / 1.34 | 1.90 / 2.06 |
| aerosols + only hist-GHG+ssp245-GHG | +0.77 | +0.01 | +1.36 | 3.14 | 1.65 |
| aerosols + only ssp370-lowNTCF | +1.55 | +0.12 | +0.65 | 2.26 | 1.86 |
| aerosols + both extra runs (B, seeds 1/2) | +1.79 / +2.44 | +0.16 / +0.09 | -0.19 / +0.13 | 3.16 / 3.08 | 1.66 / 2.00 |

Folders: `attention_B_noaer_ebm_pergas_extra_seed1`, `attention_B_ebm_aer_pergas_ghgonly_seed1`,
`attention_B_ebm_aer_pergas_lowntcf_seed1`. Learned strengths CO2 / CH4: +0.38 / +0.07, +0.38 / +0.03, +0.33 / +0.22.

- The extra runs alone, without any aerosol input, already turn the CH4 effect from cooling to warming (+0.07 K
  against -0.18 to -0.34 K). CH4 is then three times weaker than in the ocean equation, and 4xCO2 is 0.5 K too warm.
- With aerosol inputs, neither extra run alone is enough. With only the GHG-only run, CH4 has no effect and 1.4 K
  of the ssp370 warming stays when both gases are held, although 4xCO2 is matched. With only ssp370-lowNTCF, CH4
  warms (+0.12 K) but 0.65 K stays when both gases are held and 4xCO2 is 0.8 K too cold.
- Only both extra runs together give all three: CH4 warms, almost nothing stays when both gases are held, and
  4xCO2 is matched.
- Not understood: the model with only the GHG-only run matches 4xCO2 but gives CO2 only +0.77 K in ssp370.
- One seed for each of the three new models.

Limits: strengths are not effects in kelvin (z2's own memory multiplies them); B has two seeds; abrupt-4xCO2 is a
held-out test and is reported, not used to choose between A and B.
