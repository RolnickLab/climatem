# 2026-12-07 — can the training data tell CO2 and CH4 apart?

Question: in the models that get the ocean timing from FaIR, CO2 and CH4 share one learned strength, so the share
of each gas is given by the ocean model and not estimated. If each gas gets its own learned strength, does the
model find the right share by itself from the training runs (historical, ssp126, ssp245)?

## What was done

- New opt-in setting `model_params.forcing_response_per_gas` (default off). With it the next z2 gets
  `a_CO2 * (ocean's answer to CO2) + a_CH4 * (ocean's answer to CH4)`, two learned numbers that both start at 0.5,
  instead of one number times the sum.
- Three trainings (seeds 1, 2, 3; 120000 iterations) of the model without aerosol maps, otherwise identical to the
  three existing models with one shared strength (`attention_B_noaer_ebm`, seeds 1, 2, 3).
- For all six models, on the test scenario ssp370: four rollouts (gases as they are; CO2 held at its first-month
  value; CH4 held; both held). "Effect of a gas" = global mean of the last 10 years with the gases as they are,
  minus the same with that gas held. Plus the usual abrupt-4xCO2 rollout (never trained on).
- Reference: the 3-layer ocean alone gives +1.58 K for CO2 and +0.22 K for CH4 in the same test.

Files: `per_gas_strength.py` (numbers), `per_gas_strength.csv`, `plot_per_gas_strength.py`, `per_gas_strength.png`,
`eval_abrupt-4xCO2/summary.csv`, `eval_ssp370/summary.csv`, `simple_fit_training_data.py` (check without training).

## Result

| model | learned strength CO2 / CH4 | effect of CO2 [K] | effect of CH4 [K] | 4xCO2, years 41-50 [K] |
|---|---|---|---|---|
| one shared strength, seed 1 | 0.29 (shared) | +1.73 | +0.26 | 3.02 |
| one shared strength, seed 2 | 0.15 (shared) | +3.02 | +0.19 | 3.76 |
| one shared strength, seed 3 | 0.26 (shared) | +2.02 | +0.24 | 3.18 |
| one strength per gas, seed 1 | +0.35 / -0.40 | +2.00 | -0.34 | 3.60 |
| one strength per gas, seed 2 | +0.32 / -0.25 | +2.68 | -0.18 | 4.54 |
| one strength per gas, seed 3 | +0.39 / -0.34 | +2.70 | -0.30 | 4.41 |
| ocean model alone / NorESM2-LM | | +1.58 | +0.22 | 3.06 |

What it shows:

1. **The three seeds agree, and they agree on the wrong answer.** Left free, the model learns that CH4 cools: a
   negative strength in all three seeds, and an effect of -0.18 to -0.34 K where the ocean model gives +0.22 K.
   So this is not a matter of a lucky or unlucky start.
2. **With the share given from outside, CH4 is right** (+0.19 to +0.26 K in all three seeds).
3. **The wrong share makes the 4xCO2 test worse.** The per-gas models are 0.5 to 1.5 K too warm in years 41 to 50
   (3.6 to 4.5 K against 3.06 K); the shared models give 3.0 to 3.8 K. Reading (ours): in training CO2 has to
   carry extra warming to cancel the "cooling" CH4, and in abrupt-4xCO2 CH4 does not change, so nothing cancels it.
4. With both gases held, all six models stay where they are (-0.06 to +0.03 K over the century), so the numbers
   above are effects of the two gases.
5. The effect of CO2 still depends on the seed in both groups (1.7 to 3.0 K).

## Check without training: is the wrong sign in the data?

`simple_fit_training_data.py` fits NorESM2-LM's annual global-mean temperature in the training runs (historical +
ssp126 and historical + ssp245, 1850-2100) by least squares with the same two ocean curves. A strength of 1 means
"exactly the ocean model's answer".

| fitted with | years | strength CO2 | strength CH4 | error |
|---|---|---|---|---|
| CO2 and CH4 curves | 1850-2100 | +1.48 | -2.00 | 0.17 K |
| CO2 and CH4 curves | 1850-2014 | +3.81 | -8.49 | 0.14 K |
| CO2 and CH4 curves | 2015-2100 | +1.27 | -0.62 | 0.16 K |
| the same plus global SO2 and black-carbon curves | 1850-2100 | +1.35 | -1.02 | 0.15 K |
| the same plus global SO2 and black-carbon curves | 2015-2100 | +1.18 | -0.32 | 0.15 K |

Figure `simple_fit_training_data.png` (`plot_simple_fit_training_data.py`, curves in
`simple_fit_training_data_curves.csv`): NorESM's global mean (black), the ocean model's warming from CO2 alone
(blue), from CH4 alone (orange) and the two together (grey dashed), for both training scenarios. From about 1960 to
2000, while the CH4 curve rises, NorESM stays below the two gases together (1971-1980: -0.06 K against +0.46 K).
After 2015 the CH4 curve is flat or falls and NorESM catches up and passes them (ssp245, 2091-2100: +2.09 K against
+1.86 K). A fit that sees only these two curves reads that as "more CH4, colder".

- The simplest possible fit of the training data also gives CH4 the wrong sign. So the wrong sign comes from the
  training data together with these two inputs, not from the model's machinery.
- Over 1850-2014 the two curves rise together almost perfectly (correlation 0.98), so the data of that period
  cannot say which gas did what: the fit returns two large numbers of opposite sign.
- Adding the global aerosol curves halves the wrong CH4 strength but does not turn its sign. So "the model has no
  aerosol input, and CH4 stands in for the aerosols" explains part of it, not all.

Limits: one climate model; global means only in the simple fit; the SO2 and black-carbon curves themselves move
together, so their own strengths are not to be trusted; the per-gas models were trained without aerosol maps, the
case with aerosol inputs was not trained.

## Reading (ours)

From historical, ssp126 and ssp245 alone, the effect of CH4 cannot be estimated: the answer is stable across seeds
and wrong. It becomes right when the share is given by physics. What has not been tried is data in which the two
gases do not move together.
