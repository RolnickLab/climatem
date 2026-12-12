# Runs A, B, D trained for 400,000 iterations; run C crashed (2026-12-10)

## Where we are

- Run B is the best model so far that gets no ocean equation. Under abrupt-4xCO2 it warms 2.5 to 3.6 K in years
  41-50 (NorESM2-LM 3.05 K), in both seeds. Its CH4 effect has the right sign in both seeds.
- Run B still has two faults. Under abrupt-4xCO2 the warming starts about five years late. And the two seeds give
  different CO2 effects in ssp370 (about 1.6 K and 2.2 to 2.7 K).
- Run A (no formula) is not usable: one seed warms 4 K under abrupt-4xCO2, the other 1 K, and CH4 has no effect.
- Run D (formula, no extra runs) warms too little (1.2 to 1.5 K) and CH4 cools. So the formula needs the extra runs.
- Run C (Shan's model + extra runs) crashed at first. Its second try finished: 2.1 and 2.6 K under abrupt-4xCO2,
  between Shan's old model (1.77 K) and run B. See "Run C, second try".
- Training longer than about 260,000 iterations changes nothing in a steady direction.

## What was run

Eight trainings started 2026-12-09 22:51 CET (`logs/CT1_COMMANDS.sh`, `logs/ct1_jobs.txt`), limit 400,000
iterations, model saved every 20,000, seeds 1 and 2. None gets the ocean equation.

| run | model | training data |
|---|---|---|
| A | attention with gates | usual runs + hist-GHG/ssp245-GHG + ssp370-lowNTCF |
| B | A + formula `a * ln(CO2/CO2_1850) + b * (sqrt(CH4/CH4_1850) - 1)`, a and b learned | same as A |
| C | Shan's baseline | same as A |
| D | same model as B | usual runs only |

Rollouts from the saves at 260,000, 300,000, 360,000 and the final model (400,000): abrupt-4xCO2, ssp370, ssp370
with CO2 held at its first month, with CH4 held; at 300,000 and 400,000 also both gases held and the aerosol maps
held at their first year (`logs/queue_ct1_rollouts.sh`, 120 rollouts, all completed).

## Results

Ranges are over the four saved lengths. All numbers per save are in `effects_table.csv`.

| | A seed 1 | A seed 2 | B seed 1 | B seed 2 | D seed 1 | D seed 2 | reference |
|---|---|---|---|---|---|---|---|
| abrupt-4xCO2, warming years 41-50 (K) | 3.4 to 4.2 | 0.4 to 1.1 | 2.5 to 3.0 | 3.2 to 3.6 | 1.4 | 1.2 to 1.5 | 3.05 (NorESM2-LM) |
| abrupt-4xCO2, warming years 1-10 (K), 400k | 3.98 | 1.06 | 1.31 | 1.70 | 0.80 | 0.61 | 2.68 (NorESM2-LM) |
| ssp370, effect of CO2 (K) | 1.3 to 2.0 | 0.9 to 2.2 | 1.5 to 1.7 | 2.2 to 2.7 | 0.6 to 1.1 | 0.8 to 1.2 | 1.58 (ocean equation) |
| ssp370, effect of CH4 (K) | 0.00 | 0.00 | +0.11 to +0.15 | +0.10 to +0.15 | -0.06 to -0.04 | -0.15 to -0.14 | +0.22 (ocean equation) |
| ssp370, effect of the aerosol maps (K), 300k / 400k | -0.01 / -0.19 | +0.42 / +0.55 | +0.90 / +0.73 | +1.18 / +0.92 | +1.04 / +0.98 | +1.15 / +1.40 | none |
| ssp370, yearly error (K) | 0.22 to 0.32 | 0.19 to 0.52 | 0.24 to 0.45 | 0.36 to 0.55 | 0.21 | 0.14 to 0.20 | |

Effect of an input = last 10 years of ssp370 with the inputs as they are minus the same with that input held.
The ocean-equation numbers are an estimate (FaIR fitted to NorESM2-LM), not NorESM2-LM itself. NorESM2-LM has no
run with the aerosol maps held, so that row has no reference.

Figures: `warming_curves_4xco2.png` (yearly warming under abrupt-4xCO2, final models), `overview_by_length.png`
(the first, third and fourth row of the table against training length), `learning_curves_run_B_seed1.png`.

## Findings

1. **The formula and the extra runs are both needed.** Only B has both, and only B is near NorESM2-LM under
   abrupt-4xCO2 in both seeds. A (extra runs, no formula) depends on the seed. D (formula, no extra runs) is too
   weak, like every earlier model trained on the usual runs only.
2. **The extra runs fix the sign of CH4.** Learned CH4 strength `b`: +0.07 and +0.08 in the two B seeds, -0.04 and
   -0.30 in the two D seeds. Run A has its CH4 gates closed (0.00 to 0.03), so CH4 does nothing there.
3. **The CO2 size is not pinned down.** B seed 1 gives 1.5 to 1.7 K, B seed 2 gives 2.2 to 2.7 K. Learned CO2
   strength `a`: 0.59 and 1.09.
4. **The timing is wrong.** All four formula models put their whole CO2 weight (1.00) on the CO2 value of 60 months
   ago (`training_results/attention_400000.txt`). After a sudden CO2 jump they therefore do nothing for five years
   and then jump. In the training runs CO2 changes slowly, so the value of five years ago and today's value say
   almost the same and the training cannot tell them apart (the second sentence is my reading, not tested).
5. **The aerosol maps carry 0.7 to 1.4 K of the ssp370 warming in B and D. That is like Shan's own model, not a
   new fault.** Less warming in the last 10 years with the maps held at 2015, and its share of the model's own rise
   from the first to the last 10 years: Shan's model of 24 November (200,000 iterations) 0.59 K (33 %), attention
   model of 24 November 1.07 K (50 %), B 0.73 and 0.92 K (40 % and 34 %), D 0.98 and 1.40 K (53 % and 62 %),
   A -0.19 and +0.55 K. NorESM2-LM has no run with aerosols held at 2015, so whether these sizes are right cannot
   be checked directly. The nearest NorESM2-LM number: much cleaner air (ssp370-lowNTCF minus ssp370) warms by
   +0.24 K in 2041-54 (range +0.12 to +0.34, `2026-12-05_effect_tests/README.md`). My reading, not a measurement:
   ssp370 itself changes its aerosols less than that, so 0.6 to 1.4 K looks too large.
6. **ssp370 itself is followed worse with the extra runs** (yearly error 0.24 to 0.55 K in A and B, 0.14 to 0.21 K
   in D).
7. **Length.** The learning curves are level from about 170,000 iterations (`learning_curves_run_B_seed1.png`).
   Between 260,000 and 400,000 the results move up and down by up to 0.8 K (A, B) without a direction. D does not
   move. So the limit of 300,000 would have given the same picture.

## Run C, second try (evaluated 2026-12-11)

Shan's baseline + the two extra runs, with an upper limit of 10,000 on the weight of the sparsity penalty,
300,000 iterations, seeds 1 and 2. Both finished. Numbers per save in `runC/effects_table_runC.csv`.

| | C seed 1 | C seed 2 | reference |
|---|---|---|---|
| ssp370, effect of CO2 (K), 260k / 300k | 1.06 / 1.07 | 1.32 / 1.46 | 1.58 (ocean equation) |
| ssp370, effect of CH4 (K), 260k / 300k | +0.22 / +0.26 | +0.83 / +0.80 | +0.22 (ocean equation) |
| ssp370, effect of the aerosol maps (K), 300k | +0.10 | +0.43 | none |
| abrupt-4xCO2, warming years 41-50 (K), 260k / 300k | 2.13 / 2.10 | 2.88 / 2.58 | 3.05 (NorESM2-LM) |
| abrupt-4xCO2, warming years 1-10 (K), 300k | 0.94 | 1.30 | 2.68 (NorESM2-LM) |
| ssp370, yearly error (K), 260k / 300k | 0.26 / 0.28 | 0.43 / 0.23 | |

- The extra runs help Shan's model too. Under abrupt-4xCO2 it warms 2.1 and 2.6 K in years 41-50. Shan's model
  of 24 November, trained on the usual runs only, gave 1.77 K.
- Run B (attention + formula) is still closer to NorESM2-LM under abrupt-4xCO2 (2.5 and 3.6 K).
- Shan's model has the same five-year wait after the jump (years 1-4 near 0 K, then a jump in year 6).
- The two seeds disagree on CH4 (+0.26 and +0.80 K) and on CO2 (1.07 and 1.46 K).
- The aerosol maps carry less than in run B (0.10 and 0.43 K against 0.73 and 0.92 K).

## Run C, first try: why it crashed

Both seeds stopped with "KL=nan" after 1 h 47 min (about iteration 70,000). The saved curve numbers
(`plots/learning_curves.npz`, up to 60,000) show the cause: the weight of the sparsity penalty grew from 0.01 to
about 1e30 to 1e32, and the loss with it. Shan's config has no upper limit for that weight. The attention configs
have one (`optim_params.sparsity_mu_max: 10000`). Shan's model on the usual runs did not need it (the 24 November
run finished 200,000 iterations).

## Files

`effects_table.py` / `effects_table.csv`, `plot_runs.py`, `eval_<test>/` (summary.csv and the monthly series from
`scripts/evaluate_4xco2_rollout.py`), the three figures.
