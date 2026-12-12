# Does it matter whether a model trains for 120,000 or 200,000 iterations? (2026-12-09)

Question from the user before starting new trainings. No new training was needed: the two models of 24 November
(attention with gates, Shan's baseline; usual runs, aerosol maps in, seed 1, 200,000 iterations) saved their state
every 20,000 iterations. `max_iteration` is only the stopping point in `train_model_multi.py`, so the state saved at
120,000 is what a 120,000 run with the same seed ends with.

Rollouts from `training_results/model_120000.pth` (jobs 12155424-27, `ITER_ID=120000`), compared with the existing
rollouts of the final model. Global mean warming in K.

| abrupt-4xCO2 | years 1-10 | years 11-20 | years 41-50 |
|---|---|---|---|
| NorESM2-LM | 2.68 | 3.26 | 3.05 |
| attention, 120,000 | 1.88 | 1.94 | 1.91 |
| attention, 200,000 | 1.28 | 1.34 | 1.28 |
| Shan's model, 120,000 | 1.65 | 1.84 | 1.83 |
| Shan's model, 200,000 | 1.62 | 1.78 | 1.77 |

| ssp370 | years 1-10 | years 11-20 | years 41-50 | yearly error |
|---|---|---|---|---|
| NorESM2-LM | 0.82 | 1.03 | 1.68 | |
| attention, 120,000 | 0.77 | 0.96 | 1.48 | 0.42 |
| attention, 200,000 | 0.78 | 0.97 | 1.78 | 0.14 |
| Shan's model, 120,000 | 1.00 | 1.27 | 2.12 | 0.35 |
| Shan's model, 200,000 | 0.87 | 1.03 | 1.79 | 0.19 |

Result: the length matters. At 120,000 both models miss ssp370 (yearly error 0.42 and 0.35 K); at 200,000 both follow
it (0.14 and 0.19 K). The attention model also changes at 4xCO2 by 0.6 K between the two lengths; Shan's model does
not. One seed per model.

Files: `eval_4xco2/`, `eval_ssp370/` (summary.csv, the four series, one figure each), written by
`scripts/evaluate_4xco2_rollout.py` with the rollout folders given directly.

## Is 200,000 enough? Five lengths (same day, 22:10 CET)

The user asked whether 200,000 is enough. Rollouts from the states saved at 140,000, 160,000 and 180,000 were
added (jobs 12155718-29). Figure: `training_length.png` (drawn by `plot_training_length.py`).

| training length | 120k | 140k | 160k | 180k | 200k | NorESM2-LM |
|---|---|---|---|---|---|---|
| attention, 4xCO2, warming years 41-50 (K) | 1.91 | 1.65 | 1.56 | 1.39 | 1.28 | 3.05 |
| Shan's model, 4xCO2, warming years 41-50 (K) | 1.83 | 1.82 | 1.55 | 1.66 | 1.77 | 3.05 |
| attention, ssp370, warming years 41-50 (K) | 1.48 | 1.50 | 1.61 | 1.74 | 1.78 | 1.68 |
| Shan's model, ssp370, warming years 41-50 (K) | 2.12 | 2.01 | 1.72 | 1.91 | 1.79 | 1.68 |
| attention, ssp370, yearly error (K) | 0.42 | 0.39 | 0.29 | 0.19 | 0.14 | |
| Shan's model, ssp370, yearly error (K) | 0.35 | 0.24 | 0.25 | 0.20 | 0.19 | |

Result: 200,000 is not clearly enough.

- The attention model is still changing at 200,000. Between 180,000 and 200,000 its 4xCO2 warming drops by
  another 0.11 K and its ssp370 error by another 0.05 K. Every step since 120,000 goes the same way.
- Shan's model shows no steady direction after 160,000, but its numbers jump by 0.1 to 0.3 K from one saved state
  to the next. That is not chance in the rollout: the 20 members of one rollout differ by only 0.03 to 0.04 K.
- The longer the attention model trains, the better it follows ssp370 and the weaker it warms under 4xCO2
  (1.91 K at 120,000, 1.28 K at 200,000, NorESM2-LM 3.05 K). The length must be chosen by where the results stop
  changing, never by which length looks best on 4xCO2, because 4xCO2 is the held-out test.

The training code has its own rule for "finished", but with Shan's settings (`patience` 5000, checked every 50
iterations) it needs 250,000 iterations without a better validation loss, so it never fires. Every run stops at
`max_iteration`. 200,000 is the value in Shan's config (`origin/sz_forcing_dev`,
`configs/single_param_file_condition.json`).

One seed per model. Only total warming was tested here, not the effect of each gas.

## The training-curve pictures cannot be redrawn

`training_curves/*_penalties_200000.png` is hard to read (user, 2026-12-09). The numbers behind it exist only in
memory during training; the run folder holds the pictures only. The legend covers the last third of the picture,
so tracing it is not possible either. One cause of the clutter: `plot_learning_curves` in
`climatem/plotting/plot_model_output.py` saves its picture without closing it, so its five loss lines are drawn
again into the penalties picture (12 lines where 7 belong).

## Does the effect of each gas move with training length? (same day, 22:50 CET, user: "ct2 before ct1")

20 more rollouts from the same five saves of both models: ssp370 with CO2 held at its first month, and with CH4
held at its first month (jobs in `logs/iter_heldgas_jobs.txt`; input files
`$SCRATCH/effect_tests/gas_split/attention_B_noaer_{co2fix,ch4fix}.npz`, checked equal to both models' own ssp370
inputs). Effect of a gas = last 10 years with the inputs as they are minus last 10 years with that gas held.
Figure `gas_effect_by_length.png`, numbers `gas_effect_by_length.csv`, script `gas_effect_by_length.py`.

| training length | 120k | 140k | 160k | 180k | 200k | ocean equation |
|---|---|---|---|---|---|---|
| attention, effect of CO2 (K) | +1.53 | +0.68 | +1.07 | +1.19 | +1.35 | +1.58 |
| Shan's model, effect of CO2 (K) | +2.23 | +1.95 | +1.67 | +1.55 | +1.55 | +1.58 |
| attention, effect of CH4 (K) | -0.75 | -0.90 | -0.43 | -0.31 | -0.19 | +0.22 |
| Shan's model, effect of CH4 (K) | +0.45 | +0.37 | -0.02 | +0.22 | +0.12 | +0.22 |

The last column is what the ocean equation (FaIR fitted to NorESM2-LM) gives for the same question. It is an
estimate, not NorESM2-LM itself. Chance in one rollout is about 0.01 to 0.04 K (from the 20 members).

Result: the effects move with training length too.

- Attention model: both effects are still moving at 200,000. The CO2 effect rises by 0.12 to 0.16 K per 20,000
  iterations. The CH4 effect has the wrong sign (CH4 cools) and shrinks toward zero by about 0.12 K per 20,000.
- Shan's model: the CO2 effect is the same at 180,000 and 200,000 (+1.55 K). The CH4 effect still jumps between
  -0.02 and +0.22 K.

Not run here: both gases held, aerosol maps held.

## What followed

Runs A to D started the same night with the limit at 400,000 iterations (`logs/CT1_COMMANDS.sh`,
`logs/ct1_jobs.txt`); the save at 300,000 is tested as soon as it exists (`logs/queue_ct1_rollouts.sh`).
