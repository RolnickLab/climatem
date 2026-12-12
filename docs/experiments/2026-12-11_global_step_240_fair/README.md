# The global step with the last 240 months as input, on Julien's FaIR data (2026-12-11)

## Where we are

- Julien's proposal is built as a stand-alone test and trained on his FaIR data. The global step is the part of the
  model that gives next month's global temperature. It now gets the last 240 monthly values of temperature, co2 and ch4.
- In the form the real model uses, it gets the first ten years after a jump to 4x co2 right (2.2 to 2.3 K, FaIR 2.41 K).
  Then it stops warming: 1.9 to 3.2 K in years 91 to 100, where FaIR has 4.92 K.
- If the step answers with the change from last month instead of the temperature (my addition), it follows FaIR for the whole
  100 years: 4.6 to 4.9 K in years 91 to 100.
- The 240 months are not what makes it work. With the inputs used until now the model reaches 4.6 K as well.
- Trained on slow co2 changes only, as in our NorESM training runs, every one of eight trainings starts too slowly after
  the jump: 0.0 to 1.5 K in the first ten years instead of 2.41 K. Two trainings of the same version can differ a lot.

## Words used here

- **Julien's model.** It is shown the temperature, co2 and ch4 of each of the last 240 months (20 years). This is
  Julien's proposal. Picture D.
- **Our model.** It is shown what our models saw until today: the temperature of the last 5 months, and six values
  of each gas from the last 5 years. Below this is also called "the inputs used until now". Picture C.
- The models have no numbers. They are called by whose they are, and each was trained with both ways of answering.
- **Answers with the temperature.** The model says "next month has 3.21 K". Our real model answers this way.
- **Answers with the change.** The model says "next month is 0.002 K warmer than this month". We add that to this
  month's temperature. This is my addition.
- **Effect of co2.** The same model is run twice. Once with the co2 of the test, once with co2 left at 278 ppm. The
  effect is the first run minus the second. Example: 4.80 K with the jump, 0.17 K without it, so the effect is 4.63 K.
  The second run should give 0 K. What it gives instead is the model's own error, and the subtraction removes it.
- **A range in a table** (for example 2.73 to 3.21) is the lowest and the highest result of several trainings of the
  same model.

## How the models are built (pictures)

Five pictures, drawn by `draw_architecture.py`. Every size in them is read from the code.

- `architecture_A_whole_model.png`: the whole model. Maps go in. 48 local latents and one global latent z2 are made
  from them. Two steps predict next month. Everything here is about one box, the global step. FaIR has no maps, so the
  FaIR test is only that box, with FaIR's global temperature in the place of z2.
- `architecture_B_shan.png`: Shan's global step, the baseline. 17 numbers go in: z2 of the last 5 months, six co2 and
  six ch4 values from the last 5 years. Three small networks turn them into z2 of next month. 754 learned numbers.
  It is not part of the FaIR test.
- `architecture_C_ours.png`: **our model**, the global step until today. The same 17 numbers go in. Step 1 turns every
  number into a list of 16 numbers. Step 2 is the attention: every input gets a weight, all weights add up to 100 %,
  and one weighted average is taken. Step 3 is a small network that turns the average into the answer. 1,114 learned
  numbers.
- `architecture_D_julien.png`: **Julien's model**. Only what goes in changes: every month of the last 20
  years, 720 numbers in place of 17. Steps 1 to 3 are built the same way. 12,362 learned numbers. 11,520 of them tell
  the 720 inputs apart.
- `architecture_E_change.png`: **Julien's model answering with the change**, my addition. Only the end changes. The network gives the change in one
  month, and last month's temperature is added to it.

The pictures show the plain form of the attention step, the one in the FaIR test. The gates and the formula versions
of our NorESM runs are not drawn. One of the three trainings of Julien's model, for each way of answering, has a wider network (lists of 64
numbers, 64 nodes per layer). The weights written in step 2 of pictures C to E are measured: they are the
`attention_share` entries in `summary.json` of the runs trained on all of Julien's paths.

## What was built

- **Model.** `climatem/model/attention_global.py`, class `AttentionTransitionGlobal`, not changed, with the sizes of the
  real model (12,362 learned numbers). Only global numbers, no maps, because FaIR has no maps.
- **Input.** The temperature of the 240 months before the month to predict, and co2 and ch4 of the last 240 months
  including that month. That is 720 numbers.
- **Data.** Julien's FaIR set: 49 co2 paths, monthly from 2000 to 2100. 42 co2 paths are used for training (13,440
  series), 7 are kept out (2,240 series). Before each path the history is filled with the pre-industrial state.
- **Training.** One month ahead, 60,000 steps, 3 to 18 minutes on one GPU.
- **Tests.** Rollouts: the model gets only the gas paths, starts from the pre-industrial state and feeds its own
  temperatures back for 100 years. The test paths are my own FaIR runs with Julien's set-up and all 500 parameter
  sets: co2 jumps to 4x and stays, jumps to 2x and stays, grows by 1 % per year, is at 4x from year 20 to year 60 only,
  and ch4 goes from 729 to 800 ppb.
- **Effect of a gas.** The rollout of a test minus the same rollout with that gas held at its pre-industrial level.

## What I added without being asked

1. **The step answers with the change from last month** instead of the temperature. Reason: the version that gives the
   temperature stopped warming in the first training.
2. **The inputs used until now** as a comparison: 5 months of temperature and six values per gas from the last 60 months.
3. **A network 4 times wider** (63,106 learned numbers), to see whether size is the limit. It is not.
4. **Trainings on slow co2 changes only**, to mirror our NorESM training runs, which have no jump. Two seeds for each
   of the four versions, because the first seed alone was not enough to trust the result.
5. **A check whether a model reacts to its own temperature** (`own_temperature_check.py`).

## Result 1: trained on all of Julien's paths

Effect of co2 after a jump to 4x, in K. Figure: `fair240_4xco2.png`.

| Version | years 1 to 10 | years 41 to 50 | years 91 to 100 | average distance to FaIR over 100 years |
|---|---|---|---|---|
| FaIR, mean of its 500 parameter sets | 2.41 | 4.29 | 4.92 | |
| Julien's model, answers with the temperature (3 trainings) | 2.21 to 2.26 | 2.73 to 3.21 | 1.92 to 3.16 | 1.18 to 1.67 |
| Julien's model, answers with the change (3 trainings) | 2.32 to 2.35 | 3.70 to 3.93 | 4.63 to 4.92 | 0.19 to 0.33 |
| our model, answers with the temperature | 2.14 | 4.02 | 4.62 | 0.19 |
| our model, answers with the change | 2.19 | 3.46 | 4.56 | 0.62 |

The three trainings are two seeds and the wider network.

- **The version that answers with the temperature does not use the long input.** 99.6 to 99.9 % of its attention is on its own
  past temperatures, and 96 to 98 % of that on the last 12 months. Co2 gets 0.1 to 0.3 %. Figure: `fair240_attention.png`.
- **The version that answers with the change looks at the co2 of all 20 years.** 96 to 99 % of its attention is on co2: 16 % on
  this month, 20 % on 1 to 11 months back, 26 % on 1 to 5 years back, 19 % on 5 to 10 years back, 17 % on 10 to 20
  years back (seed 1, the two other trainings are similar).
- **That version does not look at its own temperature** (0.6 to 3 % of the attention). Check: I made it 1 K warmer at
  the end of year 30 of the 4x run. In years 91 to 100, 0.91 to 1.00 K of the extra warmth is still there. With no
  forcing at all it warms by 0.07 to 0.17 K in 100 years, and nothing pulls it back. Whether keeping the extra 1 K is
  wrong cannot be judged on this data, because in Julien's set a warmer series can also be a more sensitive climate.
- **My reading, not measured.** The step forms one weighted average over all its inputs. To copy last month's
  temperature it puts nearly all the weight there, and with 720 inputs co2 is left with 0.1 to 0.3 %. With the inputs
  used until now co2 still gets 8 %.

Three more tests, temperature in years 91 to 100, in K. Figure: `fair240_other_tests.png`.

| Version | jump to 2x (FaIR 2.35) | 1 % more co2 per year (FaIR 2.71) | 4x from year 20 to 60 only (FaIR 0.60) |
|---|---|---|---|
| Julien's model, answers with the temperature (3 trainings) | 1.40 to 2.00 | 1.72 to 1.98 | 0.01 to 2.82 |
| Julien's model, answers with the change (3 trainings) | 2.33 to 2.95 | 2.83 to 3.00 | 0.53 to 1.43 |
| our model, answers with the temperature | 2.03 | 2.36 | 0.50 |
| our model, answers with the change | 2.26 | 2.65 | 0.46 |

- **Ch4 cannot be tested on this set.** Raising ch4 from 729 to 800 ppb warms FaIR by 0.02 K. The models give between
  -0.21 and +0.06 K. Julien's paths move ch4 only between 729 and 800 ppb.

## Result 2: trained on slow co2 changes only

Only co2 paths that start at the pre-industrial level, and only months whose last 240 months never change by more than
20 ppm within a year. That leaves 6 whole co2 paths and parts of 4 more (7,466 of 50,400 path-months). Co2 lies between
278 and 1200 ppm, half of the months above 551 ppm. So the models saw the co2 levels of the tests, but no fast change.

Effect of co2 after a jump to 4x, in K, seed 1 and seed 2. Figure: `fair240_4xco2_slow.png`.

| Version | years 1 to 10 | years 41 to 50 | years 91 to 100 |
|---|---|---|---|
| FaIR, mean of its 500 parameter sets | 2.41 | 4.29 | 4.92 |
| Julien's model, answers with the temperature | 0.00 and 0.02 | 0.00 and -0.08 | 0.00 and -0.24 |
| Julien's model, answers with the change | 0.15 and 1.41 | 0.77 and 3.99 | 1.67 and 4.56 |
| our model, answers with the temperature | 1.46 and 1.14 | 2.95 and 3.00 | 3.25 and 4.02 |
| our model, answers with the change | 0.94 and 0.72 | 2.88 and 2.43 | 3.51 and 3.55 |

- **All eight trainings start too slowly.** In the first year after the jump FaIR warms by 0.82 K. The eight models
  give 0.02 to 0.23 K. In the first ten years the best one reaches 61 % of FaIR's effect.
- **Two trainings of the same version can differ a lot.** For Julien's model answering with the change, seed 1 has
  1.67 K in years 91 to 100 and seed 2 has 4.56 K. So the slow data do not settle what the model learns.
- **The version with 240 months that answers with the temperature learned nothing about co2 here.** Its effect of co2 stays
  between -0.24 and +0.02 K in both trainings.
- **A slow rise is still followed with the inputs used until now.** With 1 % more co2 per year the four trainings reach
  2.42 to 3.01 K in years 91 to 100 (FaIR 2.71 K). With 240 months only one of four does (2.90 K). The three others
  give 0.06, 3.67 and 4.41 K. These are temperatures, not effects.
- **It is not the high co2 level.** After a jump to 2x (557 ppm, half of the training months are above that) the
  eight models give 0.02 to 0.16 K in the first year. FaIR has 0.39 K.
- **My reading.** This is the same result as in today's NorESM checks: how fast the temperature follows co2 can be
  learned from training data with fast co2 changes, and not from slow ones. More input months do not help with that.

## About Julien's data

- **Five random parameter sets per trajectory, not saved.** The same co2 path gives for example 2.0 to 3.9 K after 100
  years (flat path at 739 ppm). The series of one co2 path spread by 0.49 K (standard deviation, averaged over paths and
  months). A model can only learn the mean.
- **Every path that starts above the pre-industrial level begins with a jump.** FaIR starts at 0 K with the gases
  already at the first value of the path. Five paths are flat, at 278, 463, 739, 1016 and 1200 ppm, and the paths that
  start high and come down begin with a jump as well. So the training data contain jumps, for example to 1.7x, 2.7x and
  4.3x, and the 4x test is close to what the model has seen. This is why I added Result 2.
- **Ch4 moves between 729 and 800 ppb, n2o between 270 and 300 ppb.** The model does not get n2o.

## Files

- `scripts/fair240_prepare.py` cuts Julien's set to 64 random trajectories per co2 path (`$SCRATCH/data/fair_julien_240/subset.npz`).
- `scripts/fair240_make_tests.py` runs FaIR for the test paths (`tests_v2.npz` in the same folder).
- `scripts/fair240_train.py` trains one version and writes its tests. `scripts/fair240_eval.py` gives the effect of each gas.
- `logs/FAIR240_COMMANDS.sh` submits the 16 trainings (jobs 12195602 to 12195609, 12195662 to 12195665 and 12196052
  to 12196055).
- Runs: `$SCRATCH/results/fair240/<name>/`. Names: `in240` or `old` (inputs), `level` or `change` (what the step
  gives), `big` (wider network), `slow` (trained on slow co2 changes only), `s1` or `s2` (seed).
- Here: `collect.py` writes `results_table.csv` (all numbers of all 16 runs) and `curves.npz`. `plot_fair240.py` draws
  the four figures. `own_temperature_check.py` writes `own_temperature_check.csv`. `draw_architecture.py` draws the
  five `architecture_*.png` pictures of the models.
