# Getting the timing from the runs we have (2026-12-11)

## Where we are

State of 2026-12-11, evening.

- Run E reads co2 at this month only. The user rejected it: from one extreme to the other. The five-year wait is
  gone, but the full warming is there in year 2 (NorESM2-LM about year 4) and ch4 has almost no effect (+0.03 K).
- What the training runs can fix: how long the model remembers its own global temperature. A longer memory
  slows the warming after a jump, and the runs themselves prefer 60 to 120 months (check 4).
- What they cannot fix: which past co2 value brings the warming. All on this month, all on 60 months ago, or
  evenly over seven look-backs fit the training runs equally well (miss 0.107 to 0.108 K). After a 4x jump they
  give 3.2, 1.4 and 1.8 K in years 1-10 (check 5).
- So an additive co2 equation with a spreading weight gets its timing from the weight and from our list of
  look-backs, not from the runs. The same additive form on the model's own temperature (four added numbers for
  6 to 120 months back) is fixed by the runs and gives 2.0 and 2.8 K in years 1-10 (check 5, NorESM2-LM 2.68 K).
- How much it warms still differs between seeds and between groups of runs (3.5 to 4.5 K in the fits,
  NorESM2-LM 3.05 K in years 41-50).
- The volcanic eruptions in the historical run are too weak a signal to set the speed (check 3).

Figures: `jump_timing.png` (checks 1 and 2), `runE_curves.png` (run E), `long_memory_jump.png` (check 4),
`additive_jump.png` (check 5). No extra NorESM run is used. abrupt-4xCO2 is used only as the test.

## Check 1: how fast do natural ups and downs fade? (`wobble_check.py`, no training)

Monthly global mean temperature of the training runs. In the greenhouse-gas run (hist-GHG + ssp245-GHG, no
eruptions, aerosols at 1850) the slow rise and the seasons are taken out. What is left goes up and down by 0.20 K.

| months later | 1 | 3 | 6 | 12 | 24 | 60 |
|---|---|---|---|---|---|---|
| share of an up or down that is still there | 0.83 | 0.70 | 0.53 | 0.33 | -0.01 | 0.06 |

The three thirds of the run give 0.47 to 0.58 at 6 months and 0.25 to 0.39 at 12 months.

Then the fit the model itself could make: next month's temperature from its last 5 months, plus
`a ln(co2/co2_1850) + b (sqrt(ch4/ch4_1850) - 1)` with the gas values of the predicted month. The five numbers
for the last 5 months add up to `r`. `r` decides how fast anything fades or comes in.

| runs | r | after a 4x jump: share of the final warming in year 1 / 2 / 3 | years 1-10 (K) | years 41-50 (K) |
|---|---|---|---|---|
| greenhouse-gas run | 0.881 +- 0.011 | 43 % / 80 % / 93 % | 3.20 | 3.51 |
| usual runs | 0.882 +- 0.008 | 42 % / 79 % / 92 % | 4.07 | 4.48 |
| all three | 0.891 +- 0.006 | 40 % / 76 % / 90 % | 3.77 | 4.20 |
| NorESM2-LM abrupt-4xCO2 (test) | | 47 % / 66 % / 78 % (of years 41-50) | 2.68 | 3.05 |

- The speed is the same in all three groups (r 0.88 to 0.89). This is the first timing number that the training
  runs fix. The gas ages and the ocean speeds of 2026-12-10 were not fixed.
- The size is not the same (3.5 to 4.5 K). That is the old problem of telling co2, ch4 and aerosols apart.
- With 60 instead of 5 months of own past the warming comes in slower (38 % / 77 % / 81 %, 90 % in year 6), and
  r is twice as uncertain.

## Check 2: the same inside the trained models (`scripts/rollout_dial.py`, folder `now_test/`, no training)

The two trained formula models of run B (400,000 iterations). The whole co2 share is moved from "60 months ago"
to "this month". The co2 strength is multiplied by 0.96, the re-adjustment that the dial test of 2026-12-10 found
on the training runs. Then the usual tests.

| | seed 1 as trained | seed 1, co2 of this month | seed 2 as trained | seed 2, co2 of this month | NorESM2-LM |
|---|---|---|---|---|---|
| ssp370, effect of co2 (K) | 1.59 | 1.57 | 2.24 | 2.20 | 1.58 (ocean equation, an estimate) |
| abrupt-4xCO2, year 1 (K) | 0.09 | 2.03 | 0.06 | 2.37 | 1.43 |
| abrupt-4xCO2, year 2 (K) | 0.00 | 2.68 | -0.11 | 3.20 | 2.03 |
| abrupt-4xCO2, years 1-10 (K) | 1.31 | 2.42 | 1.70 | 3.34 | 2.68 |
| abrupt-4xCO2, years 41-50 (K) | 2.49 | 2.46 | 3.59 | 3.41 | 3.05 |
| ssp370, yearly error (K) | 0.24 | 0.23 | 0.37 | 0.41 | |

- The five-year wait is gone. The effect of co2 in ssp370 and the warming after 40 years do not change.
- The models are faster than NorESM2-LM in the first years: year 1 is 2.0 and 2.4 K against 1.43 K.
- Limit: the rest of each model was trained with the 60-month value. Run E trains the version from the start.

## Check 3: what do the volcanic eruptions say? (`volcano_check.py`, no training)

Input: the CMIP6 record of volcanic dust in the stratosphere, global mean, monthly, 1850-2014 (file
`tau_reff_CMIP6.v3.nc` from NASA GISS, in `$SCRATCH/data/volcanic_cmip6/`). Largest eruptions: 1883, 1902, 1963,
1991. That NorESM2-LM was given this record is from my memory of its description paper, not checked today.
Historical run only.

- Adding the dust to the fit of check 1: its strength is -0.48 +- 0.16, three times its uncertainty. So the
  eruptions are visible. But the miss of the fit only goes from 0.1054 to 0.1052 K, and r stays (0.865, 0.858).
- Does the cooling after an eruption fade like a natural up or down? Extra terms for the dust of 6, 12, 24 and 36
  months earlier do not improve the fit by more than chance (F value 1.5, about 2.4 would be needed). So the
  eruptions do not contradict the speed of check 1. They cannot confirm it either: the test is weak.
- If only the dust gets its own speed, 2 to 3 years fits best. The advantage over 1 year is 0.001 K.
- Mean cooling after the four eruptions: 0.05 to 0.07 K in years 1 to 4. The scatter of such a mean is about
  0.1 K (my estimate from the yearly ups and downs of 0.16 K). The signal is not larger than the noise.

So one historical run does not hold enough eruption signal to set the speed. It leans toward a slower speed (2 to
3 years) than the natural ups and downs, which is the direction NorESM2-LM's own 4x curve points to. That is a
lean, not a measurement. The dust record is not built into the model.

## Check 4: a longer look-back, Julien's proposal (`long_memory_check.py`, `long_memory_jump.png`, no training)

2026-12-11. The user on run E: "you just went from one extreme to the other ... there needs to be an approximation
learned between something like look at temp from 5 years ago and looking only at this month." Julien the same day:
attention over the past 240 months of temperature and of co2 / ch4. This check asks, with the plain fit of check 1,
what the training runs could fix in such a model. It is a fit outside the model, not the model.

**Looking back further at its own temperature** (co2 of this month). Warming after a jump to 4x co2, with the
range from the uncertainty of the fitted numbers (middle 68 %):

| fitted to | months of own past | year 1 / 2 / 5 (K) | years 1-10 (K) | years 41-50 (K) |
|---|---|---|---|---|
| greenhouse-gas run | 5 | 1.50 / 2.81 / 3.48 | 3.20 (3.04 to 3.34) | 3.51 |
| greenhouse-gas run | 60 | 1.27 / 2.57 / 2.89 | 2.82 (2.42 to 3.13) | 3.49 |
| greenhouse-gas run | 120 | 0.99 / 1.98 / 2.09 | 2.13 (1.65 to 2.65) | 3.47 |
| greenhouse-gas run | 240 | 0.83 / 1.66 / 1.76 | 1.75 (1.12 to 2.36) | 3.32 |
| usual runs | 5 | 1.87 / 3.50 / 4.43 | 4.06 (3.95 to 4.17) | 4.49 |
| usual runs | 60 | 1.21 / 2.49 / 3.35 | 3.24 (2.89 to 3.56) | 4.46 |
| usual runs | 120 | 1.05 / 2.18 / 2.90 | 2.80 (2.27 to 3.32) | 4.44 |
| usual runs | 240 | 1.46 / 3.04 / 4.04 | 3.89 (3.19 to 4.65) | 4.34 |
| NorESM2-LM abrupt-4xCO2 (test) | | 1.43 / 2.03 / 2.83 | 2.68 | 3.05 |

- The further the fit may look back at its own temperature, the slower the warming comes in. So a speed between
  "at once" and "after years" can be learned from the training runs. It comes from the natural ups and downs.
- With 240 months the two groups of runs disagree (1.75 against 3.89 K in years 1-10) and the ranges are wide.
- The size (years 41-50) differs between the groups as before (3.5 against 4.5 K). The usual runs also hold
  aerosol changes, which this fit does not see.

**Which length do the training runs themselves prefer?** Fit on one group of runs, then measure the miss of next
month's temperature on the other group, which the fit has not seen (`long_memory_unseen.csv`).

| fitted on, tested on | 5 | 12 | 24 | 60 | 120 | 240 months |
|---|---|---|---|---|---|---|
| greenhouse-gas run, usual runs | 0.1086 | 0.1084 | 0.1067 | 0.1057 | 0.1052 | 0.1069 K |
| usual runs, greenhouse-gas run | 0.1080 | 0.1080 | 0.1061 | 0.1053 | 0.1047 | 0.1064 K |

Both ways the miss is lowest with 60 to 120 months and worse again with 240. The differences are small (0.003 K
of 0.108 K) but go the same way in both directions. This choice uses the training runs only, not abrupt-4xCO2.

**Looking back further at co2 instead** (5 months of own temperature; co2 of now, 1, 2, 5, 10 and 20 years ago,
each with its own number). The six numbers come out with uncertainties larger than themselves (greenhouse-gas
run: now -0.05 +- 3.02, 1 year ago +0.28 +- 5.37, 5 years ago -0.63 +- 1.75). After a 4x jump the warming in
years 1-10 can then be anything from -3.4 to +6.0 K, while years 41-50 are fixed (3.25 to 3.78 K). So the
training runs fix how much co2 warms in the end, and they do not fix which past co2 value does it. This is the
same finding as on 2026-12-10, and it is why run B put its whole weight on one value.

What follows (my reading): in a model with a long look-back the NorESM training runs can teach the timing through
its memory of its own temperature, and cannot teach it through the age of co2. Data in which co2 changes fast
(FaIR can make such data) would be needed for the second.

## Check 5: the additive co2 equation, the user's proposal (`additive_check.py`, `additive_jump.png`, no training)

Proposal of 2026-12-11: the co2 term is a sum over look-backs, this month + 5 + 12 + 30 + 60 + 120 + 240 months
ago, each with its own learned number, plus a weight in training that makes the model spread the numbers instead
of putting all on one. Tried with the plain fit of check 1 (5 months of own temperature, ch4 of this month). It is
not built into the model.

**Can the training runs tell the splits apart?** The split is set by hand, everything else is fitted. "Miss" is
the miss of next month's temperature, on the runs of the fit and on the other group, which the fit has not seen.

| which past co2 gets the warming | greenhouse-gas run: miss / unseen (K) | usual runs: miss / unseen (K) | 4x years 1-10 (K), the two fits | 4x years 41-50 (K), the two fits |
|---|---|---|---|---|
| all on this month | 0.1070 / 0.1086 | 0.1075 / 0.1080 | 3.20 and 4.06 | 3.51 and 4.49 |
| all on 12 months ago | 0.1070 / 0.1086 | 0.1075 / 0.1079 | 2.84 and 3.59 | 3.49 and 4.45 |
| all on 60 months ago | 0.1070 / 0.1086 | 0.1075 / 0.1078 | 1.43 and 1.75 | 3.44 and 4.34 |
| all on 240 months ago | 0.1069 / 0.1089 | 0.1079 / 0.1075 | 0.00 and 0.00 | 3.44 and 4.14 |
| the same number on all seven | 0.1070 / 0.1086 | 0.1076 / 0.1078 | 1.83 and 2.25 | 3.47 and 4.37 |
| NorESM2-LM abrupt-4xCO2 (test) | | | 2.68 | 3.05 |

The miss differs by at most 0.0004 K between the splits. The longer memory of check 4 moved it by 0.003 K. The
warming in years 1-10 after a 4x jump runs from 0 to 4.1 K. So the training runs do not choose the split.

**The proposal itself**: one number per look-back, kept at 0 or above, and a penalty that pulls the seven numbers
toward each other (strength 0 to 100, all in `additive_check.csv`).

- Without the penalty the fit puts all co2 on one look-back, and on a different one in each group of runs: 240
  months ago in the greenhouse-gas run (98 %), this month in the usual runs (100 %).
- If the numbers may also be negative they come out huge and with both signs (greenhouse-gas run: -5.8 for this
  month, +11.0 for 5 months ago, -6.5 for 12 months ago).
- A weak penalty already makes the seven numbers nearly equal (strength 0.01: 0.042 to 0.047 in the
  greenhouse-gas run, 0.042 to 0.054 in the usual runs). The miss stays at 0.1070 and 0.1075 K. So the penalty
  sets the split and the runs do not push back.
- With equal numbers a 4x jump brings one seventh of the co2 warming at once and the last seventh after 20 years.
  Years 1-10 then hold 51 to 53 % of the warming of years 41-50 (NorESM2-LM 88 %, all on this month 91 %, all on
  60 months ago 40 to 42 %). The steps at years 10 and 20 in the figure come from our list of look-backs.
- What the model would not learn with this equation: how the co2 warming is spread over time. The list of
  look-backs and the penalty set it. Kind of fix: a training penalty that carries our own assumption.
- Run B has the opposite of a spreading weight. Its penalty on the gates rewards using few inputs. In the trained
  model (seed 1, `training_results/attention_400000.txt`) every co2 gate is near 0 (0.0001 for 60 months, 0.0000
  for the other five) and one value holds a share of 1.00. At 20,000 iterations the gates were still 0.61 to 0.93
  and the share on 60 months was already 0.98, so the collapse starts in the shares themselves.

**The same additive form on the model's own temperature** (`additive_temperature.csv`). co2 is read at this
month. The last 5 months of temperature are used as now. Added: the mean temperature over 6-12, 13-30, 31-60 and
61-120 months back, each with its own number. No spreading weight.

| fitted to | the four added numbers | miss / unseen (K) | with 5 months only | 4x year 1 / 2 / 5 (K) | years 1-10 (K) | years 41-50 (K) |
|---|---|---|---|---|---|---|
| greenhouse-gas run | +0.05, -0.08, +0.05, +0.05 (each +- 0.02) | 0.1064 / 0.1076 | 0.1070 / 0.1086 | 1.05 / 1.94 / 1.80 | 2.04 (1.57 to 2.47) | 3.47 |
| usual runs | +0.13, -0.07, +0.05, +0.02 (each +- 0.01) | 0.1065 / 0.1073 | 0.1075 / 0.1080 | 1.10 / 2.17 / 2.76 | 2.81 (2.27 to 3.34) | 4.45 |
| all three | +0.10, -0.07, +0.05, +0.04 (each +- 0.01) | 0.1067 | 0.1075 | 0.81 / 1.58 / 1.89 | 2.00 (1.64 to 2.34) | 4.06 |
| NorESM2-LM abrupt-4xCO2 (test) | | | | 1.43 / 2.03 / 2.83 | 2.68 | 3.05 |

- The four numbers are several times their uncertainty and have the same signs in both groups of runs. The miss
  on the unseen runs goes down by 0.001 K both ways. For the co2 look-backs the numbers were noise.
- After a jump the warming then has a quick part (about half within two years) and a slow rise over decades.
- Not settled: the two groups give 2.0 and 2.8 K in years 1-10, and the later level is too high in the fit on the
  usual runs (4.45 K, NorESM2-LM 3.05 K). With the temperature of the single months 12, 30, 60 and 120 back instead
  of the means, years 1-10 give 2.11 and 2.60 K.

## What is handed to the model, and what it learns

Kind of fix: one piece of physics knowledge, no numbers. "co2 heat arrives at once. The only delay is the one
every change of global temperature has." The model does not learn when the co2 heat arrives. It learns how
strong co2 and ch4 are (a, b) and its own memory (r), from the training runs.

Known weak point: a push from co2 and a natural up or down need not fade at the same speed. NorESM2-LM's 4x
curve is slower than the natural ups and downs (4 years against 2), and has a slow rise after that.

## Run E: the version trained from the start (finished 2026-12-11, `runE/`, `runE_curves.png`)

Run B with `model_params.forcing_response = "physics_now"` (opt-in, default unchanged): co2 and ch4 are read at
this month's value only, no learned shares. Same data as run B, seeds 1 and 2, 300,000 iterations.
Jobs 12184196 and 12184197 (`logs/NOW_COMMANDS.sh`). 20 tests, all completed (`logs/runE_rollout_jobs.txt`).
Numbers per save in `runE/effects_table_runE.csv`. Run B numbers are its saves at 260,000 and 300,000.

| 260,000 / 300,000 iterations | E seed 1 | E seed 2 | B seed 1 | B seed 2 | reference |
|---|---|---|---|---|---|
| ssp370, effect of co2 (K) | 1.33 / 1.24 | 2.73 / 0.77 | 1.67 / 1.66 | 2.69 / 2.75 | 1.58 (ocean equation) |
| ssp370, effect of ch4 (K) | +0.04 / +0.03 | +0.03 / +0.02 | +0.11 / +0.14 | +0.15 / +0.15 | +0.22 (ocean equation) |
| ssp370, effect of the aerosol maps (K), 300,000 | +0.60 | +1.16 | +0.90 | +1.18 | none |
| abrupt-4xCO2, year 1 (K), 300,000 | 2.36 | 2.16 | 0.14 | 0.03 | 1.43 (NorESM2-LM) |
| abrupt-4xCO2, years 1-10 (K) | 2.93 / 2.93 | 3.30 / 3.49 | 1.38 (300,000) | 1.43 (300,000) | 2.68 (NorESM2-LM) |
| abrupt-4xCO2, years 41-50 (K) | 3.02 / 2.98 | 3.46 / 3.68 | 2.97 / 2.73 | 3.26 / 3.24 | 3.05 (NorESM2-LM) |
| abrupt-4xCO2, years 77-85 (K), 300,000 | 3.02 | 3.82 | 2.85 | 3.29 | 3.58 (NorESM2-LM) |
| ssp370, yearly error (K) | 0.32 / 0.26 | 0.52 / 0.78 | 0.34 / 0.27 | 0.55 / 0.36 | |

Learned strengths at 300,000: a (co2) 0.58 and 1.20, b (ch4) +0.015 and +0.020. Run B at 400,000: a 0.59 and
1.09, b +0.07 and +0.08.

- **Timing.** The five-year wait is gone in both seeds, as in check 2. Both seeds reach their full warming in
  year 2, NorESM2-LM in about year 4. After that run E stays level. NorESM2-LM keeps rising slowly (3.05 K in
  years 41-50, 3.58 K in years 77-85).
- **Size.** Seed 1 is close to NorESM2-LM after the jump (2.98 against 3.05 K in years 41-50). Seed 2 is 0.6 K
  too warm. The same two seeds differed in the same direction in run B, and a is again about 0.6 and 1.1 to 1.2.
- **ch4 lost most of its effect** (+0.03 K, run B +0.14 K, reference +0.22 K).
- **Seed 2 at 300,000 cannot be used for the effect of co2.** With co2 held, its warming stays near 0.8 to 1.2 K
  until about 2075 and then jumps to 3.0 to 3.6 K. The aerosol maps do that: with the maps held the same model
  follows NorESM2-LM to within 0.03 K in the last three decades (2.38, 2.79, 3.10 against 2.41, 2.75, 3.07 K).
  At 260,000 the jump is not there and the effect of co2 is 2.73 K.
- Seed 1 follows ssp370 well (last 10 years 2.91 K, NorESM2-LM 2.92 K).

## Files

`wobble_check.py` / `.csv` / `wobble_jump_curves.npz`, `volcano_check.py` / `.csv` / `volcano_composite.npz`,
`plot_jump.py` / `jump_timing.png`, `now_test/eval_<test>/` and `runE/eval_<test>/` (from
`scripts/evaluate_4xco2_rollout.py`), `plot_runE.py` / `runE_curves.png`, `long_memory_check.py` /
`long_memory_check.csv` / `long_memory_unseen.csv` / `long_memory_curves.npz`, `plot_long_memory.py` /
`long_memory_jump.png`, `additive_check.py` / `additive_check.csv` / `additive_temperature.csv` /
`additive_curves.npz`, `plot_additive.py` / `additive_jump.png`.
