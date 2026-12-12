# Why did the formula models pick the co2 value of 60 months ago? (2026-12-10)

## Where we are

- All four formula models put the full share on the co2 value of 60 months ago. Under 4xCO2 that gives a 5-year wait.
- They did this in the first 20,000 of 400,000 iterations (92 to 98 % by then) and never moved again.
- The training runs hardly tell co2 of today from co2 of 5 years ago. A fit with today's value misses NorESM by
  0.164 K, a fit with the 5-year-old value by 0.165 K. NorESM's own temperature jumps by 0.13 K from year to year.
- An ocean part with learned speeds has the same problem. Speeds from 3 months to 8 years fit the training runs
  equally well (within 0.002 K). These equally good fits give 1.7 to 4.2 K in years 1-10 after a jump to 4x co2.
- So how fast the warming follows co2 is not in the training runs. The model's choice is not a learned timing.

Nothing here uses abrupt-4xCO2 or ssp370. Both checks are outside the model, on yearly global mean temperature.

## Check 1: what the models did during training

Share on each of the six past co2 values, from `training_results/attention_<iteration>.txt`.

| model | share on "60 months ago" at 20,000 | at 40,000 | at 400,000 |
|---|---|---|---|
| formula + extra runs, seed 1 | 0.98 | 1.00 | 1.00 |
| formula + extra runs, seed 2 | 0.98 | 1.00 | 1.00 |
| formula, usual runs, seed 1 | 0.92 | 1.00 | 1.00 |
| formula, usual runs, seed 2 | 0.94 | 1.00 | 1.00 |

ch4 did not settle the same way. At 400,000 it sits on "now" in one model, on "1 month ago" in another and on
"60 months ago" in the two models without the extra runs.

## Check 2: does older co2 fit the temperature better? (`lag_check.py`, `lag_check.png`, `lag_check.csv`)

Fit `T = c + a ln(co2(year - L)/co2_1850) + b (sqrt(ch4(year - L)/ch4_1850) - 1)` to the yearly global mean
temperature of the training runs, for different ages L of the gas value. Years 1880 to 2100.

Average miss of the fit (K):

| runs, gases in the fit | L = 0 | 5 years | 10 years | 30 years |
|---|---|---|---|---|
| greenhouse gases only (hist-GHG + ssp245-GHG), co2 | 0.164 | 0.165 | 0.169 | 0.198 |
| greenhouse gases only, co2 + ch4 | 0.163 | 0.161 | 0.160 | 0.165 |
| usual runs (historical + ssp126, + ssp245), co2 | 0.187 | 0.177 | 0.173 | 0.211 |
| usual runs, co2 + ch4 | 0.162 | 0.166 | 0.171 | 0.190 |
| all three together, co2 + ch4 | 0.171 | 0.171 | 0.173 | 0.183 |

Between 0 and 5 years the miss changes by 0.010 K at most. Only one case leans toward older values (usual runs,
co2 alone: 0.187 to 0.177). The usual runs also have aerosols, which this fit does not see.

## Check 3: would an ocean part find its speeds? (`ocean_check.py`, `ocean_check.csv`)

`heat = a ln(co2/co2_1850) + b (sqrt(ch4/ch4_1850) - 1)`; a fast and a slow store follow `heat` with speeds
`t_fast` and `t_slow`; `T = c + s fast + (1 - s) slow`. For each of 119 settings of (t_fast, t_slow, s) the
numbers a, b, c are fitted.

| runs | best miss (K) | settings within 0.002 K of the best | t_fast of those | years 1-10 after a 4x jump (K) |
|---|---|---|---|---|
| greenhouse gases only | 0.156 | 41 of 119 | 3 months to 16 years | 0.4 to 2.0 |
| usual runs | 0.162 | 14 of 119 | 3 months to 2 years | 3.5 to 4.4 |
| all three together | 0.171 | 42 of 119 | 3 months to 8 years | 1.7 to 4.2 |

The 4x numbers come from the fitted formula alone. No abrupt-4xCO2 data was read.

## Check 4: which mix of the model's six co2 values fits best? (`mix_check.py`)

The same co2 term as in the model (shares of the six values, adding up to 1, times a), fitted outside the model
to the yearly global temperature.

| runs | fit with co2 alone | fit with co2 and ch4 |
|---|---|---|
| usual runs | 100 % on "60 months ago" | co2 100 % on "now" (ch4 cools, b = -0.76) |
| greenhouse gases only | 39 % on "12-59 months", 61 % on "5-11 months" | co2 100 % on "60 months ago" (b = +0.31) |
| all three together | 100 % on "60 months ago" | co2 100 % on "5-11 months" (b = -0.48) |

Miss with one co2 value alone, usual runs: 0.177 K (60 months ago), 0.181, 0.186, 0.187, 0.187, 0.187 K (now).

Two things follow.

- The best mix is almost always one single value. The six values are nearly the same number (in 2014 the term
  ln(co2/co2_1850) is 0.335 for "now" and 0.308 for "60 months ago"), so a mix of them is the same as co2 of one
  age in between. The shares are in effect one dial: how old the co2 should be, between 0 and 60 months.
- With co2 alone, older fits slightly better, and in check 2 the best age is 7 to 10 years. The dial ends at 60
  months, so the best setting is the end of the dial. This is what the models did.
- Which end wins changes with what else is in the fit (ch4 in or out, which runs). All differences are 0.003 to
  0.010 K. So the choice is a real but very small advantage, not a firm measurement of timing.

## Check 5: the same question inside the trained models (`scripts/dial_test.py`, `dial_test_<run>.csv`)

For each of the four trained formula models (400,000 iterations): the whole co2 share is moved to each of the six
values in turn, the co2 strength a may re-adjust (17 factors from 0.80 to 1.60), and the model's own training
error is measured on its training months (monthly maps, the data part of the training loss, same random draws for
every setting). Nothing is trained. Yardstick: how much worse the error gets when co2 is switched off.

| model | a as trained | "now" instead of "60 months ago": error worse by | co2 switched off: error worse by | miss of next-month global temperature, 60 months / now (K) |
|---|---|---|---|---|
| formula + extra runs, seed 1 | 0.59 | 0.05 | 69 | 0.1283 / 0.1286 |
| formula + extra runs, seed 2 | 1.09 | 0.18 | 170 | 0.1061 / 0.1075 |
| formula, usual runs, seed 1 | 0.68 | 0.03 | 60 | 0.1092 / 0.1094 |
| formula, usual runs, seed 2 | 2.23 | 0.80 | 741 | 0.1051 / 0.1116 |

- "60 months ago" is the best value in all four models, as in training.
- "now" is worse by about one thousandth of what co2 as a whole is worth to the error (0.04 to 0.11 %).
  In the two seed-1 models the difference is not larger than its own uncertainty (about 0.05).
- So the answer inside the model, on monthly maps, is the same as outside on yearly means.
- Limit: only a re-adjusts. The rest of the model stays as trained with the 60-month value, which favours that
  value. Its real advantage is at most what is measured here.
- Side observation, not followed up: in the two seed-1 models the error is lowest with a different strength than
  the trained one (factor 1.15 and 0.92). The test runs the model as the rollouts do (connections above 0.5 kept,
  no random gates), which is not exactly how training runs it.

## What this means

- The 5-year wait comes from a very small advantage of older co2 (0.010 K) and from the dial ending at 60
  months (check 4). It is not a firm finding about the climate: the advantage changes sign when ch4 is fitted too.
  That the model is in the "co2 alone" case when it decides (first 20,000 iterations) is my reading, not tested.
- Building the ocean part and training it on the same runs would not fix the timing. Its speeds would also be
  decided by a small lean.
- This matches the FaIR fit of 2026-10-26: without help from typical ocean values, the fit on historical + SSPs
  gave the same short-term warming (1.56 K per doubling while co2 rises) but a long-term warming of 20.4 K
  instead of 2.22 K.
- Checks 2 to 4 use yearly global means and a simple fit. Check 5 repeats the question with the model's own
  training error on monthly maps and gives the same answer.

## Ways forward

- Extra data (NorESM runs in which co2 changes fast): ruled out by the user on 2026-12-10 as cheating. "This is a
  problem we need to solve without this."
- Physics knowledge with fixed numbers: ruled out earlier as cheating.
- The finding itself stands and can be reported: the timing of the co2 response cannot be learned from scenario
  runs alone.
- Open: ways that use only the runs we have. Two ideas of mine, not built and not agreed: (1) the historical run
  holds sudden changes, the large volcanic eruptions, which the model is not told about; (2) let co2 heat fade in
  with the same speed with which the model's own month-to-month ups and downs of global temperature fade out.
