"""Does a trained step use its own temperature? A check on the finished runs, no training.

For each run: the 4x jump rollout as usual, and a second rollout that is identical until the end of year 30. There the
model's whole temperature history is made 1 K warmer. A step that looks at its own temperature should lose part of the
extra 1 K over the following years. A step that only turns the CO2 history into a warming speed keeps it for ever.
Writes own_temperature_check.csv: how much of the 1 K is left in the years 31-40, 61-70 and 91-100.

Also prints which CO2 levels the months of the training set with slow CO2 changes only cover.

Usage: python docs/experiments/2026-12-11_global_step_240_fair/own_temperature_check.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
from fair240_eval import load_run  # noqa: E402
from fair240_train import PAD, forward, yearly  # noqa: E402

ROOT = Path(os.path.expandvars("$SCRATCH/results/fair240"))
DATA = Path(os.path.expandvars("$SCRATCH/data/fair_julien_240"))
SHIFT_AFTER_MONTH, SHIFT = 360, 1.0  # the end of year 30; kelvin

sub = np.load(DATA / "subset.npz")
co2_0, ch4_0, _ = (float(v) for v in sub["baseline"])
gases = np.load(DATA / "tests_v2.npz")["abrupt-4xCO2|gases"]
device = torch.device("cpu")


@torch.no_grad()
def two_rollouts(model, win, a, norm):
    """Row 0: the 4x rollout as usual. Row 1: the same, 1 K warmer from the end of year 30 on."""
    t_mean, t_std, step_std, c_mean, c_std, m_mean, m_std = norm
    front = np.ones(PAD, dtype=np.float32)
    cn = torch.tensor((np.concatenate([front * co2_0, gases[0]]) - c_mean) / c_std, dtype=torch.float32).repeat(2, 1)
    mn = torch.tensor((np.concatenate([front * ch4_0, gases[1]]) - m_mean) / m_std, dtype=torch.float32).repeat(2, 1)
    total = cn.shape[1]
    tn = torch.full((2, total), (0.0 - t_mean) / t_std)
    rows = torch.arange(2)
    for pos in range(PAD + 1, total):
        if pos == PAD + SHIFT_AFTER_MONTH + 1:
            tn[1, :pos] += SHIFT / t_std
        p = torch.full((2,), pos)
        out = forward(model, win.temperature(tn, rows, p), win.gas(cn, rows, p, False), win.gas(mn, rows, p, False))
        tn[:, pos] = out if a["target"] == "level" else tn[:, pos - 1] + out * step_std / t_std
    return (tn[:, PAD:] * t_std + t_mean).numpy()


lines = ["run,left of the extra 1 K in years 31-40 (K),in years 61-70 (K),in years 91-100 (K)"]
for run in sorted(p for p in ROOT.iterdir() if (p / "model.pt").exists()):
    model, win, a, norm = load_run(run, device)
    usual, warmer = yearly(two_rollouts(model, win, a, norm))
    left = warmer - usual
    lines.append(f"{run.name},{left[30:40].mean():.2f},{left[60:70].mean():.2f},{left[90:].mean():.2f}")
    print(lines[-1], flush=True)
(HERE / "own_temperature_check.csv").write_text("\n".join(lines) + "\n")
print("wrote", HERE / "own_temperature_check.csv")

# which CO2 levels does the training set with slow CO2 changes only cover? (same selection as fair240_train.py with
# --max-yearly-move 20 --no-start-jump --holdout 3,6,14,25,35,38,43)
holdout = [3, 6, 14, 25, 35, 38, 43]
co2 = sub["co2_paths"].astype(np.float32)
co2_p = np.concatenate([np.full((co2.shape[0], PAD), co2_0, dtype=np.float32), co2], axis=1)
move = np.zeros_like(co2_p)
move[:, 12:] = np.abs(co2_p[:, 12:] - co2_p[:, :-12])
worst = np.stack([move[:, max(0, e - 239) : e + 1].max(1) for e in range(co2_p.shape[1])], axis=1)
allowed = worst <= 20.0
allowed[:, : PAD + 1] = False
allowed[holdout] = False
allowed[co2[:, 0] > co2_0 + 1e-3] = False
levels = co2_p[allowed]
fastest = move[allowed]
print(f"slow training set: {allowed.sum()} path-months on {int((allowed.sum(1) > 0).sum())} CO2 paths; CO2 from {levels.min():.0f} "
      f"to {levels.max():.0f} ppm, half of the months above {np.median(levels):.0f} ppm; share of the months above 557 ppm "
      f"(2x) {np.mean(levels > 556.6):.2f}, above 1000 ppm {np.mean(levels > 1000):.2f}; fastest change in any of these "
      f"months {fastest.max():.1f} ppm in 12 months")
for i in np.nonzero(allowed.sum(1) > 0)[0]:
    months = np.nonzero(allowed[i])[0] - PAD
    print(f"  CO2 path {i}: {allowed[i].sum()} months (month {months.min()} to {months.max()}), CO2 {co2_p[i][allowed[i]].min():.0f} "
          f"to {co2_p[i][allowed[i]].max():.0f} ppm, the whole path goes from {co2[i].min():.0f} to {co2[i].max():.0f} ppm")
