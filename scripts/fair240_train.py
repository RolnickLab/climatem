"""Julien's proposal as a stand-alone test: the attention global step with the last 240 months as input, on FaIR data.

The model is `climatem.model.attention_global.AttentionTransitionGlobal`, unchanged, in its free form (no formula).
It gets only global numbers (FaIR has no maps) and predicts the global temperature of month t.

    --inputs 240   temperature of the months t-240 .. t-1, CO2 and CH4 of the months t-239 .. t (720 values)
    --inputs old   what the models got until now: temperature of the months t-5 .. t-1 and six values per gas from the
                   last 60 months (this month, last month, one from 2-4, 5-11 and 12-59 months ago, the value of 60
                   months ago; a random month of each stretch in training, the average in tests, as Shan's loader does)
    --target level   the model gives the temperature of month t (as the real model gives z2)
    --target change  the model gives the change from month t-1 to month t

Data: the cut of Julien's FaIR set made by fair240_prepare.py. Before the first month of a path the history is filled
with the pre-industrial state (gases at their 1750 level, temperature 0): that is how FaIR was started for these runs.
Some CO2 paths are kept out of training (`--holdout`). Training is one month ahead. The tests are rollouts: the model
is given only the gas paths, starts from the pre-industrial state and feeds its own temperatures back for 100 years.

Usage:
    python scripts/fair240_train.py --subset $SCRATCH/data/fair_julien_240/subset.npz \
        --tests $SCRATCH/data/fair_julien_240/tests.npz --out $SCRATCH/results/fair240/<name> --inputs 240 --target level
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from climatem.model.attention_global import AttentionTransitionGlobal  # noqa: E402

PAD = 240  # months of pre-industrial state put before every path
OLD_INTERVALS = [(60, 60), (12, 59), (5, 11), (2, 4), (1, 1), (0, 0)]  # Shan's RESPONSE_INTERVALS, oldest first


def yearly(x):
    """(..., 1201) monthly values with month 0 first -> (..., 100) yearly means of the months 1 .. 1200."""
    return x[..., 1:].reshape(*x.shape[:-1], 100, 12).mean(-1)


class Windows:
    """Turns (temperature, CO2, CH4) series on a padded time axis into the model's input windows."""

    def __init__(self, inputs, device):
        self.inputs = inputs
        self.device = device
        self.tau = 240 if inputs == "240" else 5
        self.n_lags = 240 if inputs == "240" else len(OLD_INTERVALS)
        self.off_t = torch.arange(-self.tau, 0, device=device)
        self.off_g = torch.arange(-239, 1, device=device) if inputs == "240" else torch.arange(-60, 1, device=device)

    def gas(self, series, rows, p, sample):
        """series: (n, time); rows, p: (b,). Returns (b, n_lags), oldest first."""
        win = series[rows[:, None], p[:, None] + self.off_g]
        if self.inputs == "240":
            return win
        cols = []
        for lo, hi in OLD_INTERVALS:  # lag L sits in column 60 - L
            if lo == hi:
                cols.append(win[:, 60 - lo])
            elif sample:
                lag = torch.randint(lo, hi + 1, (win.size(0),), device=self.device)
                cols.append(win.gather(1, (60 - lag)[:, None]).squeeze(1))
            else:
                cols.append(win[:, 60 - hi : 60 - lo + 1].mean(1))
        return torch.stack(cols, dim=1)

    def temperature(self, series, rows, p):
        return series[rows[:, None], p[:, None] + self.off_t]


def forward(model, z, c, m):
    return model(z[:, :, None, None], 0, 0, c[:, :, None], m[:, :, None]).squeeze(-1)


@torch.no_grad()
def rollout(model, win, co2n, ch4n, t0n, step_scale, target):
    """co2n, ch4n: (n, PAD + 1201) normalised gas paths. Returns (n, 1201) normalised temperatures.

    The model starts from the pre-industrial state (temperature 0 K = t0n) and feeds its own output back.
    """
    n, total = co2n.shape
    tn = torch.full((n, total), t0n, device=co2n.device)
    rows = torch.arange(n, device=co2n.device)
    for pos in range(PAD + 1, total):
        p = torch.full((n,), pos, device=co2n.device)
        out = forward(model, win.temperature(tn, rows, p), win.gas(co2n, rows, p, False), win.gas(ch4n, rows, p, False))
        tn[:, pos] = out if target == "level" else tn[:, pos - 1] + out * step_scale
    return tn[:, PAD:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True)
    ap.add_argument("--tests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", choices=["240", "old"], default="240")
    ap.add_argument("--target", choices=["level", "change"], default="level")
    ap.add_argument("--holdout", default="3,6,14,25,35,38,43", help="CO2 paths kept out of training")
    ap.add_argument("--attention-dim", type=int, default=16)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--num-hidden", type=int, default=8)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--max-yearly-move",
        type=float,
        default=None,
        help="train only on months whose last 240 months of CO2 (pre-industrial fill included) never change by more "
        "than this many ppm within 12 months: a training set without jumps and fast ramps",
    )
    ap.add_argument(
        "--no-start-jump",
        action="store_true",
        help="train only on CO2 paths that start at the pre-industrial level (the others begin with a hidden jump, "
        "because FaIR was started at 0 K with the gases already at the first value of their path)",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    sub = np.load(args.subset)
    co2_0, ch4_0, _ = (float(v) for v in sub["baseline"])
    holdout = sorted(int(v) for v in args.holdout.split(",") if v != "")
    n_traj, n_time, n_mem = sub["temps"].shape
    is_val_traj = np.isin(sub["sel_co2"], holdout)
    temps = sub["temps"]  # (n_traj, 1201, 5) K
    t_mean, t_std = float(temps[~is_val_traj].mean()), float(temps[~is_val_traj].std())
    step_std = float(np.diff(temps[~is_val_traj], axis=1).std())  # size of a monthly change, K
    train_paths = [i for i in range(sub["co2_paths"].shape[0]) if i not in holdout]
    c_mean, c_std = float(sub["co2_paths"][train_paths].mean()), float(sub["co2_paths"][train_paths].std())
    m_mean, m_std = float(sub["ch4_paths"].mean()), float(sub["ch4_paths"].std())

    def pad(x, first):  # (n, 1201) -> (n, PAD + 1201) with the pre-industrial value in front
        return np.concatenate([np.full((x.shape[0], PAD), first, dtype=np.float32), x.astype(np.float32)], axis=1)

    def norm_gases(co2, ch4):
        return (
            torch.tensor((pad(co2, co2_0) - c_mean) / c_std, device=device),
            torch.tensor((pad(ch4, ch4_0) - m_mean) / m_std, device=device),
        )

    series_t = temps.transpose(0, 2, 1).reshape(n_traj * n_mem, n_time)  # one row per (trajectory, parameter set)
    tn_all = torch.tensor((pad(series_t, 0.0) - t_mean) / t_std, device=device)
    co2n_all, ch4n_all = norm_gases(sub["co2_paths"], sub["ch4_paths"])
    co2_row = torch.tensor(np.repeat(sub["sel_co2"], n_mem), device=device)
    ch4_row = torch.tensor(np.repeat(sub["sel_ch4"], n_mem), device=device)
    is_val = torch.tensor(np.repeat(is_val_traj, n_mem), device=device)
    train_rows = torch.nonzero(~is_val).squeeze(1)
    val_rows = torch.nonzero(is_val).squeeze(1)
    t0n = (0.0 - t_mean) / t_std
    step_scale = step_std / t_std  # one unit of a "change" output, in normalised temperature

    # optional: a training set without fast CO2 changes (the situation of the NorESM scenario runs)
    slow_table = slow_count = None
    if args.max_yearly_move is not None or args.no_start_jump:
        limit = args.max_yearly_move if args.max_yearly_move is not None else float("inf")
        co2_p = pad(sub["co2_paths"], co2_0)  # (49, PAD + 1201) ppm
        move = np.zeros_like(co2_p)
        move[:, 12:] = np.abs(co2_p[:, 12:] - co2_p[:, :-12])  # change over the 12 months that end here
        worst = np.stack([move[:, max(0, e - 239) : e + 1].max(1) for e in range(co2_p.shape[1])], axis=1)
        allowed = worst <= limit
        allowed[:, : PAD + 1] = False
        allowed[holdout] = False
        if args.no_start_jump:
            allowed[sub["co2_paths"][:, 0] > co2_0 + 1e-3] = False
        counts = allowed.sum(1)
        table = np.zeros((allowed.shape[0], max(int(counts.max()), 1)), dtype=np.int64)
        for i in range(allowed.shape[0]):
            table[i, : counts[i]] = np.nonzero(allowed[i])[0]
        slow_table, slow_count = torch.tensor(table, device=device), torch.tensor(counts, device=device)
        train_rows = train_rows[slow_count[co2_row[train_rows]] > 0]
        used = [i for i in train_paths if counts[i] > 0]
        print(f"training without fast CO2 changes (at most {limit} ppm in 12 months, "
              f"{'only paths that start pre-industrial' if args.no_start_jump else 'any start level'}): {len(used)} CO2 paths, "
              f"{int(counts.sum())} of {len(train_paths) * (n_time - 1)} path-months, {len(train_rows)} series; paths {used}",
              flush=True)
    print(f"device {device}; {len(train_rows)} training series, {len(val_rows)} held-out series (CO2 paths {holdout}); "
          f"temperature mean {t_mean:.2f} K, std {t_std:.2f} K, monthly change std {step_std:.4f} K", flush=True)

    # ------------------------------------------------------------------ model
    win = Windows(args.inputs, device)
    model = AttentionTransitionGlobal(
        d=1, d_z=1, tau=win.tau, num_layers=args.num_layers, num_hidden=args.num_hidden, d_y_co2=1, d_y_ch4=1,
        attention_dim=args.attention_dim, gate=False, n_forcing_lags=win.n_lags, forcing_response="free",
    ).to(device)  # fmt: skip
    n_par = sum(p.numel() for p in model.parameters())
    print(f"model: {model.n_tokens} input values, {n_par} parameters", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.01)

    def batch(rows, sample):
        s = rows[torch.randint(0, len(rows), (args.batch,), device=device)]
        if sample and slow_table is not None:  # training months without a fast CO2 change in their window
            k = (torch.rand(args.batch, device=device) * slow_count[co2_row[s]]).long()
            p = slow_table[co2_row[s], k]
        else:
            p = torch.randint(PAD + 1, PAD + n_time, (args.batch,), device=device)
        z = win.temperature(tn_all, s, p)
        c = win.gas(co2n_all, co2_row[s], p, sample)
        m = win.gas(ch4n_all, ch4_row[s], p, sample)
        now, before = tn_all[s, p], tn_all[s, p - 1]
        y = now if args.target == "level" else (now - before) / step_scale
        return z, c, m, y, now, before

    def to_level(out, before):
        return out if args.target == "level" else before + out * step_scale

    @torch.no_grad()
    def one_step_miss(rows, n_batches=40):
        model.eval()
        se, se_persist = 0.0, 0.0
        for _ in range(n_batches):
            z, c, m, _, now, before = batch(rows, False)
            se += float(((to_level(forward(model, z, c, m), before) - now) ** 2).mean())
            se_persist += float(((before - now) ** 2).mean())
        model.train()
        return math.sqrt(se / n_batches) * t_std, math.sqrt(se_persist / n_batches) * t_std

    # ------------------------------------------------------------------ training, one month ahead
    t_start = time.time()
    history = []
    for step in range(1, args.steps + 1):
        z, c, m, y, _, _ = batch(train_rows, True)
        loss = ((forward(model, z, c, m) - y) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0 or step == 1 or step == args.steps:
            miss, persist = one_step_miss(val_rows)
            history.append((step, float(loss), miss))
            print(f"step {step:6d}  loss {float(loss):.5f}  miss of next month on held-out paths {miss:.4f} K "
                  f"(repeating last month: {persist:.4f} K)  {time.time() - t_start:5.0f} s", flush=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    miss_val, persist_val = one_step_miss(val_rows, 200)
    miss_train, _ = one_step_miss(train_rows, 200)

    # ------------------------------------------------------------------ tests: 100-year rollouts
    model.eval()

    def roll(co2, ch4):
        cn, mn = norm_gases(np.atleast_2d(co2), np.atleast_2d(ch4))
        return (rollout(model, win, cn, mn, t0n, step_scale, args.target) * t_std + t_mean).cpu().numpy()

    results = {}
    summary = {
        "args": vars(args), "parameters": n_par, "seconds": time.time() - t_start,
        "miss_next_month_heldout_K": miss_val, "miss_next_month_training_K": miss_train,
        "miss_repeating_last_month_K": persist_val, "norm": [t_mean, t_std, step_std, c_mean, c_std, m_mean, m_std],
    }  # fmt: skip

    # Julien's 49 CO2 paths, each with the mean CH4 path; reference = mean of all 8815 FaIR series of that CO2 path
    n_paths = sub["co2_paths"].shape[0]
    pred = roll(sub["co2_paths"], np.repeat(sub["ch4_paths"].mean(0, keepdims=True), n_paths, axis=0))
    err = np.sqrt(((pred - sub["truth_mean"]) ** 2).mean(1))  # per path, over the 100 years
    results["paths_pred"], results["paths_truth"] = pred, sub["truth_mean"]
    results["paths_p16"], results["paths_p84"] = sub["truth_p16"], sub["truth_p84"]
    summary["rollout_miss_training_paths_K"] = float(err[train_paths].mean())
    summary["rollout_miss_heldout_paths_K"] = float(err[holdout].mean())
    summary["rollout_miss_per_path_K"] = [float(e) for e in err]
    summary["spread_between_parameter_sets_K"] = float(sub["truth_std"][:, 1:].mean())
    print(f"rollouts of Julien's CO2 paths: miss over 100 years {err[train_paths].mean():.3f} K on the training paths, "
          f"{err[holdout].mean():.3f} K on the held-out paths {holdout} "
          f"(per held-out path: {', '.join(f'{err[i]:.2f}' for i in holdout)})", flush=True)

    # FaIR test paths (mean over all 500 parameter sets is the reference)
    tests = np.load(args.tests)
    summary["tests"] = {}
    for name in [str(v) for v in tests["names"]]:
        gases, t_all = tests[f"{name}|gases"], tests[f"{name}|temps"]  # (3, 1201), (1201, 500)
        p = roll(gases[0], gases[1])[0]
        truth = t_all.mean(1)
        results[f"{name}|pred"], results[f"{name}|truth"] = p, truth
        results[f"{name}|p16"], results[f"{name}|p84"] = np.percentile(t_all, 16, axis=1), np.percentile(t_all, 84, axis=1)
        yp, yt = yearly(p), yearly(truth)
        row = {
            "year 1": [float(yp[0]), float(yt[0])], "year 2": [float(yp[1]), float(yt[1])],
            "year 5": [float(yp[4]), float(yt[4])], "years 1-10": [float(yp[:10].mean()), float(yt[:10].mean())],
            "years 41-50": [float(yp[40:50].mean()), float(yt[40:50].mean())],
            "years 91-100": [float(yp[90:].mean()), float(yt[90:].mean())],
            "miss over 100 years": float(np.sqrt(((yp - yt) ** 2).mean())),
        }  # fmt: skip
        summary["tests"][name] = row
        print(f"{name:13s} model | FaIR:  " + "  ".join(f"{k} {v[0]:.2f} | {v[1]:.2f}" for k, v in row.items()
                                                       if isinstance(v, list)) + f"  miss {row['miss over 100 years']:.2f} K",
              flush=True)

    # control: all gases stay at the pre-industrial level, so the temperature should stay at 0 K
    flat = np.ones(n_time, dtype=np.float32)
    control = roll(co2_0 * flat, ch4_0 * flat)[0]
    results["control|pred"] = control
    summary["control_years_91-100_K"] = float(yearly(control)[90:].mean())
    print(f"control (gases stay pre-industrial): {summary['control_years_91-100_K']:+.3f} K in years 91-100", flush=True)

    # which months does the model look at? batch-mean attention on held-out series
    z, c, m, _, _, _ = batch(val_rows, False)
    with torch.no_grad():
        forward(model, z, c, m)
    att = model.attention_matrix()[0].numpy()
    results["attention"] = att
    nz, nl = win.tau, win.n_lags
    summary["attention_share"] = {"temperature": float(att[:nz].sum()), "co2": float(att[nz : nz + nl].sum()),
                                  "ch4": float(att[nz + nl :].sum())}  # fmt: skip
    print("share of the attention: " + ", ".join(f"{k} {v:.2f}" for k, v in summary["attention_share"].items()), flush=True)

    summary["history"] = history
    np.savez(out_dir / "results.npz", **results)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote", out_dir / "results.npz", flush=True)


if __name__ == "__main__":
    main()
