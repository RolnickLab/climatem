"""Rollouts of a trained 240-month global step (scripts/fair240_train.py) on any set of FaIR test paths.

Rebuilds the model from the run folder (summary.json holds the settings and the normalisation, model.pt the weights),
then, for every path in the tests file, lets the model run for 100 years from the pre-industrial state. Also gives the
effect of each gas in kelvin: the rollout of the path minus the rollout with that gas held at its pre-industrial level.

Usage:
    python scripts/fair240_eval.py --run $SCRATCH/results/fair240/<name> --tests $SCRATCH/data/fair_julien_240/tests_v2.npz
Writes eval_<tests file name>.npz and .json into the run folder.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fair240_train import PAD, AttentionTransitionGlobal, Windows, rollout, yearly  # noqa: E402


def load_run(run_dir, device):
    summary = json.loads((Path(run_dir) / "summary.json").read_text())
    a = summary["args"]
    win = Windows(a["inputs"], device)
    model = AttentionTransitionGlobal(
        d=1, d_z=1, tau=win.tau, num_layers=a["num_layers"], num_hidden=a["num_hidden"], d_y_co2=1, d_y_ch4=1,
        attention_dim=a["attention_dim"], gate=False, n_forcing_lags=win.n_lags, forcing_response="free",
    ).to(device)  # fmt: skip
    model.load_state_dict(torch.load(Path(run_dir) / "model.pt", map_location=device))
    model.eval()
    return model, win, a, summary["norm"]


def make_roll(model, win, a, norm, co2_0, ch4_0, device):
    t_mean, t_std, step_std, c_mean, c_std, m_mean, m_std = norm

    def roll(co2, ch4):
        co2, ch4 = np.atleast_2d(co2).astype(np.float32), np.atleast_2d(ch4).astype(np.float32)
        front = np.ones((co2.shape[0], PAD), dtype=np.float32)
        cn = torch.tensor((np.concatenate([front * co2_0, co2], 1) - c_mean) / c_std, device=device)
        mn = torch.tensor((np.concatenate([front * ch4_0, ch4], 1) - m_mean) / m_std, device=device)
        out = rollout(model, win, cn, mn, (0.0 - t_mean) / t_std, step_std / t_std, a["target"])
        return (out * t_std + t_mean).cpu().numpy()

    return roll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tests", required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, win, a, norm = load_run(args.run, device)
    tests = np.load(args.tests)
    names = [str(v) for v in tests["names"]]
    first = tests[f"{names[0]}|gases"]
    co2_0, ch4_0 = float(first[0].min()), float(first[1].min())  # the abrupt paths keep CH4 at its 1750 level
    co2_0 = min(co2_0, 278.3)
    roll = make_roll(model, win, a, norm, co2_0, ch4_0, device)

    out, table = {}, {}
    n_time = first.shape[1]
    flat = np.ones(n_time, dtype=np.float32)
    control = roll(co2_0 * flat, ch4_0 * flat)[0]
    out["control|pred"] = control
    for name in names:
        gases, t_all = tests[f"{name}|gases"], tests[f"{name}|temps"]
        batch = roll(
            np.stack([gases[0], co2_0 * flat, gases[0]]),  # as given | CO2 held | CH4 held
            np.stack([gases[1], gases[1], ch4_0 * flat]),
        )
        pred, co2_held, ch4_held = batch
        truth = t_all.mean(1)
        out[f"{name}|pred"], out[f"{name}|truth"] = pred, truth
        out[f"{name}|co2_held"], out[f"{name}|ch4_held"] = co2_held, ch4_held
        out[f"{name}|p16"], out[f"{name}|p84"] = np.percentile(t_all, 16, axis=1), np.percentile(t_all, 84, axis=1)
        yp, yt = yearly(pred), yearly(truth)
        table[name] = {
            "year 1": [float(yp[0]), float(yt[0])], "year 2": [float(yp[1]), float(yt[1])],
            "year 5": [float(yp[4]), float(yt[4])], "years 1-10": [float(yp[:10].mean()), float(yt[:10].mean())],
            "years 41-50": [float(yp[40:50].mean()), float(yt[40:50].mean())],
            "years 91-100": [float(yp[90:].mean()), float(yt[90:].mean())],
            "miss over 100 years": float(np.sqrt(((yp - yt) ** 2).mean())),
            "effect of co2, years 41-50": float((yp - yearly(co2_held))[40:50].mean()),
            "effect of ch4, years 41-50": float((yp - yearly(ch4_held))[40:50].mean()),
        }  # fmt: skip
        print(f"{name:14s} model | FaIR: " + "  ".join(f"{k} {v[0]:.2f} | {v[1]:.2f}" for k, v in table[name].items()
                                                      if isinstance(v, list))
              + f"  effect of co2 {table[name]['effect of co2, years 41-50']:+.2f} K, of ch4 "
              f"{table[name]['effect of ch4, years 41-50']:+.3f} K (years 41-50)")
    table["control years 91-100"] = float(yearly(control)[90:].mean())
    print(f"control (gases stay pre-industrial): {table['control years 91-100']:+.3f} K in years 91-100")
    stem = Path(args.tests).stem
    np.savez(Path(args.run) / f"eval_{stem}.npz", **out)
    (Path(args.run) / f"eval_{stem}.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
