"""Dial test: does the trained formula model's own fit care which of its six past co2 values it uses?

The formula models (forcing_response "physics") ended training with the whole co2 share on the value of 60 months
ago. This script loads a trained model, moves the whole co2 share to each of the six values in turn, lets the co2
strength a re-adjust (a short grid of factors), and measures the model's own training error on the training runs.
Nothing is trained and nothing in the run folder is changed. No abrupt-4xCO2 and no ssp370 data is used.

It reuses the training script for data and model set-up and replaces only the training loop.

Usage (from scripts/, see logs/run_dial_test.sbatch):
    DIAL_RUN=<run folder holding model.pth> DIAL_OUT=<csv file> \
    accelerate launch dial_test.py --config-path <config of that run> \
        --hp exp_params.random_seed=<seed of that run> --hp 'exp_params.exp_path=$SCRATCH/results/dial_test_tmp/'
"""

import os
import runpy
import time
from pathlib import Path

import numpy as np
import torch

RUN = Path(os.environ["DIAL_RUN"])
OUT = Path(os.environ["DIAL_OUT"])
MODEL_FILE = os.environ.get("DIAL_MODEL", "model.pth")
N_BATCHES = int(os.environ.get("DIAL_BATCHES", "50"))
FACTORS = [0.80, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00, 1.02, 1.06, 1.10, 1.15, 1.20, 1.30, 1.40, 1.60]  # tried for the co2 strength a
POSITIONS = ["60 months ago", "12-59 months ago", "5-11 months ago", "2-4 months ago", "1 month ago", "now"]
KELVIN_PER_UNIT = 1.3174365  # std of the target normalisation (train+val statistics file)


def dial_test(self):
    """Replacement for TrainingLatent.train_with_QPM: evaluate, write the csv, stop."""
    model = self.accelerator.unwrap_model(self.model)
    device = next(model.parameters()).device
    state = torch.load(RUN / MODEL_FILE, map_location=device)
    model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    model.eval()
    with torch.no_grad():  # same as the rollouts: connections above 0.5 are kept
        model.mask.fix((model.get_adj() > 0.5).type(torch.Tensor))

    tg = model.transition_model_global
    assert getattr(tg, "forcing_response", None) == "physics", "dial test is written for the formula models"
    nz, nl = tg.n_z_tokens, tg.n_forcing_lags
    assert nl == len(POSITIONS)
    original = tg._forward_physics
    dial = {"co2": None}

    def forced(logits, vals, out_idx, y_co2, y_ch4):
        if dial["co2"] is not None:  # whole co2 share on one value
            logits = logits.clone()
            logits[:, nz : nz + nl] = -1e9
            logits[:, nz + dial["co2"]] = 0.0
        return original(logits, vals, out_idx, y_co2, y_ch4)

    tg._forward_physics = forced
    a_trained = tg.forcing_scale.data.clone()
    print(f"DIAL: model {RUN / MODEL_FILE}; a = {a_trained[:, 0].tolist()}, b = {a_trained[:, 1].tolist()}")

    # fixed set of training batches, reused for every setting
    batches = []
    for _ in range(N_BATCHES):
        try:
            batch = next(self.data_loader_train)
        except StopIteration:
            break  # one full pass over the training data
        g, s = batch["global_forcings"], batch["spatial_forcings"]
        batches.append([torch.nan_to_num(t) for t in (batch["x"], batch["y"], g[:, :, 0], s[:, :, 0], g[:, :, 1], s[:, :, 1])])
    print(f"DIAL: {len(batches)} training batches of {batches[0][0].shape[0]} months")

    def evaluate(position, factor):
        dial["co2"] = position
        tg.forcing_scale.data = a_trained.clone()
        tg.forcing_scale.data[:, 0] *= factor
        rows = []
        with torch.no_grad():
            for i, (x, y, y_co2, y_aer, y_ch4, y_so2) in enumerate(batches):
                torch.manual_seed(1000 + i)  # same random draws for every setting: differences are paired
                out = self.get_nll(x, y[:, 0], None, y_co2=y_co2, y_aerosol=y_aer, y_ch4=y_ch4, y_so2=y_so2)
                nll, recons, kl, gmst = out[0], out[1], out[2], out[-1]
                rows.append([float(nll), float(recons), float(kl), float(gmst)])
        r = np.asarray(rows)
        total = r[:, 0] + self.optim_params.gmst_coeff * r[:, 3]  # the data part of the training loss
        return r, total

    t0 = time.time()
    base_rows, base_total = evaluate(None, 1.0)
    print(f"DIAL: one setting takes {time.time() - t0:.1f} s")
    lines = [
        "setting,factor on a,training loss (data part),change vs trained,standard error of the change,"
        "miss of next-month global temperature (K),nll,kl"
    ]

    def add(label, factor, rows, total):
        diff = total - base_total
        se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
        miss = np.sqrt(rows[:, 3].mean()) * KELVIN_PER_UNIT
        lines.append(
            f"{label},{factor},{total.mean():.4f},{diff.mean():+.4f},{se:.4f},{miss:.4f},"
            f"{rows[:, 0].mean():.4f},{rows[:, 2].mean():.4f}"
        )
        return total.mean(), diff.mean(), se, miss

    summary = [("as trained", 1.0) + add("as trained", 1.0, base_rows, base_total)]
    for p, name in enumerate(POSITIONS):
        best = None
        for f in FACTORS:
            rows, total = evaluate(p, f)
            res = add(name, f, rows, total)
            if best is None or res[0] < best[2]:
                best = (name, f) + res
        summary.append(best)
    rows, total = evaluate(None, 0.0)
    summary.append(("co2 switched off", 0.0) + add("co2 switched off", 0.0, rows, total))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"DIAL: wrote {OUT} ({time.time() - t0:.0f} s)")
    print("DIAL SUMMARY (best factor per value): setting | factor | loss | change vs trained | s.e. | miss K")
    for name, f, tot, d, se, miss in summary:
        print(f"DIAL   {name:18s} | {f:4.2f} | {tot:10.4f} | {d:+9.4f} | {se:7.4f} | {miss:.4f}")
    raise SystemExit(0)


if __name__ == "__main__":
    from climatem.model import train_model, train_model_multi

    train_model.TrainingLatent.train_with_QPM = dial_test
    train_model_multi.TrainingLatent.train_with_QPM = dial_test
    runpy.run_path(str(Path(__file__).with_name("main_picabu.py")), run_name="__main__")
