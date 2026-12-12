"""az1: do the gates and the attention weights of the global transition say what the model does?

For every trained model in which CO2 and CH4 pass through the attention (forcing_response "free"):

1. What the model's inside says, read from the trained global transition along its own ssp370 rollout:
   - gate of every input (0 = closed, 1 = open);
   - attention weight of every input (the weights of all inputs sum to 1), mean over the last 10 years.
2. What the model does when one input is changed:
   - one step: the predicted next z2 with all inputs as they are, minus the same with one input (or all CO2 inputs,
     or all CH4 inputs) put back to its January-2015 value; mean over the last 10 years, in kelvin;
   - whole rollout: ssp370 as it is, minus ssp370 with the CO2 inputs (or the CH4 inputs) held at their
     January-2015 values for the whole century; global mean of the last 10 years, in kelvin.
3. A physics reference for the split between the two gases: the 3-layer ocean response to CO2 and to CH4 that the
   loader computes for the models with ``forcing_response: ebm`` (kelvin, FaIR ocean fitted to NorESM2-LM).

Needs three rollouts per model made with rollout_bf.py --custom-scenario-npz (labels asis, co2fix, ch4fix).
Writes attention_vs_effect_models.csv (one row per model), attention_vs_effect_inputs.csv (one row per model and
input) and gmst_cache/ (annual global means, not committed).

Usage: python attention_vs_effect.py <results root> <statistics .npy> <run folder of an ebm model> "label=folder" ...
"""

import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

from climatem.model.attention_global import AttentionTransitionGlobal

X = Path(__file__).parent
root, stats_file, ebm_run = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
MODELS = [a.split("=") for a in sys.argv[4:]]
STD = float(np.asarray(np.load(stats_file, allow_pickle=True).item()["target"]["std"]).ravel()[0])
CACHE = X / "gmst_cache"
CACHE.mkdir(exist_ok=True)
LAST, FIRST = slice(-120, None), slice(0, 120)  # the last and the first 10 years of the rollout, in steps


def run_folder(folder):
    hits = [h for h in sorted(glob.glob(str(root / folder / "VALID_AUG_100*"))) if glob.glob(h + "/rollouts/*custom-asis")]
    if len(hits) != 1:
        raise SystemExit(f"{folder}: expected one run folder with a custom-asis rollout, found {len(hits)}")
    return Path(hits[0])


def rollout_dir(run, scenario):
    hits = sorted(glob.glob(str(run / "rollouts" / f"*iter120000_{scenario}")))
    if len(hits) != 1:
        raise SystemExit(f"{run}: expected one iter120000 rollout of {scenario}, found {len(hits)}")
    return Path(hits[0])


def monthly(run, scenario, kind):
    """Monthly series over the rollout, mean over particles: kind 'map' = global mean of the temperature map (K,
    relative to the normalisation mean), kind 'z2' = the global latent (normalised units)."""
    cache = CACHE / f"{run.parent.name}_{scenario}_{kind}.npy"
    if cache.exists():
        return np.load(cache)
    d = rollout_dir(run, scenario)
    suffix = "_global" if kind == "z2" else ""
    n = len(glob.glob(str(d / "trajectory_iteration_*_global.npy")))
    out = np.array([np.load(d / f"trajectory_iteration_{t}{suffix}.npy").mean() for t in range(n)])
    out = out * STD if kind == "map" else out
    np.save(cache, out)
    return out


def load_transition(run):
    p = json.load(open(run / "params.json"))
    mp, dp = p["model_params"], p["data_params"]
    if mp.get("forcing_response", "free") != "free":
        raise SystemExit(f"{run}: the forcings do not pass through the attention in this model")
    sd = torch.load(run / "model.pth", map_location="cpu", weights_only=False)
    sd = {k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("transition_model_global.")}
    n_tokens = sd["pos_embed"].shape[0]
    tau = 5
    n_lags = (n_tokens - tau) // 2
    net = AttentionTransitionGlobal(
        1, 1, tau, mp["num_layers"], mp["num_hidden"], d_y_co2=1, d_y_ch4=1, attention_dim=mp["attention_dim"],
        gate=mp["attention_gate"], gate_anchor=mp.get("attention_gate_anchor", False), n_forcing_lags=n_lags,
        memory_labels=[f"mem{y}y" for y in (dp.get("global_memory_years") or [])],
    )
    net.load_state_dict(sd)
    return net.eval()


@torch.no_grad()
def one_step(net, z_hist, co2, ch4):
    """z_hist (n, 5), co2 / ch4 (n, lags) -> next z2 (n,), attention (n, tokens)."""
    out = net(z_hist[:, :, None, None], 0, 0, y_co2=co2[:, :, None], y_ch4=ch4[:, :, None])
    return out[:, 0].numpy(), net.last_attention[:, 0].numpy()


# physics reference: ocean response to each gas, kelvin, from an ebm model's ssp370 inputs (channel after the 6 lags)
g = np.load(rollout_dir(ebm_run, "ssp370") / "gt_all_y_ssp370.npz")
ebm = {gas: g[key][:, 0, 6, 0] for gas, key in (("CO2", "all_co2"), ("CH4", "all_ch4"))}
rise = {gas: v[LAST].mean() - v[0] for gas, v in ebm.items()}
PHYS_SHARE = rise["CH4"] / (rise["CO2"] + rise["CH4"])
print(f"physics reference (3-layer ocean, ssp370, last 10 years minus January 2015): CO2 {rise['CO2']:+.2f} K, "
      f"CH4 {rise['CH4']:+.2f} K, CH4 share {PHYS_SHARE:.2f}")

rows_m = [["model", "gates_closed_CO2", "gates_closed_CH4", "mean_gate_CO2", "mean_gate_CH4", "attention_z2",
           "attention_CO2", "attention_CH4", "attention_CH4_share_of_gases", "one_step_CO2_K", "one_step_CH4_K",
           "one_step_CH4_share", "rollout_CO2_K", "rollout_CH4_K", "rollout_CH4_share", "rollout_rise_K",
           "rollout_repeat_difference_K", "physics_CH4_share", "rank_agreement_attention_vs_one_step"]]
rows_i = [["model", "input", "gate", "attention", "one_step_effect_K"]]
for label, folder in MODELS:
    run = run_folder(folder)
    net = load_transition(run)
    labels = net.token_labels
    nz, nl = net.n_z_tokens, net.n_forcing_lags
    gt = np.load(rollout_dir(run, "custom-asis") / "gt_all_y_custom-asis.npz")
    co2 = torch.tensor(gt["all_co2"][:, 0, :, 0], dtype=torch.float32)
    ch4 = torch.tensor(gt["all_ch4"][:, 0, :, 0], dtype=torch.float32)
    z2 = torch.tensor(monthly(run, "custom-asis", "z2"), dtype=torch.float32)
    steps = np.arange(5, len(z2))
    hist = torch.stack([z2[t - 5 : t] for t in steps])
    c, m = co2[steps], ch4[steps]
    base, att = one_step(net, hist, c, m)
    gate = net.gate(sample=False)[0].detach().numpy() if net.use_gate else np.ones(len(labels))
    att_last = att[LAST].mean(0)

    def held(tokens_co2, tokens_ch4):
        """Next z2 with the listed inputs put back to their January-2015 values; returns the effect in kelvin."""
        c2, m2 = c.clone(), m.clone()
        c2[:, tokens_co2] = co2[0, tokens_co2]
        m2[:, tokens_ch4] = ch4[0, tokens_ch4]
        return float((base - one_step(net, hist, c2, m2)[0])[LAST].mean() * STD)

    every = list(range(nl))
    step_co2, step_ch4 = held(every, []), held([], every)
    single = [held([j], []) for j in range(nl)] + [held([], [j]) for j in range(nl)]
    for j, lab in enumerate(labels):
        rows_i.append([label, lab, f"{gate[j]:.3f}", f"{att_last[j]:.4f}", "" if j < nz else f"{single[j - nz]:+.4f}"])
    a, s = att_last[nz:], np.abs(single)
    rank = lambda v: np.argsort(np.argsort(v))  # noqa: E731
    agree = float(np.corrcoef(rank(a), rank(s))[0, 1])  # Spearman rank correlation over the forcing inputs

    T = {sc: monthly(run, sc, "map") for sc in ("custom-asis", "custom-co2fix", "custom-ch4fix", "ssp370")}
    last = {sc: v[LAST].mean() for sc, v in T.items()}
    r_co2, r_ch4 = last["custom-asis"] - last["custom-co2fix"], last["custom-asis"] - last["custom-ch4fix"]
    a_co2, a_ch4 = att_last[nz : nz + nl].sum(), att_last[nz + nl :].sum()
    g_co2, g_ch4 = gate[nz : nz + nl], gate[nz + nl :]
    rows_m.append([
        label, int((g_co2 < 0.5).sum()), int((g_ch4 < 0.5).sum()), f"{g_co2.mean():.2f}", f"{g_ch4.mean():.2f}",
        f"{att_last[:nz].sum():.2f}", f"{a_co2:.2f}", f"{a_ch4:.2f}", f"{a_ch4 / (a_co2 + a_ch4):.2f}",
        f"{step_co2:+.3f}", f"{step_ch4:+.3f}", f"{step_ch4 / (step_co2 + step_ch4):.2f}",
        f"{r_co2:+.2f}", f"{r_ch4:+.2f}", f"{r_ch4 / (r_co2 + r_ch4):.2f}",
        f"{last['custom-asis'] - T['custom-asis'][FIRST].mean():+.2f}",
        f"{last['custom-asis'] - last['ssp370']:+.2f}", f"{PHYS_SHARE:.2f}", f"{agree:+.2f}",
    ])
    print(" | ".join(str(v) for v in rows_m[-1]))
for name, rows in (("attention_vs_effect_models.csv", rows_m), ("attention_vs_effect_inputs.csv", rows_i)):
    with open(X / name, "w", newline="") as f:
        csv.writer(f).writerows(rows)
print(" | ".join(rows_m[0]))
print("wrote", X / "attention_vs_effect_models.csv", "and attention_vs_effect_inputs.csv")
