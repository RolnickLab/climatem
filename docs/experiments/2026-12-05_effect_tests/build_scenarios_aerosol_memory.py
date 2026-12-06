"""Test scenarios for models trained with the aerosol ocean-response channel (data_params.spatial_forcing_ebm).

These models read, next to the aerosol maps, one more number per aerosol input: the 3-layer ocean model's answer to
the global mean of the map (channel 8 of all_co2 for black carbon, of all_ch4 for SO2). Whenever a test changes the
maps, that number has to be recomputed from the changed maps, otherwise the model would still be told about the
original aerosols. This script writes four scenario files for rollout_bf.py --custom-scenario-npz:

- aeronly     : historical aerosol maps 1929-2014, CO2 and CH4 at 1850 (truth: NorESM2-LM hist-aer)
- ctrl1850    : the same with the maps of 1850 repeated (channel = 0)
- lowntcf     : ssp370 with the aerosol maps of ssp370-lowNTCF for 2015-2054 (cleaner air)
- frozen2015  : ssp370 with the aerosol maps of 2015 repeated, month by month

Check before anything is written: the channel recomputed from ssp370's own maps must equal the one a real ssp370
rollout of such a model saved (same months, same values); the script stops otherwise.

Usage: python build_scenarios_aerosol_memory.py <gt_all_y_ssp370.npz of a model with the channel>
           <..._aerosol_ebm.npy written by the loader> <params.json of that model>
           <folder with aerosol_only_hist_maps.npz, aerosol_only_maps1850.npz, ssp370_with_lowNTCF_maps.npz> <out dir>
"""

import json
import sys
from pathlib import Path

import numpy as np

from climatem.data_loader.cmip6_dataset import aerosol_ebm_channels

gt_file, aer_file, params_file, src, out = (Path(a) for a in sys.argv[1:6])
LAGS, START_1929 = 5, (1929 - 1850) * 12
gt = dict(np.load(gt_file))
st = np.load(aer_file, allow_pickle=True).item()
ocean = json.load(open(params_file))["data_params"]["global_forcing_ebm"]
hist = np.asarray(st["hist"], dtype=np.float64)[0]  # (1980, 2): global mean of the BC and SO2 maps, 1850-2014
n_steps, n_ch = gt["all_co2"].shape[0], gt["all_co2"].shape[2]
if n_ch != 8:
    raise SystemExit(f"expected 8 values per gas (6 past values, ocean response, aerosol response), found {n_ch}")


def monthly_mean(windows):
    """(steps, 1, 6, npix) with step t = months t..t+5 -> global mean of every month, (steps + 5,)."""
    w = np.asarray(windows, dtype=np.float64)
    return np.concatenate([w[:, 0, 0].mean(-1), w[-1, 0, 1:].mean(-1)])


def channel(prefix, scenario):
    """Ocean response to prefix + scenario, returned for the scenario months 5.. (one value per rollout step)."""
    full = np.concatenate([prefix, scenario])[None]
    ch = aerosol_ebm_channels(full, st["baseline"], st["unit"], ocean)[0]
    return ch[len(prefix) + LAGS : len(prefix) + LAGS + n_steps]


def with_channel(template_co2, template_ch4, ch):
    co2, ch4 = template_co2.copy(), template_ch4.copy()
    co2[:, 0, 7, 0], ch4[:, 0, 7, 0] = ch[:, 0], ch[:, 1]
    return co2, ch4


own = np.stack([monthly_mean(gt["all_aerosols"]), monthly_mean(gt["all_so2"])], axis=1)  # (1032, 2)
ch_own = channel(hist, own)
d = max(np.abs(ch_own[:, 0] - gt["all_co2"][:, 0, 7, 0]).max(), np.abs(ch_own[:, 1] - gt["all_ch4"][:, 0, 7, 0]).max())
print(f"check: channel rebuilt from ssp370's own maps vs the rollout's, max abs difference {d:.2e} "
      f"(values span {ch_own.min():+.2f}..{ch_own.max():+.2f})")
if d > 2e-3:
    raise SystemExit("the rebuilt channel does not match the rollout's own - month offset or scaling is wrong")
out.mkdir(parents=True, exist_ok=True)

# ---- aerosols only, 1929-2014, and its control ----
for name, label, ch in (
    ("aerosol_only_hist_maps.npz", "aeronly", channel(hist[:START_1929], hist[START_1929:])),
    ("aerosol_only_maps1850.npz", "ctrl1850", np.zeros((n_steps, 2), dtype="float32")),
):
    old = dict(np.load(src / name))
    if label == "aeronly":  # the maps in the file must be the historical ones the channel is computed from
        seen = np.stack([monthly_mean(old["all_aerosols"]), monthly_mean(old["all_so2"])], axis=1)
        dm = np.abs(seen - hist[START_1929:]).max()
        print(f"check: global mean of the aerosol-only maps vs the loader's historical series, max abs difference {dm:.2e}")
        if dm > 2e-3:
            raise SystemExit("the aerosol-only maps are not the historical maps of 1929-2014")
    pad = lambda a: np.concatenate([a, np.zeros_like(a[:, :, :1])], axis=2)  # noqa: E731
    old["all_co2"], old["all_ch4"] = with_channel(pad(old["all_co2"]), pad(old["all_ch4"]), ch)
    old["label"] = label
    np.savez(out / f"{label}.npz", **old)
    print(f"{label}: aerosol channel BC {ch[:240, 0].mean():+.2f} -> {ch[-240:, 0].mean():+.2f}, "
          f"SO2 {ch[:240, 1].mean():+.2f} -> {ch[-240:, 1].mean():+.2f} (first and last 20 years)")

# ---- ssp370 with the cleaner-air maps ----
low = np.load(src / "ssp370_with_lowNTCF_maps.npz")
low_carrier = np.stack([monthly_mean(low["all_aerosols"]), monthly_mean(low["all_so2"])], axis=1)
ch = channel(hist, low_carrier)
co2, ch4 = with_channel(gt["all_co2"], gt["all_ch4"], ch)
np.savez(out / "lowntcf.npz", label="lowntcf", all_aerosols=low["all_aerosols"], all_so2=low["all_so2"],
         all_co2=co2, all_ch4=ch4)
print(f"lowntcf: channel 2041-54, own vs cleaner air: BC {ch_own[307:475, 0].mean():+.2f} vs {ch[307:475, 0].mean():+.2f}, "
      f"SO2 {ch_own[307:475, 1].mean():+.2f} vs {ch[307:475, 1].mean():+.2f}")

# ---- ssp370 with the maps of 2015 repeated ----
idx = np.arange(n_steps) % 12
# step t reads the window of step t mod 12, whose last (current) month is (t mod 12) + 5
months = np.arange(own.shape[0])
frozen_carrier = own[np.where(months < LAGS, months, (months - LAGS) % 12 + LAGS)]
ch = channel(hist, frozen_carrier)
co2, ch4 = with_channel(gt["all_co2"], gt["all_ch4"], ch)
np.savez(out / "frozen2015.npz", label="frozen2015", all_aerosols=gt["all_aerosols"][idx], all_so2=gt["all_so2"][idx],
         all_co2=co2, all_ch4=ch4)
print(f"frozen2015: channel 2090-99, own vs frozen: BC {ch_own[-120:, 0].mean():+.2f} vs {ch[-120:, 0].mean():+.2f}, "
      f"SO2 {ch_own[-120:, 1].mean():+.2f} vs {ch[-120:, 1].mean():+.2f}")
print("wrote", out)
