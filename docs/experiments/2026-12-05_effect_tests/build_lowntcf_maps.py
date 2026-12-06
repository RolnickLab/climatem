"""ac1: aerosol-map windows of ssp370-lowNTCF in the layout the rollout reads (--spatial-forcings-npz).

The ssp370 rollout has 1027 steps; step t holds the maps of months t..t+5 counted from Jan 2015. ssp370-lowNTCF
exists for 2015-2054 (480 months). The output takes the lowNTCF maps for those 480 months and the maps of ssp370
itself afterwards, so only the years 2015-2054 of the swapped rollout are meaningful.

The same remapping and scaling is first applied to the cached ssp370 maps and compared with what an ssp370 rollout
saved (gt_all_y_ssp370.npz); the script stops if they differ.

Usage: python build_lowntcf_maps.py <loader cache dir> <statistics .npy> <a ts .nc file (for lon/lat)>
           <gt_all_y_ssp370.npz of any ssp370 rollout> <out .npz>
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

from climatem.data_loader.healpix_remapping import remap_reg_to_healpix

cache, stats_file, nc_file, gt_file, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
P = "climate_model_NorESM2-LM_num_ensembles_1_variables_ts_co2mass_ch4global_mmrbc_so2_scenarios_"
E = "_channels_last_False_seq_to_seq_True_"
stats = np.load(stats_file, allow_pickle=True).item()["spatial_forcing"]
mean, std = np.asarray(stats["mean"], dtype=np.float64), np.asarray(stats["std"], dtype=np.float64)
print("statistics shapes", mean.shape, std.shape)
ds = xr.open_dataset(nc_file)
lon, lat = ds["lon"].values, ds["lat"].values


def normalised_maps(fname):
    raw = np.load(cache / fname)["data"]  # (1, months, [ts, mmrbc, so2], 96, 144)
    hp, _, _ = remap_reg_to_healpix(raw[:, :, 1:3], lon, lat)  # (1, months, 2, 3072)
    m, s = mean.reshape(-1), std.reshape(-1)
    return ((hp[0] - m[None, :, None]) / s[None, :, None]).astype("float32")  # (months, 2, 3072)


def windows(maps, k):
    """(months, 3072) -> (months - 5, 1, 6, 3072): step t holds months t..t+5."""
    n = maps.shape[0] - 5
    return np.stack([maps[t : t + 6, k] for t in range(n)])[:, None]


gt = np.load(gt_file)
own = normalised_maps(P + "ssp370" + E + "test_spatial.npz")
for key, k in (("all_aerosols", 0), ("all_so2", 1)):
    diff = np.abs(windows(own, k) - gt[key]).max()
    print(f"check {key}: rebuilt ssp370 windows vs rollout's own, max abs difference {diff:.2e} "
          f"(values span {gt[key].min():.2f}..{gt[key].max():.2f})")
    if diff > 1e-3:
        raise SystemExit("rebuilt ssp370 maps do not match the rollout's own maps - layout or scaling is wrong")

low = normalised_maps(P + "ssp370-lowNTCF" + E + "train+val_spatial.npz")
n_low = low.shape[0]
mixed = own.copy()
mixed[:n_low] = low
res = {k: gt[k] for k in gt.files}
res["all_aerosols"], res["all_so2"] = windows(mixed, 0), windows(mixed, 1)
np.savez(out, **res)
print(f"wrote {out}: lowNTCF maps for months 0-{n_low - 1} (2015-{2015 + n_low // 12 - 1}), ssp370 maps after")
for name, k in (("BC", 0), ("SO2", 1)):
    a, b = own[:n_low, k].mean(1).reshape(-1, 12).mean(1), low[:, k].mean(1).reshape(-1, 12).mean(1)
    print(f"{name} global mean, ssp370 vs lowNTCF: 2015-24 {a[:10].mean():+.2f} vs {b[:10].mean():+.2f}; "
          f"2041-54 {a[26:40].mean():+.2f} vs {b[26:40].mean():+.2f}")
