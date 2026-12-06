"""ad2: build the "aerosols only" scenario for a rollout (rollout_bf.py --custom-scenario-npz).

NorESM2-LM ran hist-aer: the historical period with only the aerosol emissions changing and the greenhouse gases held
at their 1850 level. The model is given the same thing:
- CO2 and CH4 held at 1850 for the whole rollout (their ocean-response input is then 0 K),
- the black-carbon and SO2 maps of the historical run (hist-aer has the same emissions; it published no maps),
- start state and comparison truth from hist-aer member r1.
The rollout is 86 years long, so it covers the last 86 years of the historical period (1929-2014).

A second file is the control: identical, but the maps repeat the year 1850 for all 86 years. The difference between
the two rollouts is what the aerosol maps do in the model.

Checks before anything is written (the script stops if one fails):
1. surface temperature read straight from the ssp370 files equals what the loader cached,
2. the same remapping, seasonal-cycle removal and scaling applied to ssp370 reproduces the truth and the start state
   that a real ssp370 rollout saved.

Usage: python build_aerosol_only_scenario.py <loader cache dir> <statistics .npy> <seasonal-cycle .npy>
           <ssp370 ts dir> <hist-aer ts dir (r1)> <rollout folder of any ssp370 rollout> <out dir>
"""

import glob
import sys
from pathlib import Path

import numpy as np
import xarray as xr

from climatem.data_loader.healpix_remapping import remap_reg_to_healpix

cache, stats_file, season_file, ssp_dir, aer_dir, rollout_dir, out = (Path(a) for a in sys.argv[1:8])
FIRST_YEAR, N_MONTHS, LAGS = 1929, 1032, 5
P = "climate_model_NorESM2-LM_num_ensembles_1_"
V = "variables_ts_co2mass_ch4global_mmrbc_so2_scenarios_"
E = "_channels_last_False_seq_to_seq_True_"

stats = np.load(stats_file, allow_pickle=True).item()
season = np.load(season_file, allow_pickle=True).item()["mean"].astype(np.float64)  # (1, 1, 12, 1, 3072)


def read_ts(folder):
    files = sorted(glob.glob(f"{folder}/**/*.nc", recursive=True))
    ds = xr.open_mfdataset(files, combine="by_coords")
    return ds["ts"].values.astype(np.float64), ds["lon"].values, ds["lat"].values, ds["time"].dt.year.values


def to_model_units(ts, lon, lat):
    """(months, 96, 144) kelvin -> (months, 3072): healpix, piControl seasonal cycle removed, historical scaling."""
    hp, _, _ = remap_reg_to_healpix(ts[None, :, None], lon, lat)  # (1, months, 1, 3072)
    years = hp.shape[1] // 12
    anom = (hp.reshape(1, years, 12, 1, -1) - season).reshape(hp.shape)
    mean, std = float(np.ravel(stats["target"]["mean"])[0]), float(np.ravel(stats["target"]["std"])[0])
    return ((anom[0, :, 0] - mean) / std).astype("float32")


def windows(maps):
    """(months, 3072) -> (months - 5, 1, 6, 3072): step t holds months t..t+5."""
    return np.stack([maps[t : t + LAGS + 1] for t in range(maps.shape[0] - LAGS)])[:, None]


# ---- checks on ssp370 ----
gt = np.load(rollout_dir / "gt_all_y_ssp370.npz")
x0 = np.load(rollout_dir / "forpowerspectra_random1_batch_xs_we_start_with.npy")  # (1, 5, 1, 3072)
ts370, lon, lat, _ = read_ts(ssp_dir)
raw370 = np.load(cache / (P + V + "ssp370" + E + "test_spatial.npz"))["data"]  # (1, months, [ts, bc, so2], 96, 144)
d = np.abs(ts370 - raw370[0, :, 0]).max()
print(f"check 1: ssp370 temperature from the files vs the loader's cache, max abs difference {d:.2e} K")
if d > 1e-3:
    raise SystemExit("file reading differs from the loader")
y370 = to_model_units(ts370, lon, lat)
d_y = np.abs(y370[LAGS:] - gt["all_y"][:, 0, 0]).max()
d_x = np.abs(y370[0][None] - x0[0, :, 0]).max()
print(f"check 2: rebuilt ssp370 truth vs the rollout's own, max abs difference {d_y:.2e}; start state {d_x:.2e}")
if d_y > 1e-3 or d_x > 1e-3:
    raise SystemExit("the rebuilt truth or start state does not match the rollout's own - offsets or scaling wrong")

# ---- hist-aer truth and start state ----
ts_aer, lon_a, lat_a, years = read_ts(aer_dir)
assert np.allclose(lon_a, lon) and np.allclose(lat_a, lat)
m0 = int(np.argmax(years == FIRST_YEAR))
assert years[0] == 1850 and m0 == (FIRST_YEAR - 1850) * 12
y_aer = to_model_units(ts_aer[m0 : m0 + N_MONTHS], lon, lat)  # (1032, 3072)
all_y = y_aer[LAGS:][:, None, None]  # (1027, 1, 1, 3072): step t is month t+5, as in the ssp370 rollout
x_start = np.repeat(y_aer[0][None, None, None], LAGS, axis=1)  # (1, 5, 1, 3072): first month repeated, as rollout_bf

# ---- aerosol maps of the historical run ----
hist_file = glob.glob(str(cache / (P + "years_*" + V + "historical" + E + "train+val_spatial.npz")))
assert len(hist_file) == 1, hist_file
raw_hist = np.load(hist_file[0])["data"]  # (1, 1980, [ts, bc, so2], 96, 144), 1850-2014
assert raw_hist.shape[1] == 1980
hp, _, _ = remap_reg_to_healpix(raw_hist[:, :, 1:3], lon, lat)
m, s = (np.asarray(stats["spatial_forcing"][k], dtype=np.float64).reshape(-1) for k in ("mean", "std"))
maps = ((hp[0] - m[None, :, None]) / s[None, :, None]).astype("float32")  # (1980, 2, 3072)
maps_hist = maps[m0 : m0 + N_MONTHS]
n_steps = N_MONTHS - LAGS
first_year_windows = [windows(maps[:17, k]) for k in range(2)]  # steps 0..11 of 1850
idx = np.arange(n_steps) % 12

# ---- CO2 and CH4 at 1850: six past values at the 1850 level, then the ocean-response input (0 K) ----
g_mean, g_std = (np.asarray(stats["global_forcing"][k], dtype=np.float64).reshape(-1) for k in ("mean", "std"))
g1850 = np.load(hist_file[0].replace("_spatial.npz", "_global.npz"))["data"][0, :12, :, 0, 0].mean(0)  # co2 kg, ch4 ppb
level = (g1850 - g_mean) / g_std
print(f"1850 levels: CO2 {g1850[0]:.4e} kg -> {level[0]:+.4f}, CH4 {g1850[1]:.1f} ppb -> {level[1]:+.4f} (model units)")
assert gt["all_co2"].shape[2] == LAGS + 2


def constant_global(value):
    a = np.full((n_steps, 1, LAGS + 2, 1), value, dtype="float32")
    a[:, :, -1] = 0.0
    return a


common = dict(all_y=all_y, x_start=x_start, all_co2=constant_global(level[0]), all_ch4=constant_global(level[1]))
for key in ("all_y", "all_co2", "all_ch4", "all_aerosols", "all_so2"):
    assert common.get(key, gt[key]).shape[1:] == gt[key].shape[1:]
out.mkdir(parents=True, exist_ok=True)
np.savez(
    out / "aerosol_only_hist_maps.npz",
    label="aeronly",
    all_aerosols=windows(maps_hist[:, 0]),
    all_so2=windows(maps_hist[:, 1]),
    **common,
)
np.savez(
    out / "aerosol_only_maps1850.npz",
    label="ctrl1850",
    all_aerosols=first_year_windows[0][idx],
    all_so2=first_year_windows[1][idx],
    **common,
)
for name, k in (("BC", 0), ("SO2", 1)):
    a = maps_hist[:, k].mean(1).reshape(-1, 12).mean(1)
    b = maps[:12, k].mean()
    print(f"{name} global mean, model units: 1850 {b:+.2f}; 1929-48 {a[:20].mean():+.2f}; 1995-2014 {a[-20:].mean():+.2f}")
kelvin = y_aer.mean(1).reshape(-1, 12).mean(1) * float(np.ravel(stats["target"]["std"])[0])
kelvin += float(np.ravel(stats["target"]["mean"])[0])
print(f"hist-aer r1 global mean (unweighted healpix), K: 1929-48 {kelvin[:20].mean():+.2f}; 1995-2014 {kelvin[-20:].mean():+.2f}")
print(f"wrote {out}/aerosol_only_hist_maps.npz and aerosol_only_maps1850.npz ({n_steps} steps from Jan {FIRST_YEAR})")
