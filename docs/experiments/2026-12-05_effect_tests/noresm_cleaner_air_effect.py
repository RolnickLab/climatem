"""ac1 truth: what cleaner air does in NorESM2-LM = ssp370-lowNTCF minus ssp370, global-mean surface temperature.

Three members each (r1-r3), 2015-2054, annual means. Also prints how much two members of the SAME scenario differ,
which is the size of a difference that means nothing.
Usage: python noresm_cleaner_air_effect.py <CMIP6 root with ssp370> <CMIP6 root with ssp370-lowNTCF> <out .npz>
"""

import glob
import itertools
import sys
from pathlib import Path

import numpy as np
import xarray as xr

std_root, extra_root, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
MEMBERS = ["r1i1p1f1", "r2i1p1f1", "r3i1p1f1"]


def annual_gmst(root, activity, exp, member):
    d = root / activity / "NCC" / "NorESM2-LM" / exp / member / "Amon" / "ts" / "gn"
    ds = xr.open_mfdataset(sorted(glob.glob(f"{d}/**/*.nc", recursive=True)), use_cftime=True)
    da = ds["ts"].weighted(np.cos(np.deg2rad(ds.lat))).mean(("lat", "lon")).compute()
    years = np.array([t.year for t in da.time.values])
    return np.array([da.values[years == y].mean() for y in range(2015, 2055)])


# ssp370 r1 lives in the standard root; r2 and r3 (ts only) were fetched into the extra root
base = {m: annual_gmst(std_root if m == "r1i1p1f1" else extra_root, "ScenarioMIP", "ssp370", m) for m in MEMBERS}
low = {m: annual_gmst(extra_root, "AerChemMIP", "ssp370-lowNTCF", m) for m in MEMBERS}
years = np.arange(2015, 2055)
late = (years >= 2041) & (years <= 2054)
mid = (years >= 2031) & (years <= 2040)
print("cleaner air minus standard, same member (K):")
for m in MEMBERS:
    d = low[m] - base[m]
    print(f"  {m}: 2031-40 {d[mid].mean():+.2f}   2041-54 {d[late].mean():+.2f}")
ens = np.mean([low[m] for m in MEMBERS], 0) - np.mean([base[m] for m in MEMBERS], 0)
print(f"  mean of 3 members: 2031-40 {ens[mid].mean():+.2f}   2041-54 {ens[late].mean():+.2f}")
print("all 9 pairings (any lowNTCF member minus any ssp370 member), 2041-54:")
pairs = [(low[a] - base[b])[late].mean() for a in MEMBERS for b in MEMBERS]
print("  " + " ".join(f"{p:+.2f}" for p in pairs), f"  range {min(pairs):+.2f}..{max(pairs):+.2f}")
print("two members of the same scenario, 2041-54 (pure chance):")
for name, grp in (("ssp370", base), ("lowNTCF", low)):
    print("  " + name + ": " + " ".join(f"{(grp[a] - grp[b])[late].mean():+.2f}" for a, b in itertools.combinations(MEMBERS, 2)))
np.savez(out, years=years, **{f"ssp370_{m}": base[m] for m in MEMBERS}, **{f"low_{m}": low[m] for m in MEMBERS})
print("wrote", out)
