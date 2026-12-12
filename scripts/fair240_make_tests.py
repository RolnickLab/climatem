"""FaIR test paths for the 240-month global step, made the same way as Julien's training set.

Same FaIR set-up as Julien's generate_fair_data.py (concentration-driven CO2, CH4, N2O; 2000-2100 monthly; temperature
starts at 0 with the gases already at the first value of their path; parameter sets from his
calibrated_constrained_parameters.csv), but run with ALL parameter sets, so the mean over them is the reference.

Paths (CH4 and N2O stay at their pre-industrial level unless noted):
    abrupt-4xCO2   CO2 at 4 x 278.3 = 1113.2 ppm from the first month on
    abrupt-2xCO2   CO2 at 556.6 ppm from the first month on
    1pctCO2        CO2 grows by 1 % per year from 278.3 ppm (reaches 2.7x after 100 years)
    pulse-4xCO2    CO2 at 278.3 ppm, jumps to 1113.2 ppm in year 20, back to 278.3 ppm in year 60
    abrupt-CH4-800 CO2 stays at 278.3 ppm, CH4 at 800 ppb (the top of Julien's CH4 range) from the first month on
    check-path3    Julien's CO2 path 3 (flat at 1015.7 ppm) with the mean CH4 and N2O path of his set: must reproduce
                   the mean of his 8815 series for that path (checks that this script runs FaIR as he did)

The parameter file is another user's data: run with `python -I`, pass paths as arguments.

Usage:
    python -I scripts/fair240_make_tests.py --params <folder>/calibrated_constrained_parameters.csv \
        --subset $SCRATCH/data/fair_julien_240/subset.npz --out $SCRATCH/data/fair_julien_240/tests.npz
"""

import argparse

import numpy as np
import pandas as pd
from fair import FAIR
from fair.interface import initialise
from fair.io import read_properties

SPECIES = ["CO2", "CH4", "N2O"]


def run_fair(paths, params_csv, configs):
    """paths: {name: (3, 1201) array}. Returns {name: (1201, n_configs) surface temperature} and the stochastic flag."""
    _, all_props = read_properties()
    properties = {s: {**all_props[s], "input_mode": "concentration"} for s in SPECIES}
    names = list(paths)
    f = FAIR()
    f.define_time(2000, 2100, 1 / 12)
    f.define_scenarios(names)
    f.define_configs(configs)
    f.define_species(SPECIES, properties)
    f.allocate()
    f.fill_species_configs()
    f.override_defaults(params_csv)
    initialise(f.concentration, f.species_configs["baseline_concentration"])
    initialise(f.forcing, 0)
    initialise(f.temperature, 0)
    initialise(f.cumulative_emissions, 0)
    initialise(f.airborne_emissions, 0)
    for name in names:
        for s, values in zip(SPECIES, paths[name]):
            f.concentration.loc[dict(scenario=name, specie=s)] = np.asarray(values, dtype=float)[:, None]
    f.run(progress=False)
    stochastic = bool(np.asarray(f.climate_configs["stochastic_run"]).any())
    return {name: np.asarray(f.temperature.sel(scenario=name, layer=0)) for name in names}, stochastic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--subset", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sub = np.load(args.subset)
    co2_0, ch4_0, n2o_0 = (float(v) for v in sub["baseline"])
    n_time = sub["co2_paths"].shape[1]
    years = np.arange(n_time) / 12.0
    flat = np.ones(n_time)
    pulse = np.where((years >= 20) & (years < 60), 4.0, 1.0) * co2_0
    paths = {
        "abrupt-4xCO2": np.stack([4 * co2_0 * flat, ch4_0 * flat, n2o_0 * flat]),
        "abrupt-2xCO2": np.stack([2 * co2_0 * flat, ch4_0 * flat, n2o_0 * flat]),
        "1pctCO2": np.stack([co2_0 * 1.01**years, ch4_0 * flat, n2o_0 * flat]),
        "pulse-4xCO2": np.stack([pulse, ch4_0 * flat, n2o_0 * flat]),
        "abrupt-CH4-800": np.stack([co2_0 * flat, 800.0 * flat, n2o_0 * flat]),
        "check-path3": np.stack([sub["co2_paths"][3], sub["ch4_paths"].mean(0), sub["n2o_paths"].mean(0)]),
    }
    configs = pd.read_csv(args.params, index_col=0).index.tolist()
    temps, stochastic = run_fair(paths, args.params, configs)
    print(f"{len(configs)} parameter sets; stochastic_run = {stochastic}")

    out = {"names": np.array(list(paths)), "stochastic": np.array(stochastic)}
    for name, gases in paths.items():
        t = temps[name]  # (1201, n_configs)
        out[f"{name}|gases"] = gases.astype(np.float32)
        out[f"{name}|temps"] = t.astype(np.float32)
        yearly = t[1:].reshape(100, 12, -1).mean(1)  # (100, n_configs)
        m = yearly.mean(1)
        print(f"{name:13s} mean over the parameter sets: year 1 {m[0]:.2f}, years 1-10 {m[:10].mean():.2f}, years 41-50 "
              f"{m[40:50].mean():.2f}, years 91-100 {m[90:].mean():.2f} K; spread (16-84 %) in years 91-100 "
              f"{np.percentile(yearly[90:].mean(0), 16):.2f} to {np.percentile(yearly[90:].mean(0), 84):.2f} K")
    check = temps["check-path3"].mean(1)
    ref = sub["truth_mean"][3]
    print(f"check-path3 against the mean of Julien's 8815 series: largest difference {np.abs(check - ref).max():.3f} K, "
          f"at the end {check[-1]:.3f} against {ref[-1]:.3f} K")
    np.savez(args.out, **out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
