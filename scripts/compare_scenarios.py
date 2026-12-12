"""
Compare CMIP scenario forcing trajectories produced by SAVAR.

For each selected scenario, instantiate a minimal SAVAR with the scenario's
expanded forcing_dict and call its actual `create_co2_forcing` /
`create_aerosol_forcing` methods to obtain the deterministic forcing fields
used during data generation. Plot the spatially-averaged CO2 latent trajectory
and total aerosol amplitude over time, side by side.

Run via SLURM (see scripts/run_compare_scenarios.sh) or directly:

    python scripts/compare_scenarios.py \
        --scenarios piControl ssp119 ssp585 \
        --time-len 10000 \
        --amplitude-scale 3.5 \
        --out compare_scenarios.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from climatem.synthetic_data.cmip_presets import expand_scenario_preset
from climatem.synthetic_data.savar import SAVAR


def _build_minimal_savar(forcing_dict: dict, time_length: int, transient: int = 200, n_aerosol_latents: int = 4) -> SAVAR:
    """Construct a SAVAR with the minimum scaffolding required to exercise the
    `create_co2_forcing` and `create_aerosol_forcing` methods."""
    n_climate_modes = 4
    spatial_resolution = 400
    mode_weights = np.eye(n_climate_modes, spatial_resolution).astype(np.float32)
    # tau_max is computed from links_coeffs, so each mode needs at least one self-link.
    links_coeffs = {j: [((j, -1), 0.5)] for j in range(n_climate_modes)}
    forcing_indices = {
        "n_total": n_climate_modes + 1 + n_aerosol_latents,
        "co2": [n_climate_modes],
        "aerosol": [n_climate_modes + 1 + i for i in range(n_aerosol_latents)],
    }
    forcing_dict = dict(forcing_dict)
    forcing_dict.setdefault("w_f", mode_weights)
    forcing_dict["time_len"] = time_length

    return SAVAR(
        links_coeffs=links_coeffs,
        time_length=time_length,
        mode_weights=mode_weights,
        transient=transient,
        forcing_dict=forcing_dict,
        forcing_indices=forcing_indices,
    )


def _years_axis(time_length: int, transient: int, start_year: float = 1850.0, end_year: float = 2100.0) -> np.ndarray:
    """Return a year axis for the post-transient window mapped to [start_year, end_year]."""
    return np.linspace(start_year, end_year, time_length + transient)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", default=["piControl", "ssp119", "ssp585"])
    parser.add_argument("--time-len", type=int, default=10_000)
    parser.add_argument("--transient", type=int, default=200)
    parser.add_argument("--amplitude-scale", type=float, default=3.5)
    parser.add_argument("--n-aerosol-latents", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("compare_scenarios.png"))
    args = parser.parse_args()

    fig, (ax_co2, ax_aer) = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
    years = _years_axis(args.time_len, args.transient)

    for scenario in args.scenarios:
        expanded = expand_scenario_preset(
            scenario,
            time_len=args.time_len,
            amplitude_scale=args.amplitude_scale,
        )
        savar = _build_minimal_savar(
            expanded,
            time_length=args.time_len,
            transient=args.transient,
            n_aerosol_latents=args.n_aerosol_latents,
        )
        co2_field = savar.create_co2_forcing()  # (spatial, time + transient)
        aer_field = savar.create_aerosol_forcing()

        co2_traj = co2_field.mean(axis=0)
        aer_traj = np.abs(aer_field).mean(axis=0)

        ax_co2.plot(years, co2_traj, label=scenario, linewidth=2)
        ax_aer.plot(years, aer_traj, label=scenario, linewidth=2)
        print(
            f"{scenario}: CO2 final={co2_traj[-1]:.3f}, peak={co2_traj.max():.3f}; "
            f"aerosol peak={aer_traj.max():.3f}"
        )

    ax_co2.set_title(f"CO2 forcing (amplitude_scale={args.amplitude_scale})")
    ax_co2.set_xlabel("year")
    ax_co2.set_ylabel("CO2 forcing (normalized)")
    ax_co2.axvline(2014, color="grey", linestyle=":", alpha=0.6, label="2014 (historical end)")
    ax_co2.legend()
    ax_co2.grid(alpha=0.3)

    ax_aer.set_title("Aerosol forcing (mean |amplitude|)")
    ax_aer.set_xlabel("year")
    ax_aer.set_ylabel("aerosol amplitude")
    ax_aer.axvline(2014, color="grey", linestyle=":", alpha=0.6)
    ax_aer.legend()
    ax_aer.grid(alpha=0.3)

    fig.suptitle(f"CMIP scenario forcing comparison (time_len={args.time_len})")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Saved comparison plot to {args.out.resolve()}")


if __name__ == "__main__":
    main()
