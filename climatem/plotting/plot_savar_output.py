"""Visualization suite for SAVAR synthetic data: plots modes, causal graphs, time series, forcing trajectories, and evaluation metrics."""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy import signal

from climatem.plotting.plot_model_output import Plotter
from climatem.utils import get_logger

# Optional tigramite import for transfer entropy
try:
    from tigramite import data_processing as pp
    from tigramite import plotting as tp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    TIGRAMITE_AVAILABLE = True
except ImportError:
    TIGRAMITE_AVAILABLE = False

logger = get_logger(__name__)


# --- Shared alignment utility (used by v2 plot methods) --------------------
# Kept as a module-level helper so it can also be reused/consolidated with the
# three inline copies at lines ~721, ~1239, ~1479 in a later refactor. New v2
# plots MUST call this rather than re-inline the pattern.
def hungarian_align_modes(gt_modes_2d: np.ndarray, inf_modes_2d: np.ndarray, min_cos_threshold: float = 0.3):
    """
    Spatial-cosine Hungarian alignment between GT and inferred spatial modes.

    Args
    ----
    gt_modes_2d : ndarray of shape (n_gt, H, W) or (n_gt, spatial)
        Ground-truth spatial templates.
    inf_modes_2d : ndarray of shape (n_inf, H, W) or (n_inf, spatial)
        Inferred spatial templates.
    min_cos_threshold : float
        Minimum |cos| for the *worst* matched pair before we declare the whole
        alignment reliable. Matches the 0.3 threshold used across the file.

    Returns
    -------
    permutation : ndarray of shape (n_gt,)
        `inf` index assigned to each `gt` row. Only valid when ``alignment_ok``.
    signs : ndarray of shape (n_gt,)
        +1/-1 sign to apply to the aligned inf mode (identifiability sign flip).
    match_cos : ndarray of shape (n_gt,)
        Signed cosine of each matched pair.
    alignment_ok : bool
        True iff min |match_cos| >= min_cos_threshold.
    """
    from scipy.optimize import linear_sum_assignment

    n_gt = gt_modes_2d.shape[0]
    n_inf = inf_modes_2d.shape[0]
    gt_flat = gt_modes_2d.reshape(n_gt, -1)
    inf_flat = inf_modes_2d.reshape(n_inf, -1)
    gt_norm = np.linalg.norm(gt_flat, axis=1, keepdims=True) + 1e-12
    inf_norm = np.linalg.norm(inf_flat, axis=1, keepdims=True) + 1e-12
    cos = (gt_flat / gt_norm) @ (inf_flat / inf_norm).T  # (n_gt, n_inf)
    row_ind, col_ind = linear_sum_assignment(-np.abs(cos))
    match_cos = np.array([cos[r, c] for r, c in zip(row_ind, col_ind)])
    permutation = np.empty(n_gt, dtype=int)
    signs = np.ones(n_gt)
    for r, c in zip(row_ind, col_ind):
        permutation[r] = c
        signs[r] = 1.0 if cos[r, c] >= 0 else -1.0
    alignment_ok = float(np.abs(match_cos).min()) >= min_cos_threshold if match_cos.size else False
    return permutation, signs, match_cos, alignment_ok


class SavarPlotter(Plotter):
    """
    Specialized plotter for SAVAR synthetic data experiments.

    Inherits from the base Plotter class and adds SAVAR-specific visualization methods including feature map plotting,
    adjacency matrix alignment, and forcing diagnostics.
    """

    def __init__(self):
        """
        Initialize SavarPlotter, inheriting MCC/assignment tracking from Plotter.

        No additional state is stored; SAVAR-specific context is loaded lazily via prepare_savar_context.
        """
        super().__init__()
        logger.info("Initialized SavarPlotter for synthetic data visualization")

    def prepare_savar_context(self, learner):  # noqa: C901
        """Load the SAVAR ground-truth artifacts needed for plotting."""
        if not learner.plot_params.savar:
            return None

        savar_folder = learner.data_params.data_dir
        savar_params = learner.savar_params
        if savar_params.scenario:
            savar_fname = (
                f"m_{savar_params.n_per_col**2}_tl_{savar_params.time_len}_dif_{savar_params.difficulty}"
                f"_ns_{savar_params.noise_val}_ses_{savar_params.seasonality}_ol_{savar_params.overlap}"
                f"_lin_{savar_params.linearity}_pds_{savar_params.poly_degrees}"
                f"_scn_{savar_params.scenario}_sas_{savar_params.scenario_amplitude_scale}"
            )
        else:
            savar_fname = (
                f"m_{savar_params.n_per_col**2}_tl_{savar_params.time_len}_ifd_{savar_params.is_forced}_dif_{savar_params.difficulty}_ns_"
                f"{savar_params.noise_val}_ses_{savar_params.seasonality}_ol_{savar_params.overlap}_f1_{savar_params.f_1}_f2_{savar_params.f_2}"
                f"_ft1_{savar_params.f_time_1}_ft2_{savar_params.f_time_2}_rmp_{savar_params.ramp_type}_lin_{savar_params.linearity}"
                f"_pds_{savar_params.poly_degrees}_asp_{savar_params.aerosol_scale}_asc_{savar_params.aerosol_spatial_contrast}"
                f"_art_{savar_params.aerosol_ramp_up_time}_apt_{savar_params.aerosol_peak_time}_adt_{savar_params.aerosol_decline_time}"
            )

        if getattr(savar_params, "enable_precip", False):
            savar_fname = savar_fname + "_precip"
        # v2 cache-key suffixes — MUST stay in sync with savar_dataset.py's savar_name
        # construction, otherwise the plotter loads from a different dir than the
        # dataset lives in. Symptom: v2 plot methods silently skip because their
        # gt_temp_* / gt_slow_* attrs come back None.
        if getattr(savar_params, "enable_temp", False):
            n_temp = getattr(savar_params, "n_temp_latents", 3)
            savar_fname = savar_fname + f"_temp{n_temp}"
        if getattr(savar_params, "enable_slow_dynamics", False):
            slow_tau = getattr(savar_params, "slow_drift_correlation_time", 2000)
            savar_fname = savar_fname + f"_slow{slow_tau}"
        # Authoritative fallback: use the dataset's own dir path when available —
        # avoids drift between this reconstruction and savar_dataset.py.
        savar_ds = getattr(getattr(learner, "datamodule", None), "savar", None)
        if savar_ds is not None and hasattr(savar_ds, "savar_dataset_dir"):
            savar_dataset_dir = Path(savar_ds.savar_dataset_dir)
        else:
            savar_dataset_dir = Path(savar_folder) / savar_fname

        # --- Load core SAVAR data ---
        modes_gt = np.load(savar_dataset_dir / "modes.npy")
        savar_data = np.load(savar_dataset_dir / "savar.npy")  # (spatial, time)
        learner.savar_data_full = savar_data
        learner.savar_modes_gt = modes_gt

        # --- Initialize GT holders ---
        learner.co2_gt_spatial = None
        learner.aerosol_gt_spatial = None
        learner.aerosol_gt_templates = None  # List of separate spatial templates (one per aerosol latent)
        learner.forcing_indices = None

        co2_forcing = None
        aerosol_forcing = None

        # --- Load forcing ground truth ---
        if savar_params.is_forced:
            co2_path = savar_dataset_dir / "co2_forcing.npy"
            aerosol_path = savar_dataset_dir / "aerosol_forcing.npy"
            aerosol_templates_path = savar_dataset_dir / "aerosol_spatial_templates.npy"

            if co2_path.exists():
                co2_forcing = np.load(co2_path)
                learner.co2_gt_spatial = co2_forcing.mean(axis=1).reshape(learner.lat, learner.lon)
                learner.co2_forcing_full = co2_forcing  # (spatial, time)

            if aerosol_path.exists():
                aerosol_forcing = np.load(aerosol_path)
                learner.aerosol_gt_spatial = aerosol_forcing.mean(axis=1).reshape(learner.lat, learner.lon)
                learner.aerosol_forcing_full = aerosol_forcing  # (spatial, time)

            # Load separate aerosol spatial templates (one per aerosol latent)
            if aerosol_templates_path.exists():
                templates = np.load(aerosol_templates_path)  # Shape: (n_aerosol, spatial_resolution)
                n_aerosol = savar_params.n_aerosol_latents
                # Only load as many templates as there are aerosol latents
                n_to_load = min(n_aerosol, templates.shape[0])
                learner.aerosol_gt_templates = [
                    templates[i].reshape(learner.lat, learner.lon) for i in range(n_to_load)
                ]
                logger.info(
                    f"Loaded {len(learner.aerosol_gt_templates)} aerosol spatial templates "
                    f"(n_aerosol_latents={n_aerosol}, file has {templates.shape[0]} templates)"
                )

            if hasattr(learner, "datamodule"):
                if hasattr(learner.datamodule, "forcing_indices") and learner.datamodule.forcing_indices is not None:
                    learner.forcing_indices = learner.datamodule.forcing_indices
                elif hasattr(learner.datamodule, "savar") and hasattr(learner.datamodule.savar, "forcing_indices"):
                    learner.forcing_indices = learner.datamodule.savar.forcing_indices

        # --- Diagnostic plots (run once, first time context is prepared) ---
        if (
            not getattr(learner, "_savar_gt_plots_done", False)
            and hasattr(learner, "datamodule")
            and hasattr(learner.datamodule, "savar")
            and learner.datamodule.savar is not None
        ):
            savar = learner.datamodule.savar

            # Signal-noise range plots
            # Get deterministic data from SAVAR object (generated without noise)
            deterministic_component = getattr(savar, "deterministic_data_field", None)
            logger.info(f"SAVAR data shape: {savar_data.shape}")
            logger.info(f"Deterministic component: {deterministic_component is not None}")

            if deterministic_component is not None:
                logger.info(f"Deterministic component shape: {deterministic_component.shape}")
                logger.info(
                    f"Deterministic min/max: {deterministic_component.min():.4f} / {deterministic_component.max():.4f}"
                )

                # Compute noise as (full_data - deterministic_data)
                if deterministic_component.shape == savar_data.shape:
                    noise_component = savar_data - deterministic_component
                    logger.info(
                        f"✓ Computed noise component from (data - deterministic), shape: {noise_component.shape}"
                    )
                    logger.info(f"Noise min/max: {noise_component.min():.4f} / {noise_component.max():.4f}")
                else:
                    logger.warning(
                        f"Shape mismatch: savar_data {savar_data.shape} vs deterministic {deterministic_component.shape}. "
                        "Cannot compute noise component."
                    )
                    noise_component = None
            else:
                logger.warning(
                    "deterministic_data_field not found in SAVAR object - cannot compute noise decomposition"
                )
                noise_component = None

            # Get linearity information
            linearity = getattr(savar, "linearity", "linear")
            poly_degrees = getattr(savar, "poly_degrees", None)

            self.plot_savar_signal_noise_decomposition(
                savar_data=savar_data,
                deterministic_component=deterministic_component,
                noise_component=noise_component,
                path=savar_dataset_dir,
                linearity=linearity,
                poly_degrees=poly_degrees,
            )

            # Forcing diagnostics
            if savar_params.is_forced:
                # Comprehensive forcing diagnostics
                self.plot_forcing_diagnostics(
                    savar_data=savar_data,
                    co2_forcing=co2_forcing,
                    aerosol_forcing=aerosol_forcing,
                    gt_co2_latent=getattr(savar, "co2_latent_trajectory", None),
                    gt_aerosol_latent=getattr(savar, "aerosol_latent_trajectory", None),
                    lat=learner.lat,
                    lon=learner.lon,
                    path=savar_dataset_dir,
                )

                # Simple forcing diagnostic plots
                if co2_forcing is not None:
                    self.plot_forcing_diagnostic(co2_forcing, "CO2", savar_dataset_dir, learner.lat, learner.lon)
                if aerosol_forcing is not None:
                    self.plot_forcing_diagnostic(
                        aerosol_forcing, "Aerosol", savar_dataset_dir, learner.lat, learner.lon
                    )

                if hasattr(savar, "aerosol_latent_trajectory") and savar.aerosol_latent_trajectory is not None:
                    self.plot_aerosol_latent_trajectories(
                        savar.aerosol_latent_trajectory,
                        savar_dataset_dir,
                    )

            learner._savar_gt_plots_done = True

        # --- Multivar SAVAR v2: attach Temp + Gamma-shape + slow-dynamics artefacts.
        # Every field defaults to None; downstream plot functions treat None as
        # "artefact not available, skip cleanly". Only loaded when the files exist
        # (they only exist when enable_temp / enable_slow_dynamics were on at gen).
        v2_artefacts = {
            "gt_temp_field": "temp.npy",
            "gt_temp_modes": "temp_mode_weights.npy",
            "gt_temp_latent": "temp_latent_trajectory.npy",
            "gt_w_k": "gamma_shape_projector.npy",
            "gt_slow_drift": "slow_drift_latent.npy",
            "gt_slow_variance_env": "slow_variance_env.npy",
        }
        for attr, fname in v2_artefacts.items():
            fpath = savar_dataset_dir / fname
            if fpath.exists():
                setattr(learner, attr, np.load(fpath))
                logger.info("[v2 plots] loaded %s → learner.%s shape=%s", fname, attr, getattr(learner, attr).shape)
            else:
                setattr(learner, attr, None)
        # temp_link_coeffs is a pickled dict — special-case it.
        t_links_path = savar_dataset_dir / "temp_link_coeffs.npy"
        if t_links_path.exists():
            learner.gt_temp_link_coeffs = np.load(t_links_path, allow_pickle=True).item()
            logger.info(
                "[v2 plots] loaded temp_link_coeffs → learner.gt_temp_link_coeffs keys=%s",
                list(learner.gt_temp_link_coeffs.keys()),
            )
        else:
            learner.gt_temp_link_coeffs = None

        return modes_gt

    def plot_forcing_diagnostic(self, forcing_data, forcing_name, path, lat, lon):
        """
        Create comprehensive forcing diagnostic plots.

        Args:
            forcing_data: Forcing field of shape (spatial_resolution, time)
            forcing_name: Name of forcing (e.g., "CO2", "Aerosol")
            path: Save path (SAVAR data directory)
            lat: Latitude dimension
            lon: Longitude dimension
        """
        if forcing_data is None:
            return

        forcing_np = forcing_data  # Shape: (spatial_resolution, time)
        spatial_len = forcing_np.shape[0]
        time_len = forcing_np.shape[1]

        # Use consistent color for each forcing type
        color = "tab:red" if forcing_name == "CO2" else "tab:blue"

        logger.info(f"Creating comprehensive {forcing_name} forcing diagnostics")

        # 1. Spatial pattern plot (average over time)
        spatial_pattern_avg = forcing_np.mean(axis=1)  # Average over time

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(np.arange(spatial_len), spatial_pattern_avg, color=color, linewidth=2)
        ax.set_title(f"{forcing_name} Forcing: Spatial Pattern (Time-Averaged)")
        ax.set_xlabel("Grid point")
        ax.set_ylabel("Relative intensity")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        filename = f"{forcing_name.lower()}_spatial_pattern.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename}")

        # 2. Heatmap over space and time
        fig, ax = plt.subplots(figsize=(12, 8))
        im = ax.imshow(forcing_np, aspect="auto", interpolation="nearest", cmap="RdBu_r")
        ax.set_title(f"{forcing_name} Forcing Over Space and Time")
        ax.set_xlabel("Time step")
        ax.set_ylabel("Grid point")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Forcing magnitude")
        fig.tight_layout()
        filename = f"{forcing_name.lower()}_heatmap.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename}")

        # 3. Timeline with immediate and cumulative forcing
        time_axis = np.arange(time_len)
        mean_intensity = forcing_np.mean(axis=0)  # Spatial average at each timestep
        cumulative_intensity = np.cumsum(mean_intensity)

        fig, ax1 = plt.subplots(figsize=(12, 6))
        (line_immediate,) = ax1.plot(
            time_axis, mean_intensity, color=color, linewidth=2, label=f"Immediate {forcing_name}"
        )
        ax1.set_xlabel("Time step")
        ax1.set_ylabel("Average intensity", color=color)
        ax1.tick_params(axis="y", labelcolor=color)
        ax1.grid(alpha=0.3)

        ax2 = ax1.twinx()
        (line_cumulative,) = ax2.plot(
            time_axis, cumulative_intensity, color="tab:orange", linewidth=2, label=f"Cumulative {forcing_name}"
        )
        ax2.set_ylabel("Cumulative intensity", color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")

        ax1.set_title(f"{forcing_name} Forcing Timeline")
        ax1.legend(handles=[line_immediate, line_cumulative], loc="upper left")
        fig.tight_layout()
        filename = f"{forcing_name.lower()}_timeline.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename}")

        # 4. Spatial pattern at peak forcing (2D grid view)
        forcing_reshaped = forcing_np.T.reshape((time_len, lat, lon))  # (time, lat, lon)

        # Find peak time
        peak_idx = np.argmax(np.abs(mean_intensity))

        # Use the global forcing range so a spatially-uniform field renders as a saturated
        # color, not auto-scaled to numerical-noise differences.
        vmax = float(np.max(np.abs(forcing_np)))
        if vmax <= 0:
            vmax = 1.0
        vmin = -vmax

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(forcing_reshaped[peak_idx], cmap="RdBu_r", aspect="auto", origin="upper", vmin=vmin, vmax=vmax)
        ax.set_title(f"{forcing_name} Forcing: Spatial Pattern at Peak (t={peak_idx})")
        ax.set_xlabel("Longitude index")
        ax.set_ylabel("Latitude index")
        plt.colorbar(im, ax=ax, label=f"{forcing_name} magnitude")
        fig.tight_layout()
        filename = f"{forcing_name.lower()}_peak_spatial.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename}")

        logger.info(f"Completed comprehensive {forcing_name} forcing diagnostics")

    def plot_aerosol_latent_trajectories(self, aerosol_latent_traj, path, n_aerosol_latents=None):
        """
        Plot individual aerosol latent trajectories to verify they have distinct temporal patterns.

        Args:
            aerosol_latent_traj: Aerosol latent trajectories of shape (n_latents, time)
            path: Save path
            n_aerosol_latents: Number of aerosol latents (if None, inferred from data shape)
        """
        if aerosol_latent_traj is None:
            return

        n_latents = aerosol_latent_traj.shape[0]
        if n_aerosol_latents is None:
            n_aerosol_latents = n_latents
        time_len = aerosol_latent_traj.shape[1]
        time_axis = np.arange(time_len)

        # Plot 1: All latent trajectories on same axes
        fig, ax = plt.subplots(figsize=(14, 6))
        colors = plt.cm.viridis(np.linspace(0, 1, n_latents))
        for i in range(n_latents):
            ax.plot(
                time_axis,
                aerosol_latent_traj[i],
                color=colors[i],
                linewidth=1.5,
                label=f"Aerosol Latent {i}",
                alpha=0.8,
            )
        ax.set_title("Aerosol Latent Trajectories (Should Show Distinct Temporal Patterns)")
        ax.set_xlabel("Time step")
        ax.set_ylabel("Latent value")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(path / "aerosol_latent_trajectories.png", dpi=150)
        plt.close(fig)
        logger.info("Saved aerosol_latent_trajectories.png")

        # Plot 2: Separate subplots for each latent
        fig, axes = plt.subplots(n_latents, 1, figsize=(14, 3 * n_latents), sharex=True)
        if n_latents == 1:
            axes = [axes]
        for i, ax in enumerate(axes):
            ax.plot(time_axis, aerosol_latent_traj[i], color=colors[i], linewidth=1.5)
            ax.set_ylabel(f"Latent {i}")
            ax.grid(alpha=0.3)
            # Add peak marker
            peak_idx = np.argmin(aerosol_latent_traj[i])  # Aerosol is negative
            ax.axvline(x=peak_idx, color="red", linestyle="--", alpha=0.5, label=f"Peak at t={peak_idx}")
            ax.legend(loc="upper right")
        axes[-1].set_xlabel("Time step")
        fig.suptitle("Individual Aerosol Latent Trajectories with Peak Markers", fontsize=12)
        fig.tight_layout()
        fig.savefig(path / "aerosol_latent_trajectories_separate.png", dpi=150)
        plt.close(fig)
        logger.info("Saved aerosol_latent_trajectories_separate.png")

        # Plot 3: Correlation matrix
        corr_matrix = np.corrcoef(aerosol_latent_traj)
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title("Aerosol Latent Correlation Matrix\n(Target: Off-diagonal < 0.5)")
        ax.set_xticks(np.arange(n_latents))
        ax.set_yticks(np.arange(n_latents))
        ax.set_xticklabels([f"L{i}" for i in range(n_latents)])
        ax.set_yticklabels([f"L{i}" for i in range(n_latents)])
        # Add correlation values as text
        for i in range(n_latents):
            for j in range(n_latents):
                text_color = "white" if abs(corr_matrix[i, j]) > 0.5 else "black"
                ax.text(j, i, f"{corr_matrix[i, j]:.2f}", ha="center", va="center", color=text_color, fontsize=10)
        fig.colorbar(im, ax=ax, label="Correlation")
        fig.tight_layout()
        fig.savefig(path / "aerosol_latent_correlation_matrix.png", dpi=150)
        plt.close(fig)
        logger.info("Saved aerosol_latent_correlation_matrix.png")

        # Print correlation summary
        off_diag_corrs = []
        for i in range(n_latents):
            for j in range(i + 1, n_latents):
                off_diag_corrs.append(abs(corr_matrix[i, j]))
        avg_corr = np.mean(off_diag_corrs) if off_diag_corrs else 0
        max_corr = np.max(off_diag_corrs) if off_diag_corrs else 0
        logger.info(f"Aerosol latent correlations: avg={avg_corr:.4f}, max={max_corr:.4f}")
        logger.info(f"Aerosol latent correlations: avg={avg_corr:.4f}, max={max_corr:.4f} (target: < 0.5)")

    def _prediction_panel_title(self, learner, y_true_current, y_hat, n_vars, var_idx, vname):
        """
        Title for the prediction panel, carrying batch skill AND the ceiling.

        Without the ceiling the panel is easy to misread: an optimal forecast on partly
        predictable data shrinks too (amplitude ratio ~ sqrt(R2)), so at SLP's ~0.31 the BEST
        possible prediction is itself a washed-out copy of the truth and looks like failure.
        Never raises — a diagnostic annotation must not be able to break training.
        """
        base = "Prediction (t)\n[history -> transition -> decode]"
        try:
            t = np.nan_to_num(np.asarray(y_true_current)).reshape(np.asarray(y_true_current).shape[0], n_vars, -1)
            p = np.nan_to_num(np.asarray(y_hat)).reshape(np.asarray(y_hat).shape[0], n_vars, -1)
            t, p = t[:, var_idx], p[:, var_idx]
            sst = float(np.sum((t - t.mean()) ** 2))
            r2 = 1.0 - float(np.sum((p - t) ** 2)) / sst if sst > 0 else float("nan")
            amp = float(p.std() / t.std()) if t.std() > 0 else float("nan")
            ref = None
            if learner is not None:
                ref = (self._oracle_one_step_ceiling(learner, int(getattr(learner, "tau", 1) or 1)) or {}).get(vname)
            if ref is not None:
                return base + (f"\nR$^2$ {r2:.2f} (best {ref['r2']:.2f})  amp {amp:.2f} (best {ref['amp_ratio']:.2f})")
            return base + f"\nR$^2$ {r2:.2f}  amp {amp:.2f}"
        except Exception as exc:  # pragma: no cover - annotation must never break plotting
            logger.warning("[predictions] skill annotation failed: %s", exc)
            return base

    def plot_compare_predictions_savar(
        self,
        x_past: np.ndarray,
        y_true: np.ndarray,
        y_recons: np.ndarray,
        y_hat: np.ndarray,
        sample: int,
        lat: int,
        lon: int,
        path,
        filename_prefix=None,
        iteration: int = 0,
        valid: str = False,
        plot_through_time: bool = True,
        learner=None,
    ):
        """
        Plot SAVAR predictions alongside reconstruction and ground truth on a lat/lon grid.

        Pass ``learner`` to annotate the prediction panel with skill RELATIVE TO THE BEST
        ACHIEVABLE forecast. Without it the panel is easy to misread: SLP in this benchmark
        is only ~31% predictable one step ahead, so the OPTIMAL forecast has amplitude ratio
        sqrt(0.31) ~ 0.56 and is itself a washed-out copy of the truth. Shown on its own that
        looks like a broken model; shown next to the ceiling it is visibly at the limit.
        """

        def _reshape(arr: np.ndarray, var_idx: int) -> np.ndarray:
            arr = np.asarray(arr)
            if arr.ndim == 2:
                if sample >= arr.shape[0]:
                    raise ValueError("Sample index out of bounds for provided array.")
                if var_idx != 0:
                    raise ValueError("Variable index must be 0 for 2D inputs shaped (n_samples, lat*lon).")
                flat = arr[sample]
            elif arr.ndim >= 3:
                if sample >= arr.shape[0] or var_idx >= arr.shape[1]:
                    raise ValueError("Sample or variable index out of bounds for provided array.")
                flat = arr[sample, var_idx]
            else:
                raise ValueError("Expected arrays with at least 2 dimensions.")
            flat = np.nan_to_num(flat)
            return flat.reshape(lat, lon)

        y_true = np.asarray(y_true)
        y_recons = np.asarray(y_recons)
        y_hat = np.asarray(y_hat)

        if y_true.ndim >= 4:
            y_true_current = y_true[:, 0]
            y_true_next = y_true[:, 1] if y_true.shape[1] > 1 else None
        else:
            y_true_current = y_true
            y_true_next = None

        n_vars = y_true_current.shape[1] if y_true_current.ndim > 2 else 1

        # Name the variables instead of numbering them. Dual-channel SAVAR is
        # (var 0 = SLP, var 1 = Temp); anything else falls back to indices.
        if n_vars == 2:
            var_names = ["SLP", "Temp"]
        elif n_vars == 1:
            var_names = ["field"]
        else:
            var_names = [f"var{i}" for i in range(n_vars)]

        split = "valid" if valid else "train"

        # One FIGURE PER VARIABLE. Previously SLP and Temp were rows of a single
        # figure, which forced them to share a layout and made each panel small;
        # they are different physical fields and are read separately.
        for var_idx in range(n_vars):
            vname = var_names[var_idx]

            pred_title = self._prediction_panel_title(learner, y_true_current, y_hat, n_vars, var_idx, vname)

            panels = [
                ("Ground truth (t-1)\n[last history step]", _reshape(x_past, var_idx)),
                ("Ground truth (t)\n[target]", _reshape(y_true_current, var_idx)),
                ("Reconstruction (t)\n[encode -> decode]", _reshape(y_recons, var_idx)),
                (pred_title, _reshape(y_hat, var_idx)),
            ]
            if y_true_next is not None:
                panels.append(("Ground truth (t+1)\n[future step]", _reshape(y_true_next, var_idx)))

            truth = panels[1][1]
            pred = panels[3][1]
            error = pred - truth

            # Shared SYMMETRIC scale across the field panels. RdBu_r is a diverging
            # map, so zero has to sit at the white midpoint — using raw (min, max)
            # puts zero at an arbitrary point on the ramp and makes neutral regions
            # read as signed anomalies. Symmetric limits also keep every panel
            # directly comparable.
            field_max = max(float(np.abs(g).max()) for _, g in panels)
            field_max = field_max if field_max > 0 else 1.0

            ncols = len(panels) + 1  # + error panel
            fig, axs = plt.subplots(1, ncols, figsize=(4.6 * ncols, 5.2), layout="constrained")
            axs = np.atleast_1d(axs)

            im = None
            for ax, (title, grid) in zip(axs, panels):
                # origin left at the matplotlib default to match every other spatial
                # plot in this module; flipping it here would invert latitude relative
                # to the mode plots these are compared against.
                im = ax.imshow(grid, cmap="RdBu_r", vmin=-field_max, vmax=field_max, aspect="equal")
                ax.set_title(title, fontsize=10)
                ax.set_xlabel("longitude index")
                ax.set_ylabel("latitude index")
            fig.colorbar(im, ax=axs[len(panels) - 1], orientation="vertical", shrink=0.85, label=f"{vname} anomaly")

            # Error panel on its OWN symmetric scale — the residual is typically far
            # smaller than the field, so sharing the field scale would render it blank.
            err_ax = axs[-1]
            err_max = float(np.abs(error).max())
            err_max = err_max if err_max > 0 else 1.0
            im_err = err_ax.imshow(error, cmap="PuOr_r", vmin=-err_max, vmax=err_max, aspect="equal")
            rmse = float(np.sqrt(np.mean(error**2)))
            err_ax.set_title(f"Error (prediction - truth)\nRMSE {rmse:.4g}", fontsize=10)
            err_ax.set_xlabel("longitude index")
            err_ax.set_ylabel("latitude index")
            fig.colorbar(im_err, ax=err_ax, orientation="vertical", shrink=0.85, label="error")

            fig.suptitle(
                f"SAVAR {vname} — one-step prediction, {split} sample {sample}"
                + (f", iteration {iteration}" if plot_through_time else ""),
                fontsize=15,
            )

            stem = f"predictions_{vname.lower()}"
            if plot_through_time:
                fname = f"{stem}_{iteration}_sample_{sample}_{split}.png"
            else:
                fname = f"{stem}_{split}.png"
            if filename_prefix:
                fname = f"{filename_prefix}_{fname}"
            fig.savefig(path / fname, format="png", bbox_inches="tight")
            plt.close(fig)

    def plot_savar_feature_maps(
        self,
        learner,
        w_adj,
        coordinates: np.ndarray,
        iteration: int,
        plot_through_time: bool,
        path,
    ):
        """
        Plot learned latent feature maps for SAVAR data.

        Creates separate visualizations for climate latents and forcing latents.
        """
        grid_shape = (learner.lat, learner.lon)
        logger.info("Creating SAVAR feature maps visualization")
        w_adj_full = w_adj  # (d, d_x, d_z) — keep all variables for the Temp (var-1) maps
        w_adj = w_adj[0]  # Now w_adj_mean should be (lat*lon, num_latents)
        d_z = w_adj.shape[1]
        logger.info(f"Model dimension: d_z = {d_z}")

        # Get model reference (needed for decoder weight visualization)
        model = learner.model.module if hasattr(learner.model, "module") else learner.model

        # Get forcing configuration from SAVAR params if available, otherwise from model
        logger.info(
            f"Checking for savar_params: hasattr={hasattr(learner, 'savar_params')}, is not None={getattr(learner, 'savar_params', None) is not None}"
        )
        # Always derive the latent split from the MODEL (these indices feed model tensors).
        # GT mode count comes from savar_params and is used only when we draw the GT side.
        use_forced_latents = getattr(model, "use_forced_latents", False)
        n_co2 = getattr(model, "n_forced_latents_co2", 0) if use_forced_latents else 0
        n_aerosol = getattr(model, "n_forced_latents_aerosol", 0) if use_forced_latents else 0
        n_climate = d_z - n_co2 - n_aerosol
        logger.info(f"Using model split: n_co2={n_co2}, n_aerosol={n_aerosol}, n_climate={n_climate}")
        if hasattr(learner, "savar_params") and learner.savar_params is not None:
            n_gt_climate = learner.savar_params.n_per_col**2
            if n_gt_climate != n_climate:
                logger.info(
                    f"Model has {n_climate} climate latents vs {n_gt_climate} GT modes "
                    f"(n_extra_climate_latents={n_climate - n_gt_climate}); GT plots will use the first {n_gt_climate}."
                )

        # Split latent indices
        climate_indices = list(range(n_climate))
        co2_indices = list(range(n_climate, n_climate + n_co2))
        aerosol_indices = list(range(n_climate + n_co2, d_z))

        logger.info(f"SLP latents: {climate_indices}, CO2 latents: {co2_indices}, Aerosol latents: {aerosol_indices}")

        # ==== Figure 1: Climate Latents vs Ground Truth ====
        if len(climate_indices) > 0:
            self._plot_climate_feature_maps(
                learner, w_adj, grid_shape, climate_indices, iteration, plot_through_time, path
            )

        # ==== Figure 1b: Temp Latents vs Ground Truth (dual-channel var-1 decoder) ====
        # Mirror of the climate maps for the second encoded variable (Temp). Only the
        # VALID temp latents are shown (per-variable d_z drops the spare); GT is the
        # temp mode weights loaded into learner.gt_temp_modes.
        gt_temp_modes = getattr(learner, "gt_temp_modes", None)
        if getattr(model, "dual_channel", False) and w_adj_full.shape[0] >= 2 and gt_temp_modes is not None:
            d_z_per_var = getattr(model, "d_z_per_var", None)
            n_temp = d_z_per_var[1] if d_z_per_var is not None else int(gt_temp_modes.shape[0])
            self._plot_temp_feature_maps(
                w_adj_full[1], grid_shape, list(range(n_temp)), gt_temp_modes, iteration, plot_through_time, path
            )

        # ==== Figure 2: CO2 Forcing - Ground Truth vs Forcing Decoder Reconstruction ====
        if len(co2_indices) > 0 and learner.co2_gt_spatial is not None:
            self._plot_co2_feature_maps(learner, model, grid_shape, iteration, plot_through_time, path)

        # ==== Figure 3: Aerosol Forcing - Ground Truth vs Forcing Decoder Reconstruction ====
        has_templates = learner.aerosol_gt_templates is not None and len(learner.aerosol_gt_templates) > 0
        if len(aerosol_indices) > 0 and not (has_templates or learner.aerosol_gt_spatial is not None):
            logger.warning(
                f"Aerosol latent indices {aerosol_indices} found but no GT spatial data "
                "(aerosol_forcing.npy / aerosol_spatial_templates.npy missing). "
                "Regenerate SAVAR data to include aerosol GT files."
            )
        if len(aerosol_indices) > 0 and (has_templates or learner.aerosol_gt_spatial is not None):
            self._plot_aerosol_feature_maps(
                learner, model, grid_shape, aerosol_indices, has_templates, iteration, plot_through_time, path
            )

    def _plot_climate_feature_maps(
        self, learner, w_adj, grid_shape, climate_indices, iteration, plot_through_time, path
    ):
        """Plot climate latent feature maps vs ground truth."""
        n_climate_plots = len(climate_indices) + 1  # +1 for ground truth
        combined_map_n_rows = int(np.sqrt(n_climate_plots)) + 1
        combined_map_n_columns = int(np.ceil(n_climate_plots / combined_map_n_rows))

        fig, axs = plt.subplots(
            nrows=combined_map_n_rows,
            ncols=combined_map_n_columns,
            figsize=(combined_map_n_columns * 3, combined_map_n_rows * 3),
        )
        if combined_map_n_rows == 1:
            axs = axs.reshape(1, -1)

        # Plot ground truth climate modes
        ax = axs.flat[0]
        gt_modes_sum = (
            learner.datamodule.savar_gt_modes.sum(axis=0)
            if learner.datamodule.savar_gt_modes.ndim == 3
            else learner.datamodule.savar_gt_modes
        )
        im = ax.imshow(learner.datamodule.savar_gt_noise + gt_modes_sum, cmap="viridis")
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax)
        ax.set_title("Ground-Truth\nSLP Modes", fontsize="large")
        ax.tick_params(axis="both", labelsize="large")

        # Plot climate latent features
        for plot_idx, latent_idx in enumerate(climate_indices):
            ax = axs.flat[plot_idx + 1]
            data = w_adj[:, latent_idx].reshape(grid_shape)
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            im = ax.imshow(data, cmap="viridis")
            plt.colorbar(im, cax=cax)
            ax.set_title(f"SLP Latent {latent_idx}", fontsize="large")
            ax.tick_params(axis="both", labelsize="large")

        for ax in axs.flat[n_climate_plots:]:
            fig.delaxes(ax)

        fig.tight_layout()
        fname = f"spatial_aggregation_slp_{iteration}.png" if plot_through_time else "spatial_aggregation_slp.png"
        plt.savefig(path / fname)
        plt.close()
        logger.info(f"Saved SLP latent feature maps to {fname}")

    def _plot_temp_feature_maps(
        self, w_temp, grid_shape, temp_indices, gt_temp_modes, iteration, plot_through_time, path
    ):
        """
        Plot Temp latent decoder feature maps vs GT temp modes (dual-channel var-1).

        Mirror of :meth:`_plot_climate_feature_maps` for the second encoded variable.
        ``w_temp`` is the var-1 decoder block ``(d_x, d_z)``; only the valid temp
        latents (``temp_indices``) are drawn — the spare padded latent is omitted.
        """
        n_temp_plots = len(temp_indices) + 1  # +1 for ground truth
        n_rows = int(np.sqrt(n_temp_plots)) + 1
        n_cols = int(np.ceil(n_temp_plots / n_rows))

        fig, axs = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(n_cols * 3, n_rows * 3))
        axs = np.atleast_2d(axs)

        # GT panel: summed temp modes (gt_temp_modes is (n_temp, lat, lon)).
        ax = axs.flat[0]
        gt_sum = gt_temp_modes.sum(axis=0) if gt_temp_modes.ndim == 3 else gt_temp_modes
        im = ax.imshow(gt_sum, cmap="viridis")
        divider = make_axes_locatable(ax)
        plt.colorbar(im, cax=divider.append_axes("right", size="5%", pad=0.05))
        ax.set_title("Ground-Truth\nTemp Modes", fontsize="large")
        ax.tick_params(axis="both", labelsize="large")

        # Learned temp latent decoder patterns.
        for plot_idx, latent_idx in enumerate(temp_indices):
            ax = axs.flat[plot_idx + 1]
            data = w_temp[:, latent_idx].reshape(grid_shape)
            divider = make_axes_locatable(ax)
            im = ax.imshow(data, cmap="viridis")
            plt.colorbar(im, cax=divider.append_axes("right", size="5%", pad=0.05))
            ax.set_title(f"Temp Latent {latent_idx}", fontsize="large")
            ax.tick_params(axis="both", labelsize="large")

        for ax in axs.flat[n_temp_plots:]:
            fig.delaxes(ax)

        fig.tight_layout()
        fname = f"spatial_aggregation_temp_{iteration}.png" if plot_through_time else "spatial_aggregation_temp.png"
        plt.savefig(path / fname)
        plt.close()
        logger.info(f"Saved temp latent feature maps to {fname}")

    def plot_climate_mode_strength_recovered(
        self,
        learner,
        modes_gt,
        w_decoder,
        n_climate,
        iteration,
        plot_through_time,
        path,
        last_n_steps=None,
    ):
        """
        Compare GT climate mode amplitude to the model's full reconstruction (apples-to-apples).

        For each GT mode k:
          - GT line: project ``savar_data`` onto ``modes_gt[k]`` (raw signed amplitude).
          - Learned line: project the model's full reconstruction (climate + forcing
            decode) onto the same GT mode pattern, sign-aligned to GT.
        Both projections share the same basis, so they are directly comparable.
        Only the last ``last_n_steps`` timesteps are plotted to keep the waveform legible.
        """
        import torch

        savar_data = getattr(learner, "savar_data_full", None)
        if savar_data is None or n_climate <= 0:
            return

        lat = learner.lat
        lon = learner.lon
        d_x = lat * lon

        gt_modes_flat = modes_gt[:n_climate].reshape(n_climate, -1).astype(np.float64)
        gt_norms = (gt_modes_flat * gt_modes_flat).sum(axis=1, keepdims=True)
        gt_norms = np.where(gt_norms > 0, gt_norms, 1.0)

        if savar_data.shape[0] == d_x:
            data_st = savar_data  # (spatial, time)
        else:
            data_st = savar_data.T  # assume (time, spatial)
        gt_latents = (gt_modes_flat @ data_st) / gt_norms  # (n_climate, T)
        T = gt_latents.shape[1]

        # ---- Encode and run the model's actual obs reconstruction path ----
        # With use_forced_latents=True the obs decoder is fed ONLY the climate slice
        # of z and uses ONLY the first n_climate columns of w (see tsdcd_latent.decode
        # → predict_pxmu_pxstd). The full-d_z decode goes through the forcing columns
        # of w which are never trained — useful as a diagnostic, not a model output.
        model = learner.model.module if hasattr(learner.model, "module") else learner.model
        autoencoder = model.autoencoder
        device = next(autoencoder.parameters()).device
        x_torch = torch.as_tensor(data_st.T, dtype=torch.float32, device=device)  # (T, d_x)

        was_training = autoencoder.training
        autoencoder.eval()
        climate_recons_signed = None
        T_use = T
        use_forced = getattr(model, "use_forced_latents", False)
        # The decoder expects the model's full climate slice, which can be larger than
        # n_climate (the GT mode count) when spare latents are added for background.
        model_n_climate = getattr(model, "n_climate_latents", model.d_z)
        try:
            with torch.no_grad():
                mu, _ = autoencoder.encode(x_torch, 0)
                z_climate = mu[:, :model_n_climate] if use_forced else mu
                x_climate, _ = autoencoder.decode(z_climate, 0)  # (T, d_x)

            def _project_and_sign(x_recons):
                xr = x_recons.cpu().numpy().T  # (d_x, T_use)
                proj = (gt_modes_flat @ xr[:, :T_use]) / gt_norms  # (n_climate, T_use)
                signs = np.array([np.sign(np.dot(gt_latents[k, :T_use], proj[k]) + 1e-12) for k in range(n_climate)])
                signs = np.where(signs == 0, 1.0, signs)
                return signs[:, None] * proj

            climate_recons_signed = _project_and_sign(x_climate[:T_use])
        except Exception as exc:
            logger.warning("Reconstruction projection failed (%s); skipping plot.", exc)
            if was_training:
                autoencoder.train()
            return
        if was_training:
            autoencoder.train()

        # ---- Decoder→GT permutation (informational; both lines use GT basis) ----
        # Hungarian on signed spatial-cosine similarity over the model's full set of
        # climate latents, so a spare "background" latent can be left unmatched.
        from scipy.optimize import linear_sum_assignment

        w_dec = w_decoder[0] if w_decoder.ndim == 3 else w_decoder
        model_n_climate = getattr(model, "n_climate_latents", model.d_z)
        modes_inferred = w_dec.reshape(lat, lon, -1).transpose(2, 0, 1)[:model_n_climate]
        gt_flat_match = modes_gt[:n_climate].reshape(n_climate, -1)
        inf_flat_match = modes_inferred.reshape(model_n_climate, -1)
        gt_norm_match = np.linalg.norm(gt_flat_match, axis=1, keepdims=True) + 1e-12
        inf_norm_match = np.linalg.norm(inf_flat_match, axis=1, keepdims=True) + 1e-12
        cos_match = (gt_flat_match / gt_norm_match) @ (inf_flat_match / inf_norm_match).T
        row_ind, col_ind = linear_sum_assignment(-np.abs(cos_match))
        match_cos = np.array([cos_match[r, c] for r, c in zip(row_ind, col_ind)])
        permutation_list = np.empty(n_climate, dtype=int)
        for r, c in zip(row_ind, col_ind):
            permutation_list[r] = c
        MIN_COS_FOR_MATCH = 0.3
        min_cos = float(np.abs(match_cos).min())
        if min_cos < MIN_COS_FOR_MATCH:
            logger.warning(
                "[climate strength permute] LOW quality alignment: min |cos|=%.3f < %.3f. "
                "Per-GT match cosines: %s. The 'learned idx X' labels in this plot may not "
                "reflect real mode correspondence.",
                min_cos,
                MIN_COS_FOR_MATCH,
                [f"{c:+.2f}" for c in match_cos.tolist()],
            )

        # ---- Slice to last_n_steps (None = all) and plot raw signed amplitude ----
        n_show = T_use if last_n_steps is None else min(last_n_steps, T_use)
        sl = slice(T_use - n_show, T_use)
        gt_slice = gt_latents[:, sl]
        climate_slice = climate_recons_signed[:, sl]
        years = np.linspace(1850.0, 2100.0, T)[sl]

        is_dense = n_show > 500
        gt_lw = 0.45 if is_dense else 1.0
        learned_lw = 0.6 if is_dense else 1.2
        gt_alpha = 0.7 if is_dense else 0.9
        learned_alpha = 0.85 if is_dense else 0.95

        # Per-mode stats so we can annotate the ratio numerically.
        stats = []
        for k in range(n_climate):
            gt_std = float(np.std(gt_slice[k]))
            lr_std = float(np.std(climate_slice[k]))
            ratio = lr_std / gt_std if gt_std > 0 else float("nan")
            stats.append((gt_std, lr_std, ratio))

        # ---- Primary plot: GT | learned side-by-side, shared y-axis per mode ----
        # With shared y you can read amplitude directly. The overlap problem is
        # gone because GT and learned sit on different axes.
        fig, axs = plt.subplots(n_climate, 2, figsize=(11, 2.4 * n_climate), sharex=True, sharey="row")
        axs = np.atleast_2d(axs)
        for k in range(n_climate):
            ax_gt, ax_lr = axs[k, 0], axs[k, 1]
            ax_gt.plot(years, gt_slice[k], color="black", linewidth=gt_lw, alpha=gt_alpha)
            ax_lr.plot(years, climate_slice[k], color="tab:orange", linewidth=learned_lw, alpha=learned_alpha)
            for ax in (ax_gt, ax_lr):
                ax.axhline(0.0, color="grey", linewidth=0.5, alpha=0.4)
                ax.grid(alpha=0.3)
            gt_std, lr_std, ratio = stats[k]
            ax_gt.set_title(f"mode {k} — GT  (σ={gt_std:.2f})")
            ax_lr.set_title(f"learned idx {int(permutation_list[k])}  (σ={lr_std:.2f}, σ_ratio={ratio:.2f})")
            ax_gt.set_ylabel("amplitude")
        axs[-1, 0].set_xlabel("year")
        axs[-1, 1].set_xlabel("year")
        fig.suptitle(f"SLP mode amplitude (last {n_show} steps): GT vs reconstruction (split axes)")
        fig.tight_layout()
        fname = (
            f"climate_mode_strength_recovered_{iteration}.png"
            if plot_through_time
            else "climate_mode_strength_recovered.png"
        )
        fig.savefig(path / fname, dpi=150)
        plt.close(fig)

        # ---- Secondary plot: overlay grid (legacy view, useful when σ_ratio ≈ 1) ----
        ncols = int(np.ceil(np.sqrt(n_climate)))
        nrows = int(np.ceil(n_climate / ncols))
        fig, axs = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.2 * nrows), sharex=True)
        axs = np.atleast_1d(axs).ravel()
        for k in range(n_climate):
            ax = axs[k]
            ax.plot(years, gt_slice[k], color="black", linewidth=gt_lw, alpha=gt_alpha, label="GT", zorder=2)
            ax.plot(
                years,
                climate_slice[k],
                color="tab:orange",
                linewidth=learned_lw,
                alpha=learned_alpha,
                label="learned",
                zorder=3,
            )
            ax.axhline(0.0, color="grey", linewidth=0.5, alpha=0.4)
            ax.grid(alpha=0.3)
            gt_std, lr_std, ratio = stats[k]
            ax.set_title(f"mode {k} (idx {int(permutation_list[k])})  σ_ratio={ratio:.2f}")
            ax.legend(fontsize=9, loc="upper right")
        for ax in axs[n_climate:]:
            fig.delaxes(ax)
        fig.suptitle(f"SLP mode amplitude (last {n_show} steps): GT vs reconstruction (overlay)")
        fig.supxlabel("year")
        fig.supylabel("amplitude")
        fig.tight_layout()
        fname = (
            f"climate_mode_strength_recovered_grid_{iteration}.png"
            if plot_through_time
            else "climate_mode_strength_recovered_grid.png"
        )
        fig.savefig(path / fname, dpi=150)
        plt.close(fig)
        logger.info("Saved climate mode strength recovered plots (combined + grid)")

    def plot_forcing_strength_recovered(
        self,
        learner,
        iteration,
        plot_through_time,
        path,
        last_n_steps=None,
    ):
        """
        GT vs learned forcing trajectories — side-by-side per CO2/aerosol latent.

        For each spatial template (1 for CO2, n_aerosol_latents for aerosol):
          - GT: project the saved forcing field onto that template.
          - Learned: encode_forcings → decode_*_forcing → project onto the same
            template.
        Same recipe as the climate-mode plot, but the supervised forcing loss
        means σ_ratio should be ~1.0 if the forcing encoder/decoder is healthy.
        """
        import torch

        model = learner.model.module if hasattr(learner.model, "module") else learner.model
        autoencoder = model.autoencoder
        if not getattr(model, "use_forced_latents", False):
            return
        if not hasattr(autoencoder, "encode_forcings"):
            return

        co2_full = getattr(learner, "co2_forcing_full", None)
        aerosol_full = getattr(learner, "aerosol_forcing_full", None)
        if co2_full is None or aerosol_full is None:
            return

        # Spatial templates: CO2 uses its mean spatial pattern; aerosol uses the
        # saved per-latent templates (or a single combined fallback).
        co2_template = getattr(learner, "co2_gt_spatial", None)
        if co2_template is None:
            return
        co2_template_flat = co2_template.reshape(-1).astype(np.float64)

        aerosol_templates_list = getattr(learner, "aerosol_gt_templates", None)
        if aerosol_templates_list:
            aer_templates = np.stack([t.reshape(-1) for t in aerosol_templates_list]).astype(np.float64)
        else:
            aer_gt_spatial = getattr(learner, "aerosol_gt_spatial", None)
            if aer_gt_spatial is None:
                return
            aer_templates = aer_gt_spatial.reshape(1, -1).astype(np.float64)

        def _project(field, templates_flat):
            # field: (spatial, time), templates_flat: (n, spatial)
            norms = (templates_flat * templates_flat).sum(axis=1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            return (templates_flat @ field) / norms

        T = co2_full.shape[1]
        co2_gt_proj = _project(co2_full, co2_template_flat[None, :])  # (1, T)
        aer_gt_proj = _project(aerosol_full, aer_templates)  # (n_aer, T)

        device = next(autoencoder.parameters()).device
        was_training = autoencoder.training
        autoencoder.eval()
        try:
            with torch.no_grad():
                co2_t = torch.as_tensor(co2_full.T, dtype=torch.float32, device=device)
                aer_t = torch.as_tensor(aerosol_full.T, dtype=torch.float32, device=device)
                T_use = min(T, co2_t.shape[0], aer_t.shape[0])
                _, mu_forced, _ = autoencoder.encode_forcings(co2_t[:T_use], aer_t[:T_use])
                n_co2 = autoencoder.n_forced_latents_co2
                z_co2 = mu_forced[:, :n_co2]
                z_aer = mu_forced[:, n_co2:]
                co2_recons = autoencoder.decode_co2_forcing(z_co2).cpu().numpy().T  # (d_x, T_use)
                aer_recons = autoencoder.decode_aerosol_forcing(z_aer).cpu().numpy().T
        except Exception as exc:
            logger.warning("Forcing reconstruction failed (%s); skipping forcing plot.", exc)
            if was_training:
                autoencoder.train()
            return
        if was_training:
            autoencoder.train()

        co2_recons_proj = _project(co2_recons, co2_template_flat[None, :])  # (1, T_use)
        aer_recons_proj = _project(aer_recons, aer_templates)  # (n_aer, T_use)

        n_show = T_use if last_n_steps is None else min(last_n_steps, T_use)
        sl = slice(T_use - n_show, T_use)
        years = np.linspace(1850.0, 2100.0, T)[sl]

        # Stack [CO2 row, aerosol rows] into one figure.
        rows = []
        rows.append(("CO2", co2_gt_proj[0, sl], co2_recons_proj[0, sl]))
        for i in range(aer_templates.shape[0]):
            rows.append((f"aerosol {i}", aer_gt_proj[i, sl], aer_recons_proj[i, sl]))

        n_rows = len(rows)
        is_dense = n_show > 500
        gt_lw = 0.45 if is_dense else 1.0
        learned_lw = 0.6 if is_dense else 1.2
        gt_alpha = 0.7 if is_dense else 0.9
        learned_alpha = 0.85 if is_dense else 0.95

        fig, axs = plt.subplots(n_rows, 2, figsize=(11, 2.4 * n_rows), sharex=True, sharey="row")
        axs = np.atleast_2d(axs)
        for k, (label, gt_traj, lr_traj) in enumerate(rows):
            gt_std = float(np.std(gt_traj))
            lr_std = float(np.std(lr_traj))
            ratio = lr_std / gt_std if gt_std > 0 else float("nan")
            ax_gt, ax_lr = axs[k, 0], axs[k, 1]
            ax_gt.plot(years, gt_traj, color="black", linewidth=gt_lw, alpha=gt_alpha)
            ax_lr.plot(years, lr_traj, color="tab:orange", linewidth=learned_lw, alpha=learned_alpha)
            for ax in (ax_gt, ax_lr):
                ax.axhline(0.0, color="grey", linewidth=0.5, alpha=0.4)
                ax.grid(alpha=0.3)
            ax_gt.set_title(f"{label} — GT  (σ={gt_std:.3f})")
            ax_lr.set_title(f"{label} — learned  (σ={lr_std:.3f}, σ_ratio={ratio:.2f})")
            ax_gt.set_ylabel("amplitude")
        axs[-1, 0].set_xlabel("year")
        axs[-1, 1].set_xlabel("year")
        fig.suptitle(f"Forcing amplitude (last {n_show} steps): GT vs reconstruction")
        fig.tight_layout()
        fname = f"forcing_strength_recovered_{iteration}.png" if plot_through_time else "forcing_strength_recovered.png"
        fig.savefig(path / fname, dpi=150)
        plt.close(fig)
        logger.info("Saved forcing strength recovered plot")

    def _plot_co2_feature_maps(self, learner, model, grid_shape, iteration, plot_through_time, path):
        """Plot CO2 forcing ground truth vs learned decoder reconstruction (shared colorbar)."""
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))

        # Resolve learned CO2 spatial pattern (or None if unavailable)
        learned_pattern = None
        learned_status = None
        try:
            autoencoder = model.autoencoder if hasattr(model, "autoencoder") else None
            if autoencoder is not None and hasattr(autoencoder, "get_w_co2"):
                w_co2 = autoencoder.get_w_co2()
                if w_co2 is not None:
                    learned_pattern = w_co2.cpu().numpy()[:, 0].reshape(grid_shape)
                else:
                    learned_status = "w_co2 not available"
            else:
                learned_status = "Old model\n(no w_co2)"
        except Exception as e:
            learned_status = "Error"
            logger.warning(f"Could not visualize CO2 decoder weights: {e}")

        # Compute shared symmetric colorbar across both panels so visual comparison is meaningful
        arrays = [learner.co2_gt_spatial]
        if learned_pattern is not None:
            arrays.append(learned_pattern)
        finite_max = max(float(np.max(np.abs(arr))) for arr in arrays)
        if finite_max <= 0:
            finite_max = 1.0
        vmin, vmax = -finite_max, finite_max

        im0 = axs[0].imshow(learner.co2_gt_spatial, cmap="RdBu_r", vmin=vmin, vmax=vmax)
        divider0 = make_axes_locatable(axs[0])
        cax0 = divider0.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im0, cax=cax0)
        axs[0].set_title("Ground-Truth CO2 Forcing", fontsize="large")

        if learned_pattern is not None:
            im1 = axs[1].imshow(learned_pattern, cmap="RdBu_r", vmin=vmin, vmax=vmax)
            divider1 = make_axes_locatable(axs[1])
            cax1 = divider1.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(im1, cax=cax1)
            axs[1].set_title("Learned CO2 Decoder Weights", fontsize="large")
        else:
            axs[1].text(0.5, 0.5, learned_status, ha="center", va="center", transform=axs[1].transAxes)
            axs[1].set_title("CO2 Decoder Weights", fontsize="large")

        for ax in axs:
            ax.tick_params(axis="both", labelsize="large")
        fig.tight_layout()
        fname = f"spatial_aggregation_co2_{iteration}.png" if plot_through_time else "spatial_aggregation_co2.png"
        plt.savefig(path / fname)
        plt.close()
        logger.info(f"Saved CO2 forcing comparison to {fname}")

    def _plot_aerosol_feature_maps(
        self, learner, model, grid_shape, aerosol_indices, has_templates, iteration, plot_through_time, path
    ):
        """Plot aerosol forcing ground truth vs learned decoder reconstruction (shared colorbar per column)."""
        n_aerosol = len(aerosol_indices)
        fig, axs = plt.subplots(2, n_aerosol, figsize=(4 * n_aerosol, 8))
        if n_aerosol == 1:
            axs = axs.reshape(2, 1)

        # Resolve learned aerosol weights once (or status string if unavailable)
        learned_aerosol = None
        learned_status = None
        try:
            autoencoder = model.autoencoder if hasattr(model, "autoencoder") else None
            if autoencoder is not None and hasattr(autoencoder, "get_w_aerosol"):
                w_aerosol = autoencoder.get_w_aerosol()
                if w_aerosol is not None:
                    learned_aerosol = w_aerosol.cpu().numpy()
                else:
                    learned_status = "w_aerosol not available"
            else:
                learned_status = "Old model\n(no w_aerosol)"
        except Exception as e:
            learned_status = "Error"
            logger.warning(f"Could not visualize aerosol decoder weights: {e}")

        for i in range(n_aerosol):
            # Resolve GT spatial array for this column
            gt_arr = None
            gt_label = f"GT Aerosol {i}"
            if has_templates and i < len(learner.aerosol_gt_templates):
                gt_arr = learner.aerosol_gt_templates[i]
                gt_label = f"GT Aerosol Template {i}"
            elif learner.aerosol_gt_spatial is not None and i == 0:
                gt_arr = learner.aerosol_gt_spatial
                gt_label = "GT Aerosol (combined)"

            learned_arr = None
            if learned_aerosol is not None:
                learned_arr = learned_aerosol[:, i].reshape(grid_shape)

            # Shared symmetric colorbar across this GT/learned column
            candidates = [arr for arr in (gt_arr, learned_arr) if arr is not None]
            if candidates:
                col_max = max(float(np.max(np.abs(arr))) for arr in candidates)
                if col_max <= 0:
                    col_max = 1.0
            else:
                col_max = 1.0
            vmin, vmax = -col_max, col_max

            # Top row: GT
            if gt_arr is not None:
                im = axs[0, i].imshow(gt_arr, cmap="RdBu_r", vmin=vmin, vmax=vmax)
                divider = make_axes_locatable(axs[0, i])
                cax = divider.append_axes("right", size="5%", pad=0.05)
                plt.colorbar(im, cax=cax)
                axs[0, i].set_title(gt_label, fontsize="large")
            else:
                axs[0, i].text(
                    0.5, 0.5, "No template\n(regenerate data)", ha="center", va="center", transform=axs[0, i].transAxes
                )
                axs[0, i].set_title(gt_label, fontsize="large")

            # Bottom row: Learned decoder weights
            if learned_arr is not None:
                im = axs[1, i].imshow(learned_arr, cmap="RdBu_r", vmin=vmin, vmax=vmax)
                divider = make_axes_locatable(axs[1, i])
                cax = divider.append_axes("right", size="5%", pad=0.05)
                plt.colorbar(im, cax=cax)
                axs[1, i].set_title(f"Learned Decoder Weights {i}", fontsize="large")
            else:
                axs[1, i].text(
                    0.5, 0.5, learned_status or "n/a", ha="center", va="center", transform=axs[1, i].transAxes
                )

        for ax in axs.flat:
            ax.tick_params(axis="both", labelsize="large")
        fig.tight_layout()
        fname = (
            f"spatial_aggregation_aerosol_{iteration}.png" if plot_through_time else "spatial_aggregation_aerosol.png"
        )
        plt.savefig(path / fname)
        plt.close()
        logger.info(f"Saved aerosol forcing comparison to {fname}")

    # ------------------------------------------------------------------
    # Prediction skill vs the benchmark's own ceiling
    # ------------------------------------------------------------------
    def _oracle_one_step_ceiling(self, learner, tau: int):
        """
        One-step predictability CEILING of the SAVAR data, per variable.

        A one-step forecast that is spatially correct but amplitude-shrunk is what an
        MSE-optimal conditional mean looks like whenever only part of the variance is
        predictable — it is not by itself evidence of a broken model. So the model's R2
        is meaningless without knowing how much of the variance is predictable AT ALL.

        This measures that: fit an ordinary least-squares one-step predictor on ``tau``
        lags of the TRUE latents and score it on held-out time. Being linear and given
        the true latents, it is an upper bound for any one-step forecaster on this data.

        Evaluation only — nothing here ever touches the model, its initialisation or the
        loss. Returns ``{var_name: {"r2": float, "amp_ratio": float}}``, or ``None`` when
        the ground-truth artefacts are not on disk.
        """
        cached = getattr(self, "_oracle_ceiling_cache", None)
        if cached is not None:
            return cached

        savar_ds = getattr(getattr(learner, "datamodule", None), "savar", None)
        if savar_ds is None or not hasattr(savar_ds, "savar_dataset_dir"):
            return None
        ds_dir = Path(savar_ds.savar_dataset_dir)

        def _field_and_modes(field_name, modes_name):
            f_path, m_path = ds_dir / field_name, ds_dir / modes_name
            if not (f_path.exists() and m_path.exists()):
                return None, None
            field = np.load(f_path)
            field = field.reshape(field.shape[0], -1)
            # SAVAR writes fields as (space, time); orient to (time, space).
            if field.shape[0] < field.shape[1]:
                field = field.T
            modes = np.load(m_path)
            modes = modes.reshape(modes.shape[0], -1)
            if modes.shape[1] != field.shape[1]:
                modes = modes.T
            return field, modes

        blocks = []
        gt_files = (
            ("SLP", "savar.npy", "mode_weights.npy"),
            ("Temp", "temp.npy", "temp_mode_weights.npy"),
        )
        for vname, f_name, m_name in gt_files:
            field, modes = _field_and_modes(f_name, m_name)
            if field is None:
                continue
            blocks.append((vname, field, modes, field @ np.linalg.pinv(modes)))
        if not blocks:
            return None

        z_all = np.concatenate([b[3] for b in blocks], axis=1)
        n_lat = len(z_all) - tau
        if n_lat < 10 * z_all.shape[1]:
            return None
        # Design matrix of tau lags, oldest lag first, plus an intercept.
        design = np.concatenate(
            [z_all[tau - 1 - k : tau - 1 - k + n_lat] for k in range(tau)] + [np.ones((n_lat, 1))],
            axis=1,
        )
        target = z_all[tau:]
        cut = int(0.8 * n_lat)
        beta, *_ = np.linalg.lstsq(design[:cut], target[:cut], rcond=None)
        z_hat = design[cut:] @ beta

        out, col = {}, 0
        for vname, field, modes, z in blocks:
            sl = slice(col, col + z.shape[1])
            col += z.shape[1]
            truth = field[tau:][cut:]
            pred = z_hat[:, sl] @ modes
            sse = float(np.sum((pred - truth) ** 2))
            # Global scalar mean, matching plot_prediction_skill's _r2 exactly. A per-pixel
            # mean here made the ceiling and the model score use different SSTs; the two
            # agree to 4 decimals on this data (0.3124 vs 0.3120), but a ceiling computed
            # differently from the number compared against it is a trap waiting to fire.
            sst = float(np.sum((truth - truth.mean()) ** 2))
            out[vname] = {
                "r2": 1.0 - sse / sst if sst > 0 else float("nan"),
                "amp_ratio": float(pred.std() / truth.std()) if truth.std() > 0 else float("nan"),
            }
            logger.info(
                "[pred skill] ORACLE ceiling %s: R2=%.3f amp_ratio=%.3f",
                vname,
                out[vname]["r2"],
                out[vname]["amp_ratio"],
            )
        self._oracle_ceiling_cache = out
        return out

    def plot_prediction_skill(
        self,
        learner,
        x_past: np.ndarray,
        y_true: np.ndarray,
        y_recons: np.ndarray,
        y_pred: np.ndarray,
        path,
        iteration: int = 0,
        valid: bool = False,
        plot_through_time: bool = True,
    ):
        """
        Per-variable one-step prediction skill, scored against the ORACLE ceiling.

        The single-sample prediction maps show a shrunken forecast for both SLP and Temp,
        which looks equally bad in each — but the two variables have very different
        predictability, so the same picture means "saturated" for one and "underperforming"
        for the other. This turns that into numbers over the whole batch:

        - R2 of the prediction, the reconstruction (encode->decode, the representation
          ceiling) and persistence (copy t-1, the trivial baseline);
        - the fraction of the oracle ceiling the prediction attains — the number that
          actually says whether there is room left to fix;
        - amplitude ratio and pattern correlation, which separate "wrong pattern" from
          "right pattern, shrunk".
        """
        arrs = {}
        for name, a in (("past", x_past), ("true", y_true), ("recons", y_recons), ("pred", y_pred)):
            a = np.nan_to_num(np.asarray(a))
            # y_true may carry a future-step axis (b, future, d, d_x); take the target step.
            if name == "true" and a.ndim >= 4:
                a = a[:, 0]
            arrs[name] = a.reshape(a.shape[0], a.shape[1], -1) if a.ndim >= 3 else a[:, None, :]

        n_vars = arrs["true"].shape[1]
        if n_vars == 2:
            var_names = ["SLP", "Temp"]
        elif n_vars == 1:
            var_names = ["field"]
        else:
            var_names = [f"var{i}" for i in range(n_vars)]
        oracle = self._oracle_one_step_ceiling(learner, int(getattr(learner, "tau", 1) or 1))

        def _r2(pred, truth):
            sse = float(np.sum((pred - truth) ** 2))
            sst = float(np.sum((truth - truth.mean()) ** 2))
            return 1.0 - sse / sst if sst > 0 else float("nan")

        rows = []
        for v, vname in enumerate(var_names):
            truth, pred = arrs["true"][:, v], arrs["pred"][:, v]
            rec, past = arrs["recons"][:, v], arrs["past"][:, v]
            tc, pc = truth - truth.mean(), pred - pred.mean()
            denom = float(np.linalg.norm(tc) * np.linalg.norm(pc))
            rows.append(
                {
                    "var": vname,
                    "r2_pred": _r2(pred, truth),
                    "r2_recons": _r2(rec, truth),
                    "r2_persist": _r2(past, truth),
                    "r2_oracle": (oracle or {}).get(vname, {}).get("r2", float("nan")),
                    "amp_ratio": float(pred.std() / truth.std()) if truth.std() > 0 else float("nan"),
                    "amp_oracle": (oracle or {}).get(vname, {}).get("amp_ratio", float("nan")),
                    "corr": float(np.sum(tc * pc) / denom) if denom > 0 else float("nan"),
                }
            )
            frac = rows[-1]["r2_pred"] / rows[-1]["r2_oracle"] if rows[-1]["r2_oracle"] > 0 else float("nan")
            logger.info(
                "[pred skill] %s: R2 pred=%.3f recons=%.3f persist=%.3f | oracle=%.3f (%.0f%% of ceiling) "
                "| amp=%.3f (oracle %.3f) corr=%.3f",
                vname,
                rows[-1]["r2_pred"],
                rows[-1]["r2_recons"],
                rows[-1]["r2_persist"],
                rows[-1]["r2_oracle"],
                100 * frac,
                rows[-1]["amp_ratio"],
                rows[-1]["amp_oracle"],
                rows[-1]["corr"],
            )

        fig, axs = plt.subplots(1, 2, figsize=(7.0 * 2, 5.0), layout="constrained")

        # Left: R2 bars per variable, with the oracle ceiling drawn as a capped line so
        # the GAP to the ceiling — not the absolute height — is what the eye reads.
        ax = axs[0]
        width, xs = 0.26, np.arange(n_vars)
        series = [
            ("prediction", "r2_pred", "#1f77b4"),
            ("reconstruction", "r2_recons", "#2ca02c"),
            ("persistence (t-1)", "r2_persist", "#999999"),
        ]
        for k, (lbl, key, colour) in enumerate(series):
            ax.bar(xs + (k - 1) * width, [r[key] for r in rows], width, label=lbl, color=colour)
        for i, r in enumerate(rows):
            if np.isfinite(r["r2_oracle"]):
                ax.hlines(r["r2_oracle"], i - 1.6 * width, i + 1.6 * width, color="crimson", lw=2.2, zorder=5)
                ax.text(
                    i + 1.65 * width,
                    r["r2_oracle"],
                    f"oracle {r['r2_oracle']:.2f}",
                    ha="left",
                    va="center",
                    color="crimson",
                    fontsize=9,
                )
        ax.set_xticks(xs)
        ax.set_xticklabels([r["var"] for r in rows])
        ax.set_ylabel("R$^2$ vs truth (one step, whole batch)")
        # Headroom for the legend so it never sits on top of a tall bar.
        top = max(1.05, max(max(r["r2_pred"], r["r2_recons"], r["r2_oracle"]) for r in rows) + 0.05)
        ax.set_ylim(min(0.0, min(r["r2_persist"] for r in rows) - 0.05), top * 1.18)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.legend(loc="upper center", ncol=3, fontsize=9, framealpha=0.9)
        ax.set_title("One-step skill against the benchmark ceiling")

        # Right: the numbers, since the gap-to-ceiling percentage is the actionable figure.
        ax = axs[1]
        ax.axis("off")
        header = ["variable", "R2 pred", "R2 oracle", "% of ceiling", "R2 recons", "amp (oracle)", "corr"]
        cells = [
            [
                r["var"],
                f"{r['r2_pred']:.3f}",
                f"{r['r2_oracle']:.3f}",
                f"{100 * r['r2_pred'] / r['r2_oracle']:.0f}%" if r["r2_oracle"] > 0 else "n/a",
                f"{r['r2_recons']:.3f}",
                f"{r['amp_ratio']:.2f} ({r['amp_oracle']:.2f})",
                f"{r['corr']:.3f}",
            ]
            for r in rows
        ]
        table = ax.table(cellText=cells, colLabels=header, loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.9)

        split = "valid" if valid else "train"
        fig.suptitle(
            f"SAVAR one-step prediction skill ({split})" + (f" — iteration {iteration}" if plot_through_time else ""),
            fontsize=15,
        )
        fname = f"prediction_skill_{iteration}_{split}.png" if plot_through_time else f"prediction_skill_{split}.png"
        fig.savefig(path / fname, format="png", bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved prediction skill diagnostic to %s", fname)

    def plot_edge_recoverability_audit(self, learner, adj, iteration: int, path, plot_through_time: bool = True):
        """
        Ask where causal edges are lost: the representation, or the graph machinery.

        For every ground-truth SLP->SLP edge this compares three things:

        * whether ordinary least squares on the model's OWN learned latents can detect it
          (i.e. the information survives the encoder), and
        * whether the model's learned adjacency actually contains it.

        An edge that OLS finds in the learned latents but the graph drops is not a
        representation failure and not a benchmark limitation — it is the edge-selection
        machinery discarding recoverable structure. This plot exists because that gap was
        invisible in every other diagnostic: mode alignment read 1.00 while 8/8 weak
        cross-links were being thrown away.

        The right-hand panel shows where the sparsity budget actually went, per block,
        since the budget being spent on spurious edges is the mechanism behind the loss.
        """
        import csv as _csv

        from scipy.optimize import linear_sum_assignment

        savar_ds = getattr(getattr(learner, "datamodule", None), "savar", None)
        ds_dir = getattr(savar_ds, "savar_dataset_dir", None)
        if ds_dir is None:
            logger.info("[edge audit] no savar dataset dir; skipping.")
            return
        links_csv = Path(ds_dir) / "links_coeffs.csv"
        savar_npy = Path(ds_dir) / "savar.npy"
        if not (links_csv.exists() and savar_npy.exists()):
            logger.info("[edge audit] links_coeffs.csv or savar.npy missing; skipping.")
            return

        inner = getattr(learner.model, "module", learner.model)
        n_slp = int(getattr(inner, "n_climate_per_var", [inner.d_z])[0])
        tau = int(adj.shape[0])

        # Ground-truth SLP->SLP coefficients
        gt = np.zeros((tau, n_slp, n_slp))
        with open(links_csv) as fh:
            for row in _csv.DictReader(fh):
                k, j = int(row["Component"]), int(row["Link"])
                lag, coef = abs(int(row["Lag"])), float(row["Coefficient"])
                if k < n_slp and j < n_slp and 1 <= lag <= tau:
                    gt[lag - 1, k, j] = coef

        # GT mode -> learned latent index. Identity until the Hungarian match below succeeds.
        latent_perm = np.arange(n_slp)

        # The model's OWN latents, straight through its encoder
        try:
            enc = inner.autoencoder.get_w_encoder().detach().cpu().numpy()[0]  # (d_z, d_x)
            field = np.load(savar_npy)  # (spatial, time)
            z = enc[:n_slp] @ field
            # The learned latents come out in the model's own arbitrary order and sign,
            # so they must be matched to the ground-truth latents before any edge-by-edge
            # comparison. Without this the audit compares mismatched pairs and reports
            # real structure as unrecoverable — the exact opposite of the truth.
            z_gt = np.load(Path(ds_dir) / "mode_weights.npy").reshape(-1, field.shape[0])[:n_slp] @ field
            corr = np.zeros((n_slp, n_slp))
            for a in range(n_slp):
                for b in range(n_slp):
                    corr[a, b] = np.corrcoef(z_gt[a], z[b])[0, 1]
            rows_, cols_ = linear_sum_assignment(-np.abs(corr))
            z = z[cols_] * np.sign(corr[rows_, cols_])[:, None]
            # This permutation is NOT only for the OLS panel: the learned adjacency is
            # indexed by the model's own latent order too, so it must be applied there
            # as well (see the adj lookup below).
            latent_perm = np.empty(n_slp, dtype=int)
            latent_perm[rows_] = cols_
            logger.info("[edge audit] latent alignment |corr| min=%.2f", np.abs(corr[rows_, cols_]).min())
        except Exception as exc:  # pragma: no cover - diagnostic must never break training
            logger.warning("[edge audit] could not build learned latents: %s", exc)
            return

        # OLS on the learned latents: which GT edges are statistically present?
        T = z.shape[1]
        zs = (z - z.mean(1, keepdims=True)) / (z.std(1, keepdims=True) + 1e-12)
        X = np.concatenate([zs[:, tau - lag : T - lag] for lag in range(1, tau + 1)], axis=0).T
        Y = zs[:, tau:].T
        beta_hat, *_ = np.linalg.lstsq(X, Y, rcond=None)
        resid = Y - X @ beta_hat
        dof = max(X.shape[0] - X.shape[1], 1)
        xtxinv = np.linalg.pinv(X.T @ X)
        est = beta_hat.T.reshape(n_slp, tau, n_slp).transpose(1, 0, 2)

        coefs, ols_ok, model_ok = [], [], []
        for lag in range(tau):
            for k in range(n_slp):
                for j in range(n_slp):
                    if gt[lag, k, j] <= 1e-3:
                        continue
                    se = np.sqrt(xtxinv[lag * n_slp + j, lag * n_slp + j] * (resid[:, k] ** 2).sum() / dof)
                    # gt/est are indexed by (lag - 1); the learned adjacency is stored
                    # OLDEST-FIRST, so lag L lives at index tau - L. Mixing the two
                    # conventions silently compares different lags.
                    adj_idx = tau - (lag + 1)
                    # (k, j) are GROUND-TRUTH mode ids. `adj` is indexed by the model's own
                    # arbitrary latent order, so it must be read through latent_perm. Reading
                    # adj[.., k, j] raw compares mismatched pairs and undercounts badly: on the
                    # 30k-iteration med_hard run it reported 4/12 while the very same figure's
                    # bar chart (a permutation-invariant block count) showed 9. The alignment
                    # above was already computed but was only being applied to the OLS latents.
                    coefs.append(abs(gt[lag, k, j]))
                    ols_ok.append(abs(est[lag, k, j]) / max(se, 1e-12) > 4.0)
                    model_ok.append(abs(adj[adj_idx, latent_perm[k], latent_perm[j]]) > 0.5)
        if not coefs:
            logger.info("[edge audit] no GT SLP edges found; skipping.")
            return
        coefs = np.asarray(coefs)
        ols_ok = np.asarray(ols_ok)
        model_ok = np.asarray(model_ok)

        fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.0), layout="constrained")

        ax = axs[0]
        rng = np.random.default_rng(0)
        jitter = rng.uniform(-0.16, 0.16, size=coefs.size)
        for mask, colour, label in (
            (model_ok, "#2E8B74", "found by the model"),
            (~model_ok & ols_ok, "#B0453C", "RECOVERABLE but dropped"),
            (~model_ok & ~ols_ok, "#9AA5B1", "not recoverable"),
        ):
            if mask.any():
                ax.scatter(coefs[mask], jitter[mask], s=70, alpha=0.85, color=colour, label=label, edgecolor="white")
        ax.axhline(0, color="#CBD3DA", lw=1, zorder=0)
        ax.set_yticks([])
        ax.set_xlabel("true |coefficient| of the ground-truth edge")
        ax.set_xlim(left=0)
        n_drop = int((~model_ok & ols_ok).sum())
        ax.set_title(
            f"SLP->SLP edges: {int(model_ok.sum())}/{coefs.size} found by the model\n"
            f"{n_drop} are detectable in its own latents but dropped",
            fontsize=11,
        )
        ax.legend(loc="upper right", fontsize=9, framealpha=0.95)

        # Where the edge budget actually went
        ax = axs[1]
        off = int(getattr(inner, "offsets", [0, n_slp])[1]) if hasattr(inner, "offsets") else n_slp
        blocks = {
            "SLP->SLP": (slice(0, n_slp), slice(0, n_slp)),
            "SLP->Temp": (slice(off, adj.shape[1]), slice(0, n_slp)),
            "Temp->Temp": (slice(off, adj.shape[1]), slice(off, adj.shape[2])),
        }
        names = list(blocks)
        learned = [int((np.abs(adj[:, r, c]) > 0.5).sum()) for r, c in blocks.values()]
        gt_counts = [int((gt > 1e-3).sum()), None, None]
        gt_adj = getattr(getattr(learner, "datamodule", None), "savar_gt_adj", None)
        if gt_adj is not None:
            g = np.abs(np.asarray(gt_adj))
            if g.shape[0] == tau and g.shape[1] >= adj.shape[1]:
                gt_counts = [int((g[:, r, c] > 1e-3).sum()) for r, c in blocks.values()]
        xs = np.arange(len(names))
        ax.bar(xs - 0.2, [c if c is not None else 0 for c in gt_counts], 0.4, label="ground truth", color="#9AA5B1")
        ax.bar(xs + 0.2, learned, 0.4, label="learned", color="#3E6FB0")
        ax.set_xticks(xs)
        ax.set_xticklabels(names)
        ax.set_ylabel("edge count")
        ax.set_title(f"Edge budget allocation (total learned {int(np.sum(learned))})", fontsize=11)
        ax.legend(fontsize=9)

        fig.suptitle(f"Edge recoverability audit — iteration {iteration}", fontsize=13)
        fname = f"edge_recoverability_{iteration}.png" if plot_through_time else "edge_recoverability.png"
        fig.savefig(Path(path) / fname, format="png", bbox_inches="tight")
        plt.close(fig)
        logger.info(
            "[edge audit] SLP->SLP %d/%d found; %d recoverable-but-dropped", int(model_ok.sum()), coefs.size, n_drop
        )

    def plot_decoder_connectivity_heatmap(
        self,
        learner,
        w_adj,
        iteration: int,
        plot_through_time: bool,
        path,
    ):
        """
        Plot decoder connectivity heatmap showing spatial × latents connections.

        NOTE: With the architectural fix, only CLIMATE latents are used in observation decoding.
        Forcing latents (CO2, aerosol) are excluded from the observation decoder and only
        contribute through forcing decoders and the causal transition model. When forced
        latents are present, they are shown here for reference.
        """
        logger.info("Creating decoder connectivity heatmap")
        w_adj = w_adj[0]  # Shape: (spatial_resolution, num_latents)
        d_z = w_adj.shape[1]

        # Detect forcing configuration from model
        model = learner.model.module if hasattr(learner.model, "module") else learner.model
        use_forced_latents = getattr(model, "use_forced_latents", False)
        n_co2 = getattr(model, "n_forced_latents_co2", 0) if use_forced_latents else 0
        n_aerosol = getattr(model, "n_forced_latents_aerosol", 0) if use_forced_latents else 0
        n_climate = d_z - n_co2 - n_aerosol

        include_forcings = use_forced_latents and (n_co2 + n_aerosol) > 0

        if include_forcings:
            w_adj_plot = w_adj
            latent_labels = (
                [f"SLP {i}" for i in range(n_climate)]
                + [f"CO2 {i}" for i in range(n_co2)]
                + [f"Aerosol {i}" for i in range(n_aerosol)]
            )
            latent_types = ["SLP"] * n_climate + ["CO2"] * n_co2 + ["Aerosol"] * n_aerosol
        else:
            # Only show climate latent columns (actually used in observation decoding)
            w_adj_plot = w_adj[:, :n_climate]
            latent_labels = [f"SLP {i}" for i in range(n_climate)]
            latent_types = ["SLP"] * n_climate

        # Create heatmap
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

        # Left plot: Decoder connectivity heatmap (spatial × latents)
        im1 = ax1.imshow(np.abs(w_adj_plot), aspect="auto", cmap="viridis", interpolation="nearest")
        ax1.set_xlabel("Latent Index", fontsize=12)
        ax1.set_ylabel("Spatial Location", fontsize=12)
        if include_forcings:
            ax1.set_title("Observation Decoder Connectivity\n(Forcing latents shown for reference)", fontsize=14)
        else:
            ax1.set_title("Observation Decoder Connectivity\n(SLP Latents Only)", fontsize=14)
        ax1.set_xticks(range(len(latent_labels)))
        ax1.set_xticklabels(latent_labels, rotation=45, ha="right", fontsize=10)
        plt.colorbar(im1, ax=ax1, label="Weight Magnitude")

        # Right plot: Latent-wise L2 norms (bar chart)
        latent_norms = np.linalg.norm(w_adj_plot, axis=0)  # L2 norm for each latent
        if include_forcings:
            type_colors = {"SLP": "tab:green", "CO2": "tab:red", "Aerosol": "tab:blue"}
        else:
            type_colors = {"SLP": "tab:blue"}
        bar_colors = [type_colors[label] for label in latent_types]

        ax2.bar(range(len(latent_norms)), latent_norms, color=bar_colors, alpha=0.7)
        ax2.set_xlabel("Latent Index", fontsize=12)
        ax2.set_ylabel("Decoder Weight L2 Norm", fontsize=12)
        if include_forcings:
            ax2.set_title("Latent Usage\n(Forcing latents shown for reference)", fontsize=14)
        else:
            ax2.set_title("SLP Latent Usage\n(Forcing latents excluded from obs decoder)", fontsize=14)
        ax2.set_xticks(range(len(latent_labels)))
        ax2.set_xticklabels(latent_labels, rotation=45, ha="right", fontsize=10)
        ax2.grid(axis="y", alpha=0.3)
        if include_forcings:
            legend_patches = [
                Patch(facecolor=type_colors[name], label=name)
                for name in ["SLP", "CO2", "Aerosol"]
                if name in latent_types
            ]
            ax2.legend(handles=legend_patches, loc="upper right", fontsize=9)

        # Log latent norms
        logger.info(f"Latent norms: {latent_norms}")
        if use_forced_latents and include_forcings:
            logger.info(f"Included forcing latents in plot for reference ({n_co2} CO2, {n_aerosol} aerosol)")
        elif use_forced_latents:
            logger.info(f"Note: Forcing latent columns ({n_co2} CO2, {n_aerosol} aerosol) excluded from obs decoder")

        fig.tight_layout()

        if plot_through_time:
            fname = f"decoder_connectivity_{iteration}.png"
        else:
            fname = "decoder_connectivity.png"

        plt.savefig(path / fname, dpi=150)
        plt.close()
        logger.info(f"Saved decoder connectivity heatmap to {fname}")

    def plot_precip_effective_patterns(self, learner, path, iteration: int = 0, plot_through_time: bool = True):
        """
        Compare the rainfall pattern the model ACTUALLY produces against the truth.

        The head computes ``rain = z_slp @ L.T @ W_P``, so the quantity with physical
        meaning is the composed map ``E = L.T @ W_P`` — rainfall per unit of each SLP mode.
        Scoring ``L`` on its own was only fair while ``W_P`` was frozen to the true patterns,
        because then L was the only place structure could live. With W_P learned the model
        can split the same correct answer between the two however it likes, so a low L score
        no longer means a bad model and a high one no longer means a good one. E is invariant
        to that split.

        Also reports whether the rainfall map is spatially FLAT — the known failure mode
        here is collapsing to "the same rain everywhere", which scores deceptively well
        because the constant already matches the true mean.
        """
        from scipy.optimize import linear_sum_assignment

        path = Path(path)
        inner = getattr(getattr(learner, "model", None), "module", getattr(learner, "model", None))
        head = getattr(inner, "precip_head", None)
        L_gt = getattr(getattr(learner, "datamodule", None), "gt_precip_link_coeffs", None)
        w_p_gt = getattr(getattr(learner, "datamodule", None), "precip_w", None)
        if head is None or L_gt is None or w_p_gt is None:
            logger.info("[precip effective] head or GT artefacts missing — skipping")
            return
        lat, lon = int(learner.lat), int(learner.lon)

        e_learned = head.L.detach().cpu().numpy().T @ head.w_p_flat.detach().cpu().numpy()  # (n_slp, spatial)
        w_p_gt_flat = np.asarray(w_p_gt).reshape(np.asarray(w_p_gt).shape[0], -1)
        e_gt = np.asarray(L_gt).T @ w_p_gt_flat  # (n_slp_gt, spatial)

        # The model's SLP latents come out in an arbitrary order, so align on the climate
        # decoder before comparing rows — otherwise correct patterns score as wrong.
        modes_gt = getattr(getattr(learner, "datamodule", None), "savar_gt_modes", None)
        n = min(e_learned.shape[0], e_gt.shape[0])
        order = list(range(n))
        if modes_gt is not None:
            try:
                # autoencoder.w is a ParameterList (one decoder per variable), not a tensor.
                w_c = inner.autoencoder.w[0].detach().cpu().numpy()  # (spatial, n_climate)
                g = np.asarray(modes_gt)[:n].reshape(n, -1)
                g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
                i2 = w_c[:, :n] / (np.linalg.norm(w_c[:, :n], axis=0, keepdims=True) + 1e-12)
                _, order = linear_sum_assignment(-np.abs(g @ i2))
                order = list(order)
            except Exception as exc:  # pragma: no cover - diagnostic must not break training
                logger.warning("[precip effective] alignment failed, plotting unaligned: %s", exc)

        corrs = []
        for k in range(n):
            a, b = e_learned[order[k]], e_gt[k]
            ac, bc = a - a.mean(), b - b.mean()
            d = float(np.linalg.norm(ac) * np.linalg.norm(bc))
            corrs.append(float(np.dot(ac, bc) / d) if d > 0 else float("nan"))
        # Flatness: how much of the map is structure rather than a constant offset.
        flat = float(np.abs(e_learned).std() / (np.abs(e_learned).mean() + 1e-12))
        logger.info(
            "[precip effective] per-SLP-mode |corr| with GT: %s | mean %.3f | spatial-variation ratio %.3f%s",
            np.round(np.abs(corrs), 3),
            float(np.nanmean(np.abs(corrs))),
            flat,
            "  <-- FLAT, the constant-rainfall trap" if flat < 0.2 else "",
        )

        fig, axs = plt.subplots(2, n, figsize=(3.4 * n, 7.0), layout="constrained", squeeze=False)
        for k in range(n):
            for row, (grid, lbl) in enumerate(((e_gt[k], "ground truth"), (e_learned[order[k]], "learned"))):
                g2 = grid.reshape(lat, lon)
                m = float(np.abs(g2).max()) or 1.0
                im = axs[row][k].imshow(g2, cmap="BrBG", vmin=-m, vmax=m, aspect="equal")
                axs[row][k].set_title(
                    f"SLP mode {k} — {lbl}" + (f"\n|corr| {abs(corrs[k]):.2f}" if row else ""), fontsize=10
                )
                fig.colorbar(im, ax=axs[row][k], shrink=0.8)
        fig.suptitle(
            "Rainfall produced per SLP mode (L @ W_P composed) — learned vs truth"
            + (f", iteration {iteration}" if plot_through_time else ""),
            fontsize=14,
        )
        fname = f"precip_effective_patterns_{iteration}.png" if plot_through_time else "precip_effective_patterns.png"
        fig.savefig(path / fname, format="png", bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved precip effective-pattern comparison to %s", fname)

    def plot_precip_L_matrices(self, L_learned, L_gt, path, thresh: float = 0.05, trainer=None):
        """
        Permute L_learned to GT order, plot, and (if alignment is reliable) compute metrics.

        Permutation is computed here — not by the caller — so that SHD/precision/recall/ row_corrs are only reported
        when the underlying spatial-cosine match passes a quality gate. When the gate fails, we plot the unpermuted view
        with a warning and skip metrics (since they'd reflect a meaningless column ordering).
        """
        from scipy.optimize import linear_sum_assignment

        path = Path(path)
        MIN_COS_FOR_MATCH = 0.3

        n_climate_inf = L_learned.shape[1]
        n_gt = L_gt.shape[1]
        n_match = min(n_climate_inf, n_gt)
        L_gt_match = L_gt[:, :n_match]

        L_to_plot = np.array(L_learned, copy=True)
        title_suffix = " (learned, no permutation)"
        alignment_ok = False
        match_cos = None

        # Cosine match needs spatial templates of the model's climate decoder, so we
        # need the trainer. Without it (or without modes_gt) we just plot unpermuted.
        modes_gt = getattr(getattr(trainer, "datamodule", None), "savar_gt_modes", None) if trainer else None
        if trainer is not None and modes_gt is not None:
            inner = getattr(trainer.model, "module", trainer.model)
            ae = inner.autoencoder
            lat = trainer.lat
            lon = trainer.lon
            # autoencoder.w is a ParameterList (one decoder per variable), not a stacked
            # tensor — `ae.w.detach()` raises AttributeError. The caller wraps this in a
            # try/except that only logs a warning, so every real run has silently produced
            # NO precip plots since w became a ParameterList; standalone calls with
            # trainer=None skipped this branch and looked fine, which hid it.
            climate_w = ae.w[0].detach().cpu().numpy()[:, :n_climate_inf]
            modes_inf = climate_w.T.reshape(n_climate_inf, lat, lon)

            gt_flat = modes_gt[:n_gt].reshape(n_gt, -1)
            inf_flat = modes_inf.reshape(n_climate_inf, -1)
            gt_norm = np.linalg.norm(gt_flat, axis=1, keepdims=True) + 1e-12
            inf_norm = np.linalg.norm(inf_flat, axis=1, keepdims=True) + 1e-12
            cos = (gt_flat / gt_norm) @ (inf_flat / inf_norm).T  # (n_gt, n_climate_inf)
            row_ind, col_ind = linear_sum_assignment(-np.abs(cos))
            match_cos = np.array([cos[r, c] for r, c in zip(row_ind, col_ind)])
            min_cos = float(np.abs(match_cos).min())

            if min_cos < MIN_COS_FOR_MATCH:
                logger.warning(
                    "[PrecipHead L plot] alignment rejected: min |cos|=%.3f < %.3f. "
                    "Match cosines: %s. Plotting unpermuted; skipping SHD/precision/recall.",
                    min_cos,
                    MIN_COS_FOR_MATCH,
                    [f"{c:+.2f}" for c in match_cos.tolist()],
                )
            else:
                logger.info(
                    "[PrecipHead L plot] alignment OK: match cosines %s (min=%.3f)",
                    [f"{c:+.2f}" for c in match_cos.tolist()],
                    min_cos,
                )
                perm = np.empty(n_match, dtype=int)
                signs = np.ones(n_match)
                for r, c in zip(row_ind, col_ind):
                    perm[r] = c
                    signs[r] = 1.0 if cos[r, c] >= 0 else -1.0
                L_to_plot = L_learned[:, perm[:n_match]] * signs[None, :]
                title_suffix = " (aligned to GT)"
                alignment_ok = True

        # The learned latents are identifiable only up to scale, so |L_learned| can be
        # orders of magnitude smaller (or larger) than |L_gt| while having the SAME
        # structure. A shared colour scale then renders the smaller matrix flat/empty.
        # Give each panel its OWN symmetric scale (structure-visible), print the true
        # absmax in each title (magnitude gap stays explicit, not hidden), and show the
        # third panel as the structural residual after rescaling learned -> GT norm.
        gt_absmax = float(np.abs(L_gt_match).max()) or 1.0
        learned_absmax = float(np.abs(L_to_plot).max()) or 1.0
        gt_fro = float(np.linalg.norm(L_gt_match)) + 1e-12
        learned_fro = float(np.linalg.norm(L_to_plot)) + 1e-12
        L_rescaled = L_to_plot * (gt_fro / learned_fro)  # match GT overall magnitude for a fair diff
        diff_mat = L_rescaled - L_gt_match if alignment_ok else None

        panels = [
            (L_gt_match, f"L_gt (max {gt_absmax:.3g})", gt_absmax),
            (L_to_plot, f"L_learned{title_suffix}\nmax {learned_absmax:.3g} — own scale", learned_absmax),
            (
                diff_mat,
                f"L_rescaled − L_gt\n(learned ×{gt_fro / learned_fro:.1f} to GT norm)" if alignment_ok else None,
                gt_absmax,
            ),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, (mat, title, panel_max) in zip(axes, panels):
            if mat is None:
                ax.axis("off")
                ax.set_title("diff skipped — no alignment", fontsize=10)
                continue
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-panel_max, vmax=panel_max)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("z_W (SLP latent)")
            ax.set_ylabel("z_P (precip latent)")
            # Adaptive numeric format so small-magnitude matrices don't all print "0.00".
            cell_fmt = "{:.2f}" if panel_max >= 0.1 else "{:.1e}"
            for r in range(mat.shape[0]):
                for c in range(mat.shape[1]):
                    ax.text(
                        c,
                        r,
                        cell_fmt.format(mat[r, c]),
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if abs(mat[r, c]) > 0.5 * panel_max else "black",
                    )
            plt.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(path / "precip_L_matrices.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved precip_L_matrices.png")

        # Scale-invariant edge cut: a fraction of the learned matrix's OWN absmax, not
        # an absolute value tuned to GT scale (latents are identifiable only up to
        # scale). Used for both the reported metrics and the thresholded plot below.
        rel_frac = 0.15
        learned_cut = rel_frac * (float(np.abs(L_to_plot).max()) or 1.0)

        # Metrics — only when alignment passed the quality gate.
        if alignment_ok and L_to_plot.shape == L_gt_match.shape:
            learned_edges_metric = (np.abs(L_to_plot) > learned_cut).astype(int)
            gt_edges_metric = (np.abs(L_gt_match) > 0).astype(int)
            tp = int(((learned_edges_metric == 1) & (gt_edges_metric == 1)).sum())
            fp = int(((learned_edges_metric == 1) & (gt_edges_metric == 0)).sum())
            fn = int(((learned_edges_metric == 0) & (gt_edges_metric == 1)).sum())
            shd = int((learned_edges_metric != gt_edges_metric).sum())
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            row_corrs = []
            for k in range(L_to_plot.shape[0]):
                a = L_to_plot[k]
                b = L_gt_match[k]
                if a.std() > 0 and b.std() > 0:
                    row_corrs.append(float(np.corrcoef(a, b)[0, 1]))
                else:
                    row_corrs.append(float("nan"))
            logger.info(
                "[PrecipHead] graph recovery: SHD=%d precision=%.3f recall=%.3f row_corrs=%s",
                shd,
                precision,
                recall,
                [f"{c:+.2f}" for c in row_corrs],
            )

        learned_edges = (np.abs(L_to_plot) > learned_cut).astype(int)
        gt_edges = (np.abs(L_gt_match) > 0).astype(int)
        diff = learned_edges - gt_edges  # +1 = FP, −1 = FN
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, mat, title, cmap, vlim in zip(
            axes,
            [gt_edges, learned_edges, diff],
            ["GT edges", f"Learned edges (|L| > {rel_frac:.0%}·max)", "diff (+FP / −FN)"],
            ["Greys", "Greys", "RdBu_r"],
            [(0, 1), (0, 1), (-1, 1)],
        ):
            im = ax.imshow(mat, cmap=cmap, vmin=vlim[0], vmax=vlim[1])
            ax.set_title(title)
            ax.set_xlabel("z_W")
            ax.set_ylabel("z_P")
            plt.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(path / "precip_L_thresholded.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved precip_L_thresholded.png")

    def plot_precip_reconstruction(self, learner, datamodule, lat: int, lon: int, path, n_show: int = 4):
        """
        Run one validation batch through the model and plot GT pr vs predicted pr.

        Requires ``learner.model`` to have a PrecipHead and the datamodule to expose
        ``gt_precip`` in its batches. Plot is skipped (with a warning) if either is missing.
        """
        path = Path(path)
        inner = getattr(learner.model, "module", learner.model)
        if getattr(inner, "precip_head", None) is None:
            logger.warning("plot_precip_reconstruction: model has no precip_head; skipping.")
            return

        was_training = learner.model.training
        learner.model.eval()
        try:
            device = next(inner.parameters()).device
            with torch.no_grad():
                batch = next(iter(datamodule.val_dataloader()))
                if isinstance(batch, dict):
                    x_b = batch["x"].to(device)
                    y_b = batch["y"].to(device)
                    y_co2_b = batch.get("co2_forcing", None)
                    y_aer_b = batch.get("aerosol_forcing", None)
                    if y_co2_b is not None:
                        y_co2_b = y_co2_b.to(device)
                    if y_aer_b is not None:
                        y_aer_b = y_aer_b.to(device)
                    gt_pr_b = batch.get("gt_precip", None)
                else:
                    logger.warning("plot_precip_reconstruction: tuple batch has no gt_precip; skipping.")
                    return

                if gt_pr_b is None:
                    logger.warning("plot_precip_reconstruction: batch missing gt_precip; skipping.")
                    return

                n_climate = getattr(inner, "n_climate_latents", inner.d_z)
                y_target = y_b[:, 0]
                _z, q_mu_y, _q_std = inner.encode(x_b, y_target, y_co2=y_co2_b, y_aerosol=y_aer_b)
                z_w_target = q_mu_y[:, :n_climate]  # q_mu_y is flat (b, n_total); var 0 (SLP) starts at offset 0
                # PrecipHead returns (z_p, pr_pred_or_mu, k_or_none, loss_or_none). The v2
                # Gamma branch is only taken when z_t IS PASSED — calling it without z_t fell
                # through to the legacy branch and returned the raw PRE-softplus logits, not
                # the predicted mean, so the panels could show negative rainfall and the
                # comment here claimed otherwise. Pass the Temp latents so mu = softplus(...)
                # is what gets plotted.
                z_t_target = None
                _n_temp = getattr(inner, "n_climate_per_var", [None, 0])[1] if inner.d > 1 else 0
                if _n_temp:
                    _o1 = inner.offsets[1]
                    z_t_target = q_mu_y[:, _o1 : _o1 + _n_temp]
                _z_p, pr_pred, _k, _loss = inner.precip_head(z_w_target, z_t=z_t_target)
                pr_pred_2d = pr_pred.cpu().numpy().reshape(-1, lat, lon)
                gt_pr_2d = gt_pr_b.cpu().numpy().reshape(-1, lat, lon)

            n_show = min(n_show, pr_pred_2d.shape[0])
            vmax_snap = float(np.abs(gt_pr_2d[:n_show]).max())
            n_batch = gt_pr_2d.shape[0]

            # Per-pixel variance and correlation over the validation batch.
            # Stationary z_W → temporal mean ≈ 0, so variance/corr are the right summaries.
            gt_var = gt_pr_2d.var(axis=0)
            pred_var = pr_pred_2d.var(axis=0)
            vmax_var = float(max(gt_var.max(), pred_var.max(), 1e-12))

            gt_centered = gt_pr_2d - gt_pr_2d.mean(axis=0, keepdims=True)
            pred_centered = pr_pred_2d - pr_pred_2d.mean(axis=0, keepdims=True)
            num = (gt_centered * pred_centered).mean(axis=0)
            denom = gt_centered.std(axis=0) * pred_centered.std(axis=0) + 1e-12
            corr_map = num / denom  # (lat, lon), in [-1, 1]

            fig, axes = plt.subplots(n_show + 2, 3, figsize=(9, 3 * (n_show + 2)))

            # Row 0 — variance maps (signal lives at high-variance pixels)
            for j, (img, title) in enumerate(
                [(gt_var, "GT var"), (pred_var, "pred var"), (pred_var - gt_var, "pred − GT var")]
            ):
                if j < 2:
                    im = axes[0, j].imshow(img, cmap="viridis", vmin=0, vmax=vmax_var)
                else:
                    im = axes[0, j].imshow(img, cmap="RdBu_r", vmin=-vmax_var, vmax=vmax_var)
                axes[0, j].set_title(f"batch var (n={n_batch}) | {title}")
                axes[0, j].axis("off")
                plt.colorbar(im, ax=axes[0, j], fraction=0.046)

            # Row 1 — per-pixel correlation (model tracks dynamics where corr ≈ 1)
            im = axes[1, 0].imshow(corr_map, cmap="RdBu_r", vmin=-1, vmax=1)
            axes[1, 0].set_title(f"per-pixel corr(GT, pred)  mean={corr_map.mean():.2f}")
            axes[1, 0].axis("off")
            plt.colorbar(im, ax=axes[1, 0], fraction=0.046)
            im = axes[1, 1].imshow(np.abs(corr_map), cmap="magma", vmin=0, vmax=1)
            axes[1, 1].set_title("|corr|")
            axes[1, 1].axis("off")
            plt.colorbar(im, ax=axes[1, 1], fraction=0.046)
            axes[1, 2].axis("off")

            # Rows 2+: per-sample snapshots (noisy single-timestep view)
            for i in range(n_show):
                for j, (img, title) in enumerate(
                    [(gt_pr_2d[i], "GT pr"), (pr_pred_2d[i], "pred pr"), (pr_pred_2d[i] - gt_pr_2d[i], "residual")]
                ):
                    im = axes[i + 2, j].imshow(img, cmap="RdBu_r", vmin=-vmax_snap, vmax=vmax_snap)
                    axes[i + 2, j].set_title(f"sample {i} | {title}")
                    axes[i + 2, j].axis("off")
                    plt.colorbar(im, ax=axes[i + 2, j], fraction=0.046)

            fig.tight_layout()
            fig.savefig(path / "precip_reconstruction.png", dpi=100, bbox_inches="tight")
            plt.close(fig)
            logger.info(
                "Saved precip_reconstruction.png (variance + corr + %d snapshots; mean |corr|=%.3f)",
                n_show,
                float(np.abs(corr_map).mean()),
            )
        finally:
            if was_training:
                learner.model.train()

    def plot_adjacency_matrix_savar(
        self,
        learner,
        mat1: np.ndarray,
        mat2: np.ndarray,
        modes_gt,
        modes_inferred,
        path,
        name_suffix: str,
        no_gt: bool = False,
        iteration: int = 0,
        plot_through_time: bool = True,
    ):
        """
        Plot adjacency matrices for SAVAR runs after aligning inferred modes with the ground truth.

        Uses spatial proximity of mode centroids to find the optimal permutation before plotting. Fully self-contained —
        does not delegate to Plotter.plot_adjacency_matrix.
        """
        effective_no_gt = no_gt or mat2 is None
        lat = getattr(learner, "lat", None)
        lon = getattr(learner, "lon", None)
        tau = mat1.shape[0]

        mat1_to_plot = np.array(mat1, copy=True)

        # Permute learned adjacency to align with ground-truth modes.
        # Hungarian on signed spatial-cosine over the model's full climate latents — if
        # there are more model climate latents than GT modes (spare background latent),
        # the best n_gt-of-n_inf assignment wins and the spare is moved to the end so
        # the GT-aligned slots are first.
        if (
            not effective_no_gt
            and lat is not None
            and lon is not None
            and modes_gt is not None
            and modes_inferred is not None
        ):
            from scipy.optimize import linear_sum_assignment

            mi = np.squeeze(modes_inferred)
            # Dual-channel (d=2): align on the SLP (var-0) decoder block only; the
            # Temp block keeps identity ordering via the existing unmatched-latents
            # path below (they're appended after the matched climate permutation).
            if mi.ndim == 3:
                mi = mi[0]
            n_gt = modes_gt.shape[0]
            d_total = mat1_to_plot.shape[1]
            # Get the model's actual climate-latent count (rows that are climate).
            model = getattr(learner, "model", None)
            inner = getattr(model, "module", model) if model is not None else None
            if inner is not None:
                n_climate_model = getattr(inner, "n_climate_latents", inner.d_z)
            else:
                n_climate_model = min(n_gt, d_total)
            n_climate_model = min(n_climate_model, d_total)

            # Reshape mi to (n_climate_inf, lat, lon) for cosine matching.
            mi_climate = mi[..., :n_climate_model]
            modes_inf_2d = mi_climate.reshape(lat, lon, n_climate_model).transpose(2, 0, 1)

            gt_flat = modes_gt[:n_gt].reshape(n_gt, -1)
            inf_flat = modes_inf_2d.reshape(n_climate_model, -1)
            gt_norm = np.linalg.norm(gt_flat, axis=1, keepdims=True) + 1e-12
            inf_norm = np.linalg.norm(inf_flat, axis=1, keepdims=True) + 1e-12
            cos = (gt_flat / gt_norm) @ (inf_flat / inf_norm).T  # (n_gt, n_climate_model)
            row_ind, col_ind = linear_sum_assignment(-np.abs(cos))
            match_cos = np.array([cos[r, c] for r, c in zip(row_ind, col_ind)])

            # Quality gate: if any match is below threshold, the alignment is unreliable
            # (Hungarian forces a full bijection even when modes don't actually correspond).
            # In that case fall back to identity ordering and log loudly so the comparison
            # plot doesn't silently mislabel which learned mode "looks like" which GT mode.
            MIN_COS_FOR_MATCH = 0.3
            min_cos = float(np.abs(match_cos).min())
            if min_cos < MIN_COS_FOR_MATCH:
                logger.warning(
                    "[adjacency permute] alignment rejected: min |cos|=%.3f < %.3f. "
                    "Per-GT match cosines: %s. Plotting WITHOUT permutation (learned axes "
                    "in model order). Verify learned modes look like GT before trusting diff.",
                    min_cos,
                    MIN_COS_FOR_MATCH,
                    [f"{c:+.2f}" for c in match_cos.tolist()],
                )
            else:
                logger.info(
                    "[adjacency permute] match cosines: %s (min=%.3f, all > %.2f)",
                    [f"{c:+.2f}" for c in match_cos.tolist()],
                    min_cos,
                    MIN_COS_FOR_MATCH,
                )
                matched_inf = col_ind.tolist()
                unmatched_inf = [c for c in range(n_climate_model) if c not in matched_inf]
                climate_perm = matched_inf + unmatched_inf  # length n_climate_model
                tail_perm = list(range(n_climate_model, d_total))
                # Dual-channel: the tail latents are the Temp variable's block, not
                # forcing latents. Permute them to GT temp-mode order too — otherwise
                # the SLP->Temp (green) and Temp->Temp blocks display shifted by the
                # spare-latent offset, making a correct L_TW look wrong.
                blocks = getattr(self, "_var_blocks", None)
                gt_temp_modes = getattr(learner, "gt_temp_modes", None)
                if blocks and gt_temp_modes is not None and modes_inferred is not None:
                    # The Temp block is the tail of the (ragged) flat axis: it has
                    # n_temp = d_total - n_climate_model latents (NOT the canonical d_z,
                    # which would over-index a ragged mask where n_temp < d_z).
                    n_temp = d_total - n_climate_model
                    inner = getattr(getattr(learner, "model", None), "module", getattr(learner, "model", None))
                    w_dec = inner.autoencoder.get_w_decoder().detach().cpu().numpy()
                    if w_dec.shape[0] >= 2 and n_temp > 0:  # (d, d_x, d_z_padded)
                        temp_cols = w_dec[1][:, :n_temp]  # (d_x, n_temp) — real temp columns only
                        n_t = gt_temp_modes.shape[0]
                        perm, _signs, _mc, _ok = hungarian_align_modes(gt_temp_modes.reshape(n_t, -1), temp_cols.T)
                        matched_t = perm.tolist()
                        unmatched_t = [c for c in range(n_temp) if c not in matched_t]
                        temp_perm = matched_t + unmatched_t
                        tail_perm = [n_climate_model + t for t in temp_perm]
                full_perm = list(climate_perm) + tail_perm
                mat1_to_plot = mat1_to_plot[:, full_perm, :][:, :, full_perm]

        # Prepare ground truth adjacency matrix
        forcing_indices = getattr(learner, "forcing_indices", None)
        mat2_aligned = None
        if not effective_no_gt:
            mat2_aligned = np.array(mat2, copy=True)
            if mat2_aligned.ndim == 2:
                mat2_aligned = mat2_aligned[None, ...]
            if mat2_aligned.shape[0] != tau:
                if mat2_aligned.shape[0] == 1:
                    mat2_aligned = np.repeat(mat2_aligned, tau, axis=0)
                else:
                    mat2_aligned = mat2_aligned[:tau]
            target_d = mat1_to_plot.shape[1]
            if mat2_aligned.shape[1] != target_d or mat2_aligned.shape[2] != target_d:
                resized = np.zeros((tau, target_d, target_d), dtype=mat2_aligned.dtype)
                min_d = min(target_d, mat2_aligned.shape[1], mat2_aligned.shape[2])
                resized[:, :min_d, :min_d] = mat2_aligned[:, :min_d, :min_d]
                mat2_aligned = resized

        # Dual-channel: record the per-variable latent-block layout so the
        # renderer can colour/label edges by which variable they belong to.
        inner_m = getattr(learner, "model", None)
        inner_m = getattr(inner_m, "module", inner_m)
        if inner_m is not None and getattr(inner_m, "dual_channel", False):
            # Record the TRUE per-variable counts. inner_m.d_z is the canonical/max
            # count; under ragged Tier 3 the flat axis is sum(d_z_per_var), so using
            # the scalar here produced phantom latents in the labels.
            dzpv = getattr(inner_m, "d_z_per_var", None) or [inner_m.d_z] * inner_m.d
            self._var_blocks = {"n_vars": inner_m.d, "d_z_per_var": list(dzpv), "names": ["SLP", "Temp"]}
        else:
            self._var_blocks = None

        # Create figure and plot
        # Size the figure to the grid: tau columns, up to 3 rows (learned/GT/diff),
        # plus a reserved strip at the bottom for the legend. The default figure is
        # far too small for a tau x 3 grid of matrices with readable tick labels.
        n_grid_rows = 1 if effective_no_gt else 3
        fig = plt.figure(
            figsize=(max(2.6 * tau, 10), 2.5 * n_grid_rows + 1.1),
            constrained_layout=True,
        )
        fig.suptitle("Adjacency matrices: learned vs ground-truth", fontsize=13)

        if tau == 1:
            self._plot_adjacency_single_time(fig, mat1_to_plot, mat2_aligned, effective_no_gt, forcing_indices)
        else:
            self._plot_adjacency_through_time(fig, mat1_to_plot, mat2_aligned, effective_no_gt, tau, forcing_indices)

        if plot_through_time:
            fname = f"adjacency_{name_suffix}_{iteration}.png"
        else:
            fname = f"adjacency_{name_suffix}.png"

        # bbox_inches="tight" expands the saved canvas to include the fig.legend
        # placed below the axes (constrained_layout does not manage fig-level
        # legends, so without this the patches are clipped into the tick labels).
        plt.savefig(path / fname, format="png", bbox_inches="tight")
        plt.close()

    # --- Dual-channel adjacency rendering -----------------------------------
    # Edge colour encodes the (source variable -> target variable) block, so it
    # is immediately visible which edges are within-variable dynamics, which are
    # the causal cross-variable link, and which are anti-causal (GT-empty).
    VAR_BLOCK_COLOURS = {
        ("SLP", "SLP"): (0.16, 0.47, 0.84),  # blue   — SLP AR dynamics
        ("SLP", "Temp"): (0.08, 0.54, 0.38),  # green  — SLP -> Temp (the causal link)
        ("Temp", "Temp"): (0.73, 0.49, 0.00),  # amber  — Temp AR self-links
        ("Temp", "SLP"): (0.85, 0.20, 0.20),  # red    — anti-causal, GT is empty
    }

    @staticmethod
    def _block_offsets(d_z_per_var):
        """Cumulative start index of each variable's latent block: [0, c0, c0+c1, ...]."""
        offs = [0]
        for c in d_z_per_var:
            offs.append(offs[-1] + c)
        return offs

    def _block_of(self, idx, d_z_per_var, names):
        """
        Return the variable name owning flat latent index ``idx``.

        Ragged-aware: with per-variable counts (e.g. [9, 5]) the blocks are NOT evenly spaced, so the old ``idx //
        d_z`` (uniform) mislabelled every Temp index and invented latents that do not exist.
        """
        offs = self._block_offsets(d_z_per_var)
        for v in range(len(d_z_per_var)):
            if idx < offs[v + 1]:
                return names[min(v, len(names) - 1)]
        return names[-1]

    def _create_block_colored_adjacency(self, mat, d_z_per_var, names):
        """
        RGB image of a joint adjacency, each cell tinted by its variable block.

        White = no edge; saturation scales with edge strength, so a strong anti-causal edge is a vivid red and a weak
        one is a pale red.
        """
        n = mat.shape[0]
        rgb = np.ones((n, mat.shape[1], 3))
        for r in range(n):
            tgt = self._block_of(r, d_z_per_var, names)
            for c in range(mat.shape[1]):
                srcv = self._block_of(c, d_z_per_var, names)
                strength = float(np.clip(abs(mat[r, c]), 0.0, 1.0))
                if strength <= 1e-3:
                    continue
                base = np.array(self.VAR_BLOCK_COLOURS[(srcv, tgt)])
                rgb[r, c] = 1.0 - strength * (1.0 - base)
        return rgb

    def _annotate_var_blocks(self, ax, d_z_per_var, names, show_y):
        """
        Tick labels (W0.., T0..) coloured by variable + block divider lines.

        Ragged-aware. The old version assumed a uniform d_z: it drew ``d_z * n_vars`` ticks (18 for [9,5]) on an axis
        that is only ``sum(d_z_per_var)`` wide (14), and numbered each block by ``i % d_z`` — so a [9,5] run showed
        phantom T5..T8 latents and a misplaced divider.
        """
        offs = self._block_offsets(d_z_per_var)
        n_total = offs[-1]
        prefixes = {"SLP": "W", "Temp": "T"}
        labels, colours = [], []
        for i in range(n_total):
            v_idx = next(v for v in range(len(d_z_per_var)) if i < offs[v + 1])
            v = names[min(v_idx, len(names) - 1)]
            labels.append(f"{prefixes.get(v, v[0])}{i - offs[v_idx]}")
            colours.append(self.VAR_BLOCK_COLOURS[(v, v)])
        ax.set_xticks(range(n_total))
        ax.set_xticklabels(labels, fontsize=6, rotation=0)
        for tick, col in zip(ax.get_xticklabels(), colours):
            tick.set_color(col)
            tick.set_fontweight("bold")
        if show_y:
            ax.set_yticks(range(n_total))
            ax.set_yticklabels(labels, fontsize=6)
            for tick, col in zip(ax.get_yticklabels(), colours):
                tick.set_color(col)
                tick.set_fontweight("bold")
        else:
            ax.set_yticks([])
        # Thick dividers between variable blocks (at the true ragged boundaries)
        for b in range(1, len(d_z_per_var)):
            ax.axvline(x=offs[b] - 0.5, color="black", linewidth=1.6)
            ax.axhline(y=offs[b] - 0.5, color="black", linewidth=1.6)

    def _plot_adjacency_through_time(self, fig, mat1, mat2_aligned, effective_no_gt, tau, forcing_indices=None):
        """Variable-block-aware adjacency rendering (falls back to the base class)."""
        blocks = getattr(self, "_var_blocks", None)
        if not blocks:
            return super()._plot_adjacency_through_time(fig, mat1, mat2_aligned, effective_no_gt, tau, forcing_indices)

        d_z_per_var, names = blocks["d_z_per_var"], blocks["names"]
        subfig_names = ["Learned", "Ground truth", "Difference (learned − GT)"]
        nrows = 1 if effective_no_gt else 3
        subfigs = fig.subfigures(nrows=nrows, ncols=1)

        for row in range(nrows):
            subfig = subfigs if nrows == 1 else subfigs[row]
            subfig.suptitle(subfig_names[row], fontsize=10)
            axes = subfig.subplots(nrows=1, ncols=tau)
            axes = np.atleast_1d(axes)
            for i in range(tau):
                ax = axes[i]
                ax.set_title(f"t−{i+1}", fontsize=9)
                mat_idx = tau - i - 1
                if row == 0:
                    ax.imshow(
                        self._create_block_colored_adjacency(mat1[mat_idx], d_z_per_var, names),
                        aspect="auto",
                        interpolation="nearest",
                    )
                elif row == 1 and mat2_aligned is not None:
                    ax.imshow(
                        self._create_block_colored_adjacency(mat2_aligned[mat_idx], d_z_per_var, names),
                        aspect="auto",
                        interpolation="nearest",
                    )
                elif row == 2 and mat2_aligned is not None:
                    n = min(mat1[mat_idx].shape[0], mat2_aligned[mat_idx].shape[0])
                    ax.imshow(
                        mat1[mat_idx][:n, :n] - mat2_aligned[mat_idx][:n, :n],
                        aspect="auto",
                        interpolation="nearest",
                        vmin=-1,
                        vmax=1,
                        cmap="RdBu_r",
                    )
                self._annotate_var_blocks(ax, d_z_per_var, names, show_y=(i == 0))

        legend_elements = [
            Patch(
                facecolor=self.VAR_BLOCK_COLOURS[("SLP", "SLP")], edgecolor="black", label="SLP → SLP  (AR dynamics)"
            ),
            Patch(
                facecolor=self.VAR_BLOCK_COLOURS[("SLP", "Temp")], edgecolor="black", label="SLP → Temp  (causal link)"
            ),
            Patch(
                facecolor=self.VAR_BLOCK_COLOURS[("Temp", "Temp")], edgecolor="black", label="Temp → Temp  (L_TT, AR)"
            ),
            Patch(
                facecolor=self.VAR_BLOCK_COLOURS[("Temp", "SLP")],
                edgecolor="black",
                label="Temp → SLP  (anti-causal: GT empty)",
            ),
        ]
        # Legend inside the bottom margin the figsize reserves for it. A negative
        # bbox_to_anchor gets clipped under constrained_layout (the previous cause
        # of the missing colour patches); anchoring just above the bottom edge with
        # the subfigures already leaving room keeps the four patches visible.
        fig.legend(
            handles=legend_elements,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=4,
            fontsize=9,
            framealpha=0.95,
            title="rows = target,  cols = source        W* = SLP latents,  T* = Temp latents",
            title_fontsize=9,
        )

    def plot_original_savar(self, data, lat, lon, path):
        """
        Create an animated GIF of the original SAVAR data over time.

        Args:
            data: SAVAR data of shape (n_modes, spatial_resolution, time) or similar
            lat: Latitude dimension
            lon: Longitude dimension
            path: Save path for the GIF
        """
        logger.info(f"Creating SAVAR original data animation - data shape: {data.shape}")

        # Get the dimensions
        time_steps = data.shape[1]
        data_reshaped = data.T.reshape((time_steps, lat, lon))

        # Calculate the average over the time axis
        avg_data = np.mean(data_reshaped, axis=0)

        # Determine the global min and max from the averaged data for consistent color scaling
        vmin = np.min(avg_data)
        vmax = np.max(avg_data)

        fig, ax = plt.subplots(figsize=(lon / 10, lat / 10))
        cax = ax.imshow(data_reshaped[0], aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)

        def animate(i):
            cax.set_data(data_reshaped[i])
            ax.set_title(f"SAVAR Original Data - Time step: {i+1}/{time_steps}")
            return (cax,)

        # Create an animation (first 100 timesteps to keep file size reasonable)
        n_frames = min(100, time_steps)
        ani = animation.FuncAnimation(fig, animate, frames=n_frames, blit=False)

        # Save the animation as a GIF
        ani.save(path, writer="pillow", fps=10)
        plt.close()

        logger.info(f"Saved SAVAR original data animation to {path}")

    def compute_snr_metrics(self, signal_data: np.ndarray, noise_data: np.ndarray) -> dict:
        """
        Compute signal-to-noise ratio metrics.

        Args:
            signal_data: Signal component (spatial, time)
            noise_data: Noise component (spatial, time)

        Returns:
            Dictionary with SNR metrics
        """
        # Compute standard deviations
        signal_std = np.std(signal_data)
        noise_std = np.std(noise_data)

        # SNR by standard deviation
        snr_std = signal_std / noise_std if noise_std > 0 else np.inf

        # SNR in dB
        snr_db = 10 * np.log10(snr_std) if snr_std > 0 else -np.inf

        # Amplitude-based SNR (max range)
        signal_range = signal_data.max() - signal_data.min()
        noise_range = noise_data.max() - noise_data.min()
        snr_amplitude = signal_range / noise_range if noise_range > 0 else np.inf

        # Root mean square
        signal_rms = np.sqrt(np.mean(signal_data**2))
        noise_rms = np.sqrt(np.mean(noise_data**2))
        snr_rms = signal_rms / noise_rms if noise_rms > 0 else np.inf

        return {
            "signal_std": signal_std,
            "noise_std": noise_std,
            "snr_std": snr_std,
            "snr_db": snr_db,
            "signal_range": signal_range,
            "noise_range": noise_range,
            "snr_amplitude": snr_amplitude,
            "signal_rms": signal_rms,
            "noise_rms": noise_rms,
            "snr_rms": snr_rms,
        }

    def plot_savar_data_noise_ranges(
        self,
        savar_data: np.ndarray,
        noise_data: Optional[np.ndarray],
        path: Path,
        title: str = "SAVAR data",
    ) -> None:
        """
        Plot data field range and noise field range over time, similar to signal-to-noise diagnostics.

        Creates a filled area plot showing the min-max range of data values and noise values
        across spatial dimensions at each time step.

        Args:
            savar_data: Climate data of shape (spatial, time)
            noise_data: Noise data of shape (spatial, time) or None
            path: Save directory path
            title: Title prefix for the plot
        """
        logger.info(f"Plotting data/noise field ranges for {title}")
        logger.info(f"  savar_data shape: {savar_data.shape}")
        logger.info(f"  noise_data: {noise_data is not None}")
        if noise_data is not None:
            logger.info(f"  noise_data shape: {noise_data.shape}")

        spatial_dim, time_len = savar_data.shape

        # Compute min/max range across spatial dimension at each time step
        data_min = savar_data.min(axis=0)
        data_max = savar_data.max(axis=0)
        time_axis = np.arange(time_len)

        fig, ax = plt.subplots(figsize=(14, 5))

        # Plot data field range
        ax.fill_between(time_axis, data_min, data_max, color="steelblue", alpha=0.7, label="data field range")

        # Plot noise field range if available and compute SNR
        snr_text = ""
        if noise_data is not None:
            logger.info("  → Plotting noise field range")
            noise_min = noise_data.min(axis=0)
            noise_max = noise_data.max(axis=0)
            ax.fill_between(time_axis, noise_min, noise_max, color="sandybrown", alpha=0.7, label="noise field range")

            # Compute SNR metrics
            snr_metrics = self.compute_snr_metrics(savar_data, noise_data)
            logger.info(f"  → SNR (std): {snr_metrics['snr_std']:.3f} ({snr_metrics['snr_db']:.2f} dB)")
            logger.info(f"  → Signal std: {snr_metrics['signal_std']:.4f}, Noise std: {snr_metrics['noise_std']:.4f}")
            logger.info(f"  → SNR (amplitude): {snr_metrics['snr_amplitude']:.3f}")

            # Create SNR annotation text
            snr_text = (
                f"SNR: {snr_metrics['snr_std']:.2f} ({snr_metrics['snr_db']:.1f} dB)\n"
                f"Signal std: {snr_metrics['signal_std']:.4f}  |  Noise std: {snr_metrics['noise_std']:.4f}"
            )
        else:
            logger.warning("  → Noise data is None, skipping noise plot")

        ax.set_xlabel("Time step", fontsize=12)
        ax.set_ylabel("Value", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="upper right", fontsize=11)
        ax.grid(alpha=0.3)

        # Add SNR text box if available
        if snr_text:
            ax.text(
                0.02,
                0.02,
                snr_text,
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment="bottom",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
            )

        fig.tight_layout()
        filename = f"{title.lower().replace(' ', '_')}_field_ranges.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename}")

    def plot_savar_signal_noise_decomposition(
        self,
        savar_data: np.ndarray,
        deterministic_component: Optional[np.ndarray],
        noise_component: Optional[np.ndarray],
        path: Path,
        linearity: str = "linear",
        poly_degrees: Optional[List[int]] = None,
    ) -> None:
        """
        Create separate plots for linear/nonlinear/polynomial components showing data vs noise ranges.

        This mimics the style of the reference plots showing signal-to-noise characteristics
        for different data types.

        Args:
            savar_data: Full SAVAR climate data (spatial, time)
            deterministic_component: Deterministic signal component (spatial, time) or None
            noise_component: Noise component (spatial, time) or None
            path: Save directory path
            linearity: Type of data ("linear", "nonlinear", "polynomial")
            poly_degrees: List of polynomial degrees if linearity is "polynomial"
        """
        logger.info(f"Creating SAVAR signal-noise decomposition plots (linearity={linearity})")

        # Determine title prefix based on linearity type
        if linearity == "linear":
            data_type = "Linear data"
        elif linearity == "nonlinear":
            data_type = "Nonlinear data"
        elif linearity == "polynomial":
            if poly_degrees:
                deg_str = ",".join(map(str, poly_degrees))
                data_type = f"Polynomial data (degrees {deg_str})"
            else:
                data_type = "Polynomial data"
        else:
            data_type = f"{linearity.capitalize()} data"

        # Plot 1: Full data range
        self.plot_savar_data_noise_ranges(
            savar_data=savar_data,
            noise_data=noise_component,
            path=path,
            title=data_type,
        )

        # Plot 2: If we have deterministic component, plot it separately
        if deterministic_component is not None:
            self.plot_savar_data_noise_ranges(
                savar_data=deterministic_component,
                noise_data=noise_component,
                path=path,
                title=f"{data_type} - Deterministic Component",
            )

            # Plot 3: Residual (data - deterministic) vs noise
            residual = savar_data - deterministic_component
            self.plot_savar_data_noise_ranges(
                savar_data=residual,
                noise_data=noise_component,
                path=path,
                title=f"{data_type} - Residual",
            )

        logger.info(f"Completed SAVAR signal-noise decomposition plots for {data_type}")

    # =========================================================================
    # FORCING DIAGNOSTIC PLOTS - Global Correlation Analysis
    # =========================================================================

    # needs to be edited, gotta ask julien again how he wants it
    def plot_correlation_heatmap_over_time(
        self,
        forcing: np.ndarray,
        climate: np.ndarray,
        forcing_name: str,
        window_size: int,
        path: Path,
    ) -> None:
        """
        Plot sliding window correlation between forcing and climate over time.

        Args:
            forcing: Forcing data of shape (spatial, time) or (time,)
            climate: Climate data of shape (spatial, time)
            forcing_name: Name of forcing
            window_size: Size of sliding window
            path: Save path
        """
        logger.info(f"Computing sliding window correlation for {forcing_name}")

        # Ensure forcing and climate have matching time dimensions
        time_forcing = forcing.shape[-1]
        time_climate = climate.shape[-1]
        if time_forcing != time_climate:
            min_time = min(time_forcing, time_climate)
            logger.warning(
                f"Time dimension mismatch: forcing has {time_forcing} timesteps, "
                f"climate has {time_climate} timesteps. Trimming both to {min_time}."
            )
            forcing = forcing[..., :min_time]
            climate = climate[..., :min_time]

        # Aggregate spatially
        forcing_ts = forcing.mean(axis=0) if forcing.ndim == 2 else forcing
        climate_ts = climate.mean(axis=0) if climate.ndim == 2 else climate

        time_len = len(forcing_ts)
        n_windows = time_len - window_size + 1

        if n_windows < 10:
            logger.warning(f"Too few windows ({n_windows}), skipping correlation heatmap")
            return

        # Compute correlation in sliding windows
        correlations = []
        window_centers = []

        for i in range(n_windows):
            window_forcing = forcing_ts[i : i + window_size]
            window_climate = climate_ts[i : i + window_size]
            corr = np.corrcoef(window_forcing, window_climate)[0, 1]
            correlations.append(corr)
            window_centers.append(i + window_size // 2)

        correlations = np.array(correlations)
        window_centers = np.array(window_centers)

        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        color = "tab:red" if forcing_name == "CO2" else "tab:blue"

        # Top: forcing and climate time series
        ax1_twin = ax1.twinx()
        ax1.plot(np.arange(time_len), forcing_ts, color=color, linewidth=1, label=f"{forcing_name}", alpha=0.8)
        ax1_twin.plot(np.arange(time_len), climate_ts, color="green", linewidth=1, label="Climate", alpha=0.8)
        ax1.set_ylabel(f"{forcing_name} (normalized)", color=color)
        ax1_twin.set_ylabel("Climate (normalized)", color="green")
        ax1.legend(loc="upper left")
        ax1_twin.legend(loc="upper right")
        ax1.set_title(f"{forcing_name} and Climate Time Series", fontsize=12)

        # Bottom: sliding window correlation
        ax2.fill_between(window_centers, 0, correlations, where=(correlations > 0), color="green", alpha=0.5)
        ax2.fill_between(window_centers, 0, correlations, where=(correlations < 0), color="red", alpha=0.5)
        ax2.plot(window_centers, correlations, color="black", linewidth=1)
        ax2.axhline(y=0, color="gray", linestyle="-", linewidth=0.5)
        ax2.set_xlabel("Time step", fontsize=12)
        ax2.set_ylabel(f"Correlation (window={window_size})", fontsize=12)
        ax2.set_title(f"Sliding Window Correlation: {forcing_name} vs Climate", fontsize=12)
        ax2.set_ylim(-1, 1)
        ax2.grid(alpha=0.3)

        fig.tight_layout()
        filename = f"{forcing_name.lower()}_correlation_over_time.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename}")

    # =========================================================================
    # FORCING DIAGNOSTIC PLOTS - Spatial Correlation Analysis
    # =========================================================================

    def plot_pointwise_correlation_map(
        self,
        forcing: np.ndarray,
        climate: np.ndarray,
        forcing_name: str,
        lat: int,
        lon: int,
        path: Path,
        lag: int = 0,
    ) -> None:
        """
        Plot correlation between forcing and climate at each grid point.

        Args:
            forcing: Forcing data (spatial, time) or (time,) - will broadcast if 1D
            climate: Climate data (spatial, time)
            forcing_name: Name of forcing
            lat, lon: Grid dimensions
            path: Save path
            lag: Time lag to apply (positive = forcing leads)
        """
        logger.info(f"Computing pointwise correlation map for {forcing_name} (lag={lag})")

        # Ensure forcing and climate have matching time dimensions
        time_forcing = forcing.shape[-1]
        time_climate = climate.shape[-1]
        if time_forcing != time_climate:
            min_time = min(time_forcing, time_climate)
            logger.warning(
                f"Time dimension mismatch: forcing has {time_forcing} timesteps, "
                f"climate has {time_climate} timesteps. Trimming both to {min_time}."
            )
            forcing = forcing[..., :min_time]
            climate = climate[..., :min_time]

        spatial_size = lat * lon

        # Handle forcing shape
        if forcing.ndim == 1:
            # Broadcast 1D forcing to all spatial points
            forcing_broadcast = np.tile(forcing, (spatial_size, 1))
        else:
            forcing_broadcast = forcing

        # Apply lag
        if lag > 0:
            forcing_aligned = forcing_broadcast[:, lag:]
            climate_aligned = climate[:, :-lag]
        elif lag < 0:
            forcing_aligned = forcing_broadcast[:, :lag]
            climate_aligned = climate[:, -lag:]
        else:
            forcing_aligned = forcing_broadcast
            climate_aligned = climate

        # Compute correlation at each spatial point
        correlations = np.zeros(spatial_size)
        for i in range(spatial_size):
            f = forcing_aligned[i] if forcing_aligned.ndim == 2 else forcing_aligned
            c = climate_aligned[i]
            if np.std(f) > 1e-10 and np.std(c) > 1e-10:
                correlations[i] = np.corrcoef(f, c)[0, 1]
            else:
                correlations[i] = 0

        # Reshape to grid
        corr_map = correlations.reshape(lat, lon)

        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(corr_map, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xlabel("Longitude index", fontsize=12)
        ax.set_ylabel("Latitude index", fontsize=12)
        lag_str = f" (lag={lag})" if lag != 0 else ""
        ax.set_title(f"Pointwise Correlation: {forcing_name} vs Climate{lag_str}", fontsize=14)
        fig.colorbar(im, ax=ax, label="Correlation")

        # Add statistics
        mean_corr = np.nanmean(corr_map)
        max_corr = np.nanmax(np.abs(corr_map))
        ax.text(
            0.02,
            0.98,
            f"Mean: {mean_corr:.3f}\nMax |r|: {max_corr:.3f}",
            transform=ax.transAxes,
            verticalalignment="top",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        fig.tight_layout()
        filename = f"{forcing_name.lower()}_pointwise_correlation_lag{lag}.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename} (mean r={mean_corr:.3f})")

    # =========================================================================
    # FORCING DIAGNOSTIC PLOTS - Joint Animations
    # =========================================================================

    def plot_joint_forcing_climate_animation(
        self,
        co2_forcing: Optional[np.ndarray],
        aerosol_forcing: Optional[np.ndarray],
        climate: np.ndarray,
        lat: int,
        lon: int,
        path: Path,
        max_frames: int = 200,
    ) -> None:
        """
        Create side-by-side animation of forcing fields and climate field.

        Args:
            co2_forcing: CO2 forcing (spatial, time) or None
            aerosol_forcing: Aerosol forcing (spatial, time) or None
            climate: Climate data (spatial, time)
            lat, lon: Grid dimensions
            path: Save path
            max_frames: Maximum number of frames
        """
        logger.info("Creating joint forcing-climate animation")

        # Ensure forcing and climate have matching time dimensions
        time_climate = climate.shape[-1]
        if co2_forcing is not None:
            time_co2 = co2_forcing.shape[-1]
            if time_co2 != time_climate:
                min_time = min(time_co2, time_climate)
                logger.warning(
                    f"Time dimension mismatch: CO2 forcing has {time_co2} timesteps, "
                    f"climate has {time_climate} timesteps. Trimming both to {min_time}."
                )
                co2_forcing = co2_forcing[..., :min_time]
                climate = climate[..., :min_time]
                time_climate = min_time

        if aerosol_forcing is not None:
            time_aerosol = aerosol_forcing.shape[-1]
            if time_aerosol != time_climate:
                min_time = min(time_aerosol, time_climate)
                logger.warning(
                    f"Time dimension mismatch: aerosol forcing has {time_aerosol} timesteps, "
                    f"climate has {time_climate} timesteps. Trimming both to {min_time}."
                )
                aerosol_forcing = aerosol_forcing[..., :min_time]
                climate = climate[..., :min_time]

        time_len = climate.shape[1]
        frame_stride = max(1, time_len // max_frames)
        frame_indices = np.arange(0, time_len, frame_stride, dtype=int)

        # Reshape data
        climate_reshaped = climate.T.reshape(time_len, lat, lon)

        # Determine number of columns
        n_cols = 1  # Climate is always shown
        forcings_to_plot = []
        if co2_forcing is not None:
            co2_reshaped = co2_forcing.T.reshape(time_len, lat, lon)
            forcings_to_plot.append(("CO2", co2_reshaped, "Reds"))
            n_cols += 1
        if aerosol_forcing is not None:
            aerosol_reshaped = aerosol_forcing.T.reshape(time_len, lat, lon)
            forcings_to_plot.append(("Aerosol", aerosol_reshaped, "Blues"))
            n_cols += 1

        # Create figure
        fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4))
        if n_cols == 1:
            axes = [axes]

        # Initialize images
        images = []
        for idx, (name, data, cmap) in enumerate(forcings_to_plot):
            vmin, vmax = data.min(), data.max()
            if vmin == vmax:
                vmax = vmin + 1e-6
            im = axes[idx].imshow(data[0], cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", animated=True)
            axes[idx].set_title(f"{name} (t=0)")
            axes[idx].set_xlabel("Lon")
            axes[idx].set_ylabel("Lat")
            fig.colorbar(im, ax=axes[idx], shrink=0.8)
            images.append((im, name, data))

        # Climate
        climate_vmin, climate_vmax = climate_reshaped.min(), climate_reshaped.max()
        climate_im = axes[-1].imshow(
            climate_reshaped[0], cmap="RdBu_r", vmin=climate_vmin, vmax=climate_vmax, aspect="auto", animated=True
        )
        axes[-1].set_title("Climate (t=0)")
        axes[-1].set_xlabel("Lon")
        fig.colorbar(climate_im, ax=axes[-1], shrink=0.8)

        def update(frame_idx):
            t = frame_indices[frame_idx]
            for im, name, data in images:
                im.set_array(data[t])
            climate_im.set_array(climate_reshaped[t])
            for idx, (name, _, _) in enumerate(forcings_to_plot):
                axes[idx].set_title(f"{name} (t={t})")
            axes[-1].set_title(f"Climate (t={t})")
            return [im for im, _, _ in images] + [climate_im]

        anim = animation.FuncAnimation(fig, update, frames=len(frame_indices), interval=100, blit=True)
        writer = animation.PillowWriter(fps=10)
        filename = "joint_forcing_climate.gif"
        anim.save(path / filename, writer=writer)
        plt.close(fig)
        logger.info(f"Saved {filename}")

    # =========================================================================
    # FORCING DIAGNOSTIC PLOTS - Variance Attribution
    # =========================================================================

    # rescale this vertically - variance difference too big?
    def plot_variance_explained_by_forcing(
        self,
        co2_forcing: Optional[np.ndarray],
        aerosol_forcing: Optional[np.ndarray],
        climate: np.ndarray,
        lat: int,
        lon: int,
        path: Path,
        window_size: int = 100,
    ) -> None:
        """
        Plot R² of forcing → climate regression over time (sliding window).

        Args:
            co2_forcing: CO2 forcing (spatial, time) or None
            aerosol_forcing: Aerosol forcing (spatial, time) or None
            climate: Climate data (spatial, time)
            lat, lon: Grid dimensions
            path: Save path
            window_size: Sliding window size
        """
        logger.info("Computing variance explained by forcings over time")

        # Ensure forcing and climate have matching time dimensions
        time_climate = climate.shape[-1]
        if co2_forcing is not None:
            time_co2 = co2_forcing.shape[-1]
            if time_co2 != time_climate:
                min_time = min(time_co2, time_climate)
                logger.warning(
                    f"Time dimension mismatch: CO2 forcing has {time_co2} timesteps, "
                    f"climate has {time_climate} timesteps. Trimming both to {min_time}."
                )
                co2_forcing = co2_forcing[..., :min_time]
                climate = climate[..., :min_time]
                time_climate = min_time

        if aerosol_forcing is not None:
            time_aerosol = aerosol_forcing.shape[-1]
            if time_aerosol != time_climate:
                min_time = min(time_aerosol, time_climate)
                logger.warning(
                    f"Time dimension mismatch: aerosol forcing has {time_aerosol} timesteps, "
                    f"climate has {time_climate} timesteps. Trimming both to {min_time}."
                )
                aerosol_forcing = aerosol_forcing[..., :min_time]
                climate = climate[..., :min_time]

        # Spatially average
        climate_ts = climate.mean(axis=0)
        time_len = len(climate_ts)
        n_windows = time_len - window_size + 1

        if n_windows < 10:
            logger.warning("Too few windows for variance explained plot")
            return

        window_centers = np.arange(window_size // 2, time_len - window_size // 2 + 1)

        results = {}

        # Process each forcing
        forcings = []
        if co2_forcing is not None:
            forcings.append(("CO2", co2_forcing.mean(axis=0) if co2_forcing.ndim == 2 else co2_forcing, "tab:red"))
        if aerosol_forcing is not None:
            forcings.append(
                ("Aerosol", aerosol_forcing.mean(axis=0) if aerosol_forcing.ndim == 2 else aerosol_forcing, "tab:blue")
            )

        for name, forcing_ts, color in forcings:
            r2_values = []
            for i in range(n_windows):
                window_forcing = forcing_ts[i : i + window_size]
                window_climate = climate_ts[i : i + window_size]

                # Simple linear regression R²
                corr = np.corrcoef(window_forcing, window_climate)[0, 1]
                r2 = corr**2
                r2_values.append(r2)

            results[name] = (np.array(r2_values), color)

        # Combined model (if both forcings available)
        if len(forcings) == 2:
            r2_combined = []
            f1_ts = forcings[0][1]
            f2_ts = forcings[1][1]

            for i in range(n_windows):
                w_f1 = f1_ts[i : i + window_size]
                w_f2 = f2_ts[i : i + window_size]
                w_climate = climate_ts[i : i + window_size]

                # Multiple regression: climate = a*f1 + b*f2 + c
                X = np.column_stack([w_f1, w_f2, np.ones(window_size)])
                try:
                    coeffs, residuals, rank, s = np.linalg.lstsq(X, w_climate, rcond=None)
                    y_pred = X @ coeffs
                    ss_res = np.sum((w_climate - y_pred) ** 2)
                    ss_tot = np.sum((w_climate - w_climate.mean()) ** 2)
                    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
                except Exception:
                    r2 = 0
                r2_combined.append(r2)

            results["Combined"] = (np.array(r2_combined), "green")

        # Plot
        fig, ax = plt.subplots(figsize=(14, 6))

        for name, (r2_vals, color) in results.items():
            linestyle = "-" if name != "Combined" else "--"
            ax.plot(window_centers, r2_vals, color=color, linewidth=2, label=f"{name} R²", linestyle=linestyle)

        ax.set_xlabel("Time step (window center)", fontsize=12)
        ax.set_ylabel("Variance Explained (R²)", fontsize=12)
        ax.set_title(f"Variance Explained by Forcings Over Time (window={window_size})", fontsize=14)
        ax.set_ylim(0, 1)
        ax.legend(loc="best")
        ax.grid(alpha=0.3)

        fig.tight_layout()
        filename = "variance_explained_over_time.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename}")

    def plot_forcing_attribution_summary(
        self,
        co2_forcing: Optional[np.ndarray],
        aerosol_forcing: Optional[np.ndarray],
        climate: np.ndarray,
        path: Path,
    ) -> None:
        """
        Create summary bar chart of variance explained by CO2, aerosol, and internal variability.

        Args:
            co2_forcing: CO2 forcing (spatial, time) or None
            aerosol_forcing: Aerosol forcing (spatial, time) or None
            climate: Climate data (spatial, time)
            path: Save path
        """
        logger.info("Creating forcing attribution summary")

        # Ensure forcing and climate have matching time dimensions
        time_climate = climate.shape[-1]
        if co2_forcing is not None:
            time_co2 = co2_forcing.shape[-1]
            if time_co2 != time_climate:
                min_time = min(time_co2, time_climate)
                logger.warning(
                    f"Time dimension mismatch: CO2 forcing has {time_co2} timesteps, "
                    f"climate has {time_climate} timesteps. Trimming both to {min_time}."
                )
                co2_forcing = co2_forcing[..., :min_time]
                climate = climate[..., :min_time]
                time_climate = min_time

        if aerosol_forcing is not None:
            time_aerosol = aerosol_forcing.shape[-1]
            if time_aerosol != time_climate:
                min_time = min(time_aerosol, time_climate)
                logger.warning(
                    f"Time dimension mismatch: aerosol forcing has {time_aerosol} timesteps, "
                    f"climate has {time_climate} timesteps. Trimming both to {min_time}."
                )
                aerosol_forcing = aerosol_forcing[..., :min_time]
                climate = climate[..., :min_time]

        # Spatially average
        climate_ts = climate.mean(axis=0)
        _ = np.var(climate_ts)

        # Build feature matrix
        features = []
        feature_names = []
        feature_colors = []

        if co2_forcing is not None:
            co2_ts = co2_forcing.mean(axis=0) if co2_forcing.ndim == 2 else co2_forcing
            features.append(co2_ts)
            feature_names.append("CO2")
            feature_colors.append("tab:red")

        if aerosol_forcing is not None:
            aerosol_ts = aerosol_forcing.mean(axis=0) if aerosol_forcing.ndim == 2 else aerosol_forcing
            features.append(aerosol_ts)
            feature_names.append("Aerosol")
            feature_colors.append("tab:blue")

        if len(features) == 0:
            logger.warning("No forcing data for attribution summary")
            return

        # Full model R²
        X = np.column_stack(features + [np.ones(len(climate_ts))])
        try:
            coeffs, _, _, _ = np.linalg.lstsq(X, climate_ts, rcond=None)
            y_pred = X @ coeffs
            ss_res = np.sum((climate_ts - y_pred) ** 2)
            ss_tot = np.sum((climate_ts - climate_ts.mean()) ** 2)
            r2_full = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        except Exception:
            r2_full = 0

        # Individual R² (marginal contribution)
        r2_individual = []
        for i, f in enumerate(features):
            corr = np.corrcoef(f, climate_ts)[0, 1]
            r2_individual.append(corr**2)

        # Internal variability = 1 - R²_full
        internal_var = 1 - r2_full

        # Create pie chart and bar chart
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Pie chart
        pie_values = r2_individual + [internal_var]
        pie_labels = feature_names + ["Internal"]
        pie_colors = feature_colors + ["gray"]

        ax1.pie(
            pie_values,
            labels=pie_labels,
            colors=pie_colors,
            autopct="%1.1f%%",
            startangle=90,
            explode=[0.05] * len(pie_values),
        )
        ax1.set_title("Variance Attribution\n(Marginal R²)", fontsize=12)

        # Bar chart
        bar_positions = np.arange(len(feature_names) + 2)
        bar_heights = r2_individual + [r2_full, internal_var]
        bar_labels = feature_names + ["Combined", "Internal"]
        bar_colors = feature_colors + ["green", "gray"]

        ax2.bar(bar_positions, bar_heights, color=bar_colors, alpha=0.7, edgecolor="black")
        ax2.set_xticks(bar_positions)
        ax2.set_xticklabels(bar_labels, rotation=15)
        ax2.set_ylabel("Fraction of Variance", fontsize=11)
        ax2.set_title("Variance Explained by Each Source", fontsize=12)
        ax2.set_ylim(0, 1)
        ax2.grid(axis="y", alpha=0.3)

        # Add values on bars
        for i, h in enumerate(bar_heights):
            ax2.text(i, h + 0.02, f"{h:.2f}", ha="center", fontsize=10)

        fig.suptitle("Forcing Attribution Summary", fontsize=14)
        fig.tight_layout()
        filename = "forcing_attribution_summary.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename} (R²_full={r2_full:.3f})")

    # =========================================================================
    # FORCING DIAGNOSTIC PLOTS - Spectral Analysis
    # =========================================================================

    def plot_phase_relationship(
        self,
        forcing: np.ndarray,
        climate: np.ndarray,
        forcing_name: str,
        path: Path,
        fs: float = 1.0,
        n_dominant_freqs: int = 5,
    ) -> None:
        """
        Plot detailed phase lag analysis between forcing and climate oscillations.

        Extracts dominant frequencies and shows phase lags with interpretation (leading/lagging).

        Args:
            forcing: Forcing data (spatial, time) or (time,)
            climate: Climate data (spatial, time)
            forcing_name: Name of forcing
            path: Save path
            fs: Sampling frequency (default 1.0 = 1 sample per timestep)
            n_dominant_freqs: Number of dominant frequencies to highlight
        """
        logger.info(f"Analyzing phase relationship for {forcing_name}")

        # Ensure forcing and climate have matching time dimensions
        time_forcing = forcing.shape[-1]
        time_climate = climate.shape[-1]
        if time_forcing != time_climate:
            min_time = min(time_forcing, time_climate)
            logger.warning(
                f"Time dimension mismatch: forcing has {time_forcing} timesteps, "
                f"climate has {time_climate} timesteps. Trimming both to {min_time}."
            )
            forcing = forcing[..., :min_time]
            climate = climate[..., :min_time]

        # Get time series
        forcing_ts = forcing.mean(axis=0) if forcing.ndim == 2 else forcing
        climate_ts = climate.mean(axis=0)

        # Compute cross-spectrum
        nperseg = min(len(forcing_ts) // 4, 256)
        f, Pxy = signal.csd(forcing_ts, climate_ts, fs=fs, nperseg=nperseg)
        phase = np.angle(Pxy, deg=True)

        # Also compute coherence to identify significant frequencies
        f_coh, Cxy = signal.coherence(forcing_ts, climate_ts, fs=fs, nperseg=nperseg)

        # Find dominant frequencies (high coherence)
        coherence_threshold = 0.3
        significant_mask = Cxy > coherence_threshold
        if not significant_mask.any():
            logger.warning(f"No significant coherence found for {forcing_name}, using top {n_dominant_freqs} peaks")
            dominant_indices = np.argsort(Cxy)[-n_dominant_freqs:]
        else:
            coherent_indices = np.where(significant_mask)[0]
            # Among coherent frequencies, pick top ones by coherence
            coherent_indices_sorted = coherent_indices[np.argsort(Cxy[coherent_indices])[-n_dominant_freqs:]]
            dominant_indices = coherent_indices_sorted

        # Create comprehensive figure
        fig = plt.figure(figsize=(14, 10))
        gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3)

        color = "tab:red" if forcing_name == "CO2" else "tab:blue"

        # Panel 1: Full phase spectrum
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(f, phase, color=color, linewidth=1.5, alpha=0.7)
        ax1.scatter(
            f[dominant_indices],
            phase[dominant_indices],
            s=100,
            c="orange",
            edgecolors="black",
            zorder=10,
            label="Dominant freqs",
        )
        ax1.axhline(y=0, color="gray", linestyle="--", linewidth=1)
        ax1.axhline(y=90, color="green", linestyle=":", linewidth=1, alpha=0.5, label="90° (quadrature)")
        ax1.axhline(y=-90, color="green", linestyle=":", linewidth=1, alpha=0.5)
        ax1.set_xlabel("Frequency", fontsize=11)
        ax1.set_ylabel("Phase (degrees)", fontsize=11)
        ax1.set_title(f"Phase Spectrum: {forcing_name} → Climate", fontsize=13, fontweight="bold")
        ax1.set_ylim(-180, 180)
        ax1.legend(loc="upper right")
        ax1.grid(alpha=0.3)

        # Panel 2: Coherence (for reference)
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.plot(f_coh, Cxy, color=color, linewidth=1.5)
        ax2.scatter(f[dominant_indices], Cxy[dominant_indices], s=100, c="orange", edgecolors="black", zorder=10)
        ax2.axhline(
            y=coherence_threshold, color="gray", linestyle="--", alpha=0.7, label=f"Threshold ({coherence_threshold})"
        )
        ax2.set_xlabel("Frequency", fontsize=11)
        ax2.set_ylabel("Coherence", fontsize=11)
        ax2.set_title("Spectral Coherence", fontsize=12)
        ax2.set_ylim(0, 1)
        ax2.legend(loc="upper right")
        ax2.grid(alpha=0.3)

        # Panel 3: Phase at dominant frequencies (bar chart)
        ax3 = fig.add_subplot(gs[1, 1])
        dominant_freqs = f[dominant_indices]
        dominant_phases = phase[dominant_indices]
        _ = Cxy[dominant_indices]

        colors_bars = [
            "green" if -45 < p < 45 else "orange" if abs(abs(p) - 90) < 45 else "red" for p in dominant_phases
        ]
        ax3.bar(range(len(dominant_indices)), dominant_phases, color=colors_bars, alpha=0.7, edgecolor="black")
        ax3.axhline(y=0, color="black", linestyle="-", linewidth=1)
        ax3.set_xticks(range(len(dominant_indices)))
        ax3.set_xticklabels([f"{freq:.3f}" for freq in dominant_freqs], rotation=45, ha="right")
        ax3.set_xlabel("Frequency", fontsize=11)
        ax3.set_ylabel("Phase (degrees)", fontsize=11)
        ax3.set_title("Phase at Dominant Frequencies", fontsize=12)
        ax3.set_ylim(-180, 180)
        ax3.grid(axis="y", alpha=0.3)

        # Panel 4: Interpretation table
        ax4 = fig.add_subplot(gs[2, :])
        ax4.axis("off")

        # Create interpretation text
        table_data = []
        table_data.append(["Freq", "Period", "Phase", "Coherence", "Interpretation"])
        table_data.append(["-" * 8, "-" * 8, "-" * 8, "-" * 10, "-" * 40])

        for i, idx in enumerate(dominant_indices):
            freq = f[idx]
            period = 1 / freq if freq > 0 else np.inf
            ph = phase[idx]
            coh = Cxy[idx]

            # Interpretation
            if -45 < ph < 45:
                interp = f"In-phase: {forcing_name} and climate move together"
            elif 45 <= ph < 135:
                interp = f"{forcing_name} leads climate by ~1/4 period"
            elif ph >= 135 or ph <= -135:
                interp = f"Anti-phase: {forcing_name} and climate opposite"
            else:  # -135 < ph <= -45
                interp = f"{forcing_name} lags climate by ~1/4 period"

            table_data.append(
                [
                    f"{freq:.4f}",
                    f"{period:.1f}" if period != np.inf else "∞",
                    f"{ph:.1f}°",
                    f"{coh:.3f}",
                    interp,
                ]
            )

        # Render table
        table = ax4.table(
            cellText=table_data,
            cellLoc="left",
            loc="center",
            colWidths=[0.12, 0.12, 0.12, 0.14, 0.5],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)

        # Style header row
        for i in range(5):
            cell = table[(0, i)]
            cell.set_facecolor("#4CAF50")
            cell.set_text_props(weight="bold", color="white")

        fig.suptitle(f"Phase Relationship Analysis: {forcing_name} ↔ Climate", fontsize=15, fontweight="bold")
        filename = f"{forcing_name.lower()}_phase_relationship.png"
        fig.savefig(path / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved {filename}")

    # =========================================================================
    # FORCING DIAGNOSTIC PLOTS - Tigramite Transfer Entropy
    # =========================================================================

    def plot_transfer_entropy_matrix(
        self,
        co2_latent: Optional[np.ndarray],
        aerosol_latents: Optional[np.ndarray],
        climate_modes: np.ndarray,
        path: Path,
        tau_max: int = 5,
        significance_level: float = 0.05,
    ) -> None:
        """
        Compute and visualize transfer entropy from forcings to climate modes using Tigramite.

        Args:
            co2_latent: CO2 latent trajectory (time,) or None
            aerosol_latents: Aerosol latent trajectories (n_aerosol, time) or None
            climate_modes: Climate mode trajectories (n_modes, time)
            path: Save path
            tau_max: Maximum time lag for PCMCI
            significance_level: Significance level for link detection
        """
        if not TIGRAMITE_AVAILABLE:
            logger.warning("Tigramite not available, skipping transfer entropy analysis")
            return

        logger.info("Computing transfer entropy using Tigramite PCMCI")

        # Build data array (n_vars, time)
        var_list = []
        var_names = []

        # Add forcing latents
        if co2_latent is not None:
            if co2_latent.ndim == 1:
                var_list.append(co2_latent)
                var_names.append("CO2")
            else:
                for i in range(co2_latent.shape[0]):
                    var_list.append(co2_latent[i])
                    var_names.append(f"CO2_{i}")

        if aerosol_latents is not None:
            if aerosol_latents.ndim == 1:
                var_list.append(aerosol_latents)
                var_names.append("Aero")
            else:
                for i in range(aerosol_latents.shape[0]):
                    var_list.append(aerosol_latents[i])
                    var_names.append(f"A{i}")

        # Add climate modes
        if climate_modes.ndim == 1:
            var_list.append(climate_modes)
            var_names.append("M0")
        else:
            for i in range(climate_modes.shape[0]):
                var_list.append(climate_modes[i])
                var_names.append(f"M{i}")

        if len(var_list) < 2:
            logger.warning("Need at least 2 variables for transfer entropy")
            return

        # Stack into (time, n_vars) array for tigramite
        data_array = np.column_stack(var_list)

        # Create tigramite dataframe
        dataframe = pp.DataFrame(data_array, var_names=var_names)

        # Run PCMCI with partial correlation test
        parcorr = ParCorr(significance="analytic")
        pcmci = PCMCI(dataframe=dataframe, cond_ind_test=parcorr, verbosity=0)

        try:
            results = pcmci.run_pcmci(tau_max=tau_max, pc_alpha=significance_level)
        except Exception as e:
            logger.error(f"PCMCI failed: {e}")
            return

        # Extract link matrix
        q_matrix = pcmci.get_corrected_pvalues(p_matrix=results["p_matrix"], fdr_method="fdr_bh")
        link_matrix = np.where(q_matrix < significance_level, results["val_matrix"], 0)

        # Create custom visualization
        n_vars = len(var_names)
        n_forcing = (1 if co2_latent is not None else 0) + (
            aerosol_latents.shape[0]
            if aerosol_latents is not None and aerosol_latents.ndim > 1
            else (1 if aerosol_latents is not None else 0)
        )

        # Summary: forcing → climate links (sum over lags)
        forcing_to_climate = np.zeros((n_forcing, n_vars - n_forcing))
        for i in range(n_forcing):
            for j in range(n_forcing, n_vars):
                # Sum absolute link strengths over all lags
                forcing_to_climate[i, j - n_forcing] = np.sum(np.abs(link_matrix[i, j, :]))

        # Plot heatmap
        fig, ax = plt.subplots(figsize=(10, 6))

        forcing_names = var_names[:n_forcing]
        climate_names = var_names[n_forcing:]

        im = ax.imshow(forcing_to_climate, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(climate_names)))
        ax.set_yticks(range(len(forcing_names)))
        ax.set_xticklabels(climate_names, rotation=45, ha="right")
        ax.set_yticklabels(forcing_names)
        ax.set_xlabel("Climate Modes", fontsize=12)
        ax.set_ylabel("Forcing Latents", fontsize=12)
        ax.set_title(f"Causal Influence: Forcings → Climate (PCMCI, τ_max={tau_max})", fontsize=14)

        # Add values
        for i in range(len(forcing_names)):
            for j in range(len(climate_names)):
                val = forcing_to_climate[i, j]
                color = "white" if val > forcing_to_climate.max() / 2 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=9)

        fig.colorbar(im, ax=ax, label="Summed |link strength|")
        fig.tight_layout()
        filename = "transfer_entropy_matrix.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename}")

        # Also save Tigramite's built-in graph plot
        try:
            fig, ax = plt.subplots(figsize=(12, 8))
            tp.plot_graph(
                val_matrix=results["val_matrix"],
                graph=results["graph"],
                var_names=var_names,
                link_colorbar_label="Cross-MCI",
                node_colorbar_label="Auto-MCI",
                fig_ax=(fig, ax),
            )
            filename_graph = "tigramite_causal_graph.png"
            fig.savefig(path / filename_graph, dpi=150)
            plt.close(fig)
            logger.info(f"Saved {filename_graph}")
        except Exception as e:
            logger.warning(f"Could not save Tigramite graph plot: {e}")

    def plot_mutual_information_matrix(
        self,
        co2_latent: Optional[np.ndarray],
        aerosol_latents: Optional[np.ndarray],
        climate_modes: np.ndarray,
        path: Path,
        n_bins: int = 20,
    ) -> None:
        """
        Compute and visualize mutual information between forcing latents and climate modes.

        Args:
            co2_latent: CO2 latent trajectory (time,) or None
            aerosol_latents: Aerosol latent trajectories (n_aerosol, time) or None
            climate_modes: Climate mode trajectories (n_modes, time)
            path: Save path
            n_bins: Number of bins for histogram-based MI estimation
        """
        logger.info("Computing mutual information matrix")

        # Build variable lists
        forcing_list = []
        forcing_names = []

        if co2_latent is not None:
            if co2_latent.ndim == 1:
                forcing_list.append(co2_latent)
                forcing_names.append("CO2")
            else:
                for i in range(co2_latent.shape[0]):
                    forcing_list.append(co2_latent[i])
                    forcing_names.append(f"CO2_{i}")

        if aerosol_latents is not None:
            if aerosol_latents.ndim == 1:
                forcing_list.append(aerosol_latents)
                forcing_names.append("Aero")
            else:
                for i in range(aerosol_latents.shape[0]):
                    forcing_list.append(aerosol_latents[i])
                    forcing_names.append(f"A{i}")

        climate_list = []
        climate_names = []
        if climate_modes.ndim == 1:
            climate_list.append(climate_modes)
            climate_names.append("M0")
        else:
            for i in range(climate_modes.shape[0]):
                climate_list.append(climate_modes[i])
                climate_names.append(f"M{i}")

        if len(forcing_list) == 0 or len(climate_list) == 0:
            logger.warning("Need forcing and climate variables for MI computation")
            return

        # Compute MI matrix (forcing × climate)
        mi_matrix = np.zeros((len(forcing_list), len(climate_list)))

        for i, f_var in enumerate(forcing_list):
            for j, c_var in enumerate(climate_list):
                # Mutual information using histogram method
                # MI(X,Y) = H(X) + H(Y) - H(X,Y)
                # Where H is entropy
                c_xy, _, _ = np.histogram2d(f_var, c_var, bins=n_bins)
                c_x = np.histogram(f_var, bins=n_bins)[0]
                c_y = np.histogram(c_var, bins=n_bins)[0]

                # Normalize to probabilities
                p_xy = c_xy / np.sum(c_xy)
                p_x = c_x / np.sum(c_x)
                p_y = c_y / np.sum(c_y)

                # Compute entropies (ignore zero probabilities)
                h_x = -np.sum(p_x[p_x > 0] * np.log2(p_x[p_x > 0]))
                h_y = -np.sum(p_y[p_y > 0] * np.log2(p_y[p_y > 0]))
                h_xy = -np.sum(p_xy[p_xy > 0] * np.log2(p_xy[p_xy > 0]))

                mi_matrix[i, j] = h_x + h_y - h_xy

        # Plot heatmap
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(mi_matrix, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(climate_names)))
        ax.set_yticks(range(len(forcing_names)))
        ax.set_xticklabels(climate_names, rotation=45, ha="right")
        ax.set_yticklabels(forcing_names)
        ax.set_xlabel("Climate Modes", fontsize=12)
        ax.set_ylabel("Forcing Latents", fontsize=12)
        ax.set_title("Mutual Information: Forcings ↔ Climate", fontsize=14)

        # Add values
        for i in range(len(forcing_names)):
            for j in range(len(climate_names)):
                val = mi_matrix[i, j]
                color = "white" if val > mi_matrix.max() / 2 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=9)

        fig.colorbar(im, ax=ax, label="MI (bits)")
        fig.tight_layout()
        filename = "mutual_information_matrix.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename} (mean MI={np.mean(mi_matrix):.3f} bits)")

    def plot_conditional_correlation_network(
        self,
        co2_latent: Optional[np.ndarray],
        aerosol_latents: Optional[np.ndarray],
        climate_modes: np.ndarray,
        path: Path,
        threshold: float = 0.2,
    ) -> None:
        """
        Plot network graph showing partial correlations to distinguish direct vs indirect effects.

        Args:
            co2_latent: CO2 latent trajectory (time,) or None
            aerosol_latents: Aerosol latent trajectories (n_aerosol, time) or None
            climate_modes: Climate mode trajectories (n_modes, time)
            path: Save path
            threshold: Minimum absolute partial correlation to display
        """
        logger.info("Computing conditional correlation network")

        # Build data array
        var_list = []
        var_names = []
        var_types = []  # 'forcing' or 'climate'

        if co2_latent is not None:
            if co2_latent.ndim == 1:
                var_list.append(co2_latent)
                var_names.append("CO2")
                var_types.append("forcing")
            else:
                for i in range(co2_latent.shape[0]):
                    var_list.append(co2_latent[i])
                    var_names.append(f"CO2_{i}")
                    var_types.append("forcing")

        if aerosol_latents is not None:
            if aerosol_latents.ndim == 1:
                var_list.append(aerosol_latents)
                var_names.append("Aero")
                var_types.append("forcing")
            else:
                for i in range(aerosol_latents.shape[0]):
                    var_list.append(aerosol_latents[i])
                    var_names.append(f"A{i}")
                    var_types.append("forcing")

        if climate_modes.ndim == 1:
            var_list.append(climate_modes)
            var_names.append("M0")
            var_types.append("climate")
        else:
            for i in range(climate_modes.shape[0]):
                var_list.append(climate_modes[i])
                var_names.append(f"M{i}")
                var_types.append("climate")

        if len(var_list) < 2:
            logger.warning("Need at least 2 variables for correlation network")
            return

        # Stack into array (time, n_vars)
        data_array = np.column_stack(var_list)
        n_vars = len(var_list)

        # Compute correlation matrix
        corr_matrix = np.corrcoef(data_array.T)

        # Compute partial correlations (simple inverse covariance method)
        # Partial corr: -cov_inv[i,j] / sqrt(cov_inv[i,i] * cov_inv[j,j])
        try:
            precision = np.linalg.inv(corr_matrix + 1e-6 * np.eye(n_vars))
            partial_corr = np.zeros((n_vars, n_vars))
            for i in range(n_vars):
                for j in range(n_vars):
                    if i != j:
                        partial_corr[i, j] = -precision[i, j] / np.sqrt(precision[i, i] * precision[j, j])
        except np.linalg.LinAlgError:
            logger.warning("Could not compute partial correlations, using regular correlations")
            partial_corr = corr_matrix

        # Create network visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

        # Plot 1: Heatmap of partial correlations
        im1 = ax1.imshow(partial_corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax1.set_xticks(range(n_vars))
        ax1.set_yticks(range(n_vars))
        ax1.set_xticklabels(var_names, rotation=45, ha="right")
        ax1.set_yticklabels(var_names)
        ax1.set_title("Partial Correlation Matrix", fontsize=14)
        fig.colorbar(im1, ax=ax1, label="Partial Correlation")

        # Plot 2: Network graph (simple circular layout)
        ax2.set_xlim(-1.5, 1.5)
        ax2.set_ylim(-1.5, 1.5)
        ax2.set_aspect("equal")
        ax2.axis("off")
        ax2.set_title(f"Correlation Network (|r| > {threshold})", fontsize=14)

        # Node positions (circular layout)
        angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False)
        positions = np.column_stack([np.cos(angles), np.sin(angles)])

        # Draw edges (links above threshold)
        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                pc = partial_corr[i, j]
                if abs(pc) > threshold:
                    x_vals = [positions[i, 0], positions[j, 0]]
                    y_vals = [positions[i, 1], positions[j, 1]]
                    color = "red" if pc > 0 else "blue"
                    width = abs(pc) * 3
                    ax2.plot(x_vals, y_vals, color=color, linewidth=width, alpha=0.6)

        # Draw nodes
        for i, (name, typ) in enumerate(zip(var_names, var_types)):
            color = "orange" if typ == "forcing" else "lightblue"
            ax2.scatter(positions[i, 0], positions[i, 1], s=500, c=color, edgecolors="black", linewidths=2, zorder=10)
            ax2.text(
                positions[i, 0] * 1.2,
                positions[i, 1] * 1.2,
                name,
                fontsize=11,
                ha="center",
                va="center",
                fontweight="bold",
            )

        # Legend
        from matplotlib.lines import Line2D

        legend_elements = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor="orange", markersize=10, label="Forcing"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="lightblue", markersize=10, label="Climate"),
            Line2D([0], [0], color="red", linewidth=2, label="Positive corr"),
            Line2D([0], [0], color="blue", linewidth=2, label="Negative corr"),
        ]
        ax2.legend(handles=legend_elements, loc="upper right", fontsize=10)

        fig.tight_layout()
        filename = "conditional_correlation_network.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename}")

    def plot_causal_graph_tigramite(
        self,
        data_array: np.ndarray,
        var_names: List[str],
        path: Path,
        tau_max: int = 5,
        pc_alpha: float = 0.05,
    ) -> None:
        """
        Generate Tigramite-style causal graph visualization with lag information.

        Args:
            data_array: Data (time, n_vars) or (n_vars, time) - will be transposed if needed
            var_names: Variable names ['CO2', 'A0', 'A1', ..., 'M0', 'M1', ...]
            path: Save path
            tau_max: Maximum time lag for PCMCI
            pc_alpha: Significance level for link detection
        """
        if not TIGRAMITE_AVAILABLE:
            logger.warning("Tigramite not available, skipping causal graph")
            return

        logger.info("Generating Tigramite causal graph")

        # Ensure data is (time, n_vars)
        if data_array.shape[0] < data_array.shape[1]:
            data_array = data_array.T

        # Create tigramite dataframe
        dataframe = pp.DataFrame(data_array, var_names=var_names)

        # Run PCMCI
        parcorr = ParCorr(significance="analytic")
        pcmci = PCMCI(dataframe=dataframe, cond_ind_test=parcorr, verbosity=0)

        try:
            results = pcmci.run_pcmci(tau_max=tau_max, pc_alpha=pc_alpha)
        except Exception as e:
            logger.error(f"PCMCI failed: {e}")
            return

        # Create Tigramite's graph visualization
        fig, ax = plt.subplots(figsize=(14, 10))

        try:
            tp.plot_graph(
                val_matrix=results["val_matrix"],
                graph=results["graph"],
                var_names=var_names,
                link_colorbar_label="MCI value",
                node_colorbar_label="Auto-MCI",
                fig_ax=(fig, ax),
            )

            ax.set_title(
                f"Tigramite Causal Graph (τ_max={tau_max}, α={pc_alpha})", fontsize=14, fontweight="bold", pad=20
            )

            filename = "tigramite_causal_graph_full.png"
            fig.savefig(path / filename, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"Saved {filename}")

        except Exception as e:
            logger.error(f"Could not create Tigramite graph: {e}")
            plt.close(fig)

    def plot_information_flow_arrows(
        self,
        transfer_entropy_matrix: np.ndarray,
        source_names: List[str],
        target_names: List[str],
        lat: int,
        lon: int,
        path: Path,
        source_positions: Optional[np.ndarray] = None,
        target_positions: Optional[np.ndarray] = None,
    ) -> None:
        """
        Overlay information flow arrows on spatial grid.

        Arrow thickness represents transfer entropy strength from sources to targets.

        Args:
            transfer_entropy_matrix: Transfer entropy (n_sources, n_targets)
            source_names: Source variable names (e.g., ['CO2', 'A0', ...])
            target_names: Target variable names (e.g., ['M0', 'M1', ...])
            lat, lon: Grid dimensions
            path: Save path
            source_positions: Optional source positions on grid (n_sources, 2) as [lat_idx, lon_idx]
            target_positions: Optional target positions on grid (n_targets, 2) as [lat_idx, lon_idx]
        """
        logger.info("Creating information flow arrow visualization")

        n_sources = len(source_names)
        n_targets = len(target_names)

        # If positions not provided, create default positions
        if source_positions is None:
            # Place sources on left side
            source_positions = np.zeros((n_sources, 2))
            for i in range(n_sources):
                source_positions[i] = [lat // 2, lon // 4]  # Same position for all (will offset in plot)

        if target_positions is None:
            # Place targets on right side, distributed vertically
            target_positions = np.zeros((n_targets, 2))
            for i in range(n_targets):
                target_positions[i] = [int(lat * (i + 1) / (n_targets + 1)), 3 * lon // 4]

        # Create grid background
        fig, ax = plt.subplots(figsize=(12, 8))

        # Draw a simple grid
        ax.set_xlim(0, lon)
        ax.set_ylim(0, lat)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
        ax.set_xlabel("Longitude index", fontsize=12)
        ax.set_ylabel("Latitude index", fontsize=12)
        ax.set_title("Information Flow: Forcings → Climate Modes", fontsize=14, fontweight="bold")

        # Normalize transfer entropy for arrow widths
        te_max = np.max(transfer_entropy_matrix)
        te_min = np.min(transfer_entropy_matrix)

        if te_max > te_min:
            te_normalized = (transfer_entropy_matrix - te_min) / (te_max - te_min)
        else:
            te_normalized = np.zeros_like(transfer_entropy_matrix)

        # Draw arrows
        for i in range(n_sources):
            for j in range(n_targets):
                te_val = transfer_entropy_matrix[i, j]
                if te_val > 0.01:  # Only draw significant flows
                    # Source and target positions
                    src_pos = source_positions[i]
                    tgt_pos = target_positions[j]

                    # Arrow properties
                    arrow_width = te_normalized[i, j] * 5  # Scale width
                    color_intensity = te_normalized[i, j]
                    arrow_color = plt.cm.YlOrRd(color_intensity)

                    # Draw arrow
                    ax.annotate(
                        "",
                        xy=(tgt_pos[1], tgt_pos[0]),
                        xytext=(src_pos[1], src_pos[0]),
                        arrowprops=dict(
                            arrowstyle="->", lw=arrow_width, color=arrow_color, alpha=0.7, shrinkA=10, shrinkB=10
                        ),
                    )

        # Draw source nodes
        for i, name in enumerate(source_names):
            pos = source_positions[i]
            ax.scatter(pos[1], pos[0], s=300, c="orange", edgecolors="black", linewidths=2, zorder=10)
            ax.text(pos[1], pos[0] + lat * 0.05, name, fontsize=11, ha="center", fontweight="bold")

        # Draw target nodes
        for j, name in enumerate(target_names):
            pos = target_positions[j]
            ax.scatter(pos[1], pos[0], s=300, c="lightblue", edgecolors="black", linewidths=2, zorder=10)
            ax.text(pos[1], pos[0] + lat * 0.05, name, fontsize=11, ha="center", fontweight="bold")

        # Add colorbar for transfer entropy
        sm = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd, norm=plt.Normalize(vmin=te_min, vmax=te_max))
        sm.set_array([])
        fig.colorbar(sm, ax=ax, label="Transfer Entropy", shrink=0.7)

        # Legend
        from matplotlib.lines import Line2D

        legend_elements = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor="orange", markersize=10, label="Forcing"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="lightblue", markersize=10, label="Climate Mode"),
        ]
        ax.legend(handles=legend_elements, loc="upper left", fontsize=10)

        fig.tight_layout()
        filename = "information_flow_arrows.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename}")

    # =========================================================================
    # FORCING DIAGNOSTIC PLOTS - Ground Truth Comparison
    # =========================================================================

    def plot_gt_vs_learned_forcing_effect(
        self,
        gt_adj: np.ndarray,
        learned_adj: np.ndarray,
        forcing_indices: Dict[str, List[int]],
        path: Path,
        iteration: int,
    ) -> None:
        """
        Compare known ground truth causal coefficients with learned adjacency.

        Args:
            gt_adj: Ground truth adjacency matrix (tau, n_latents, n_latents)
            learned_adj: Learned adjacency matrix (tau, n_latents, n_latents)
            forcing_indices: Dict with 'co2' and 'aerosol' latent indices
            path: Save path
            iteration: Current iteration
        """
        logger.info("Comparing GT vs learned forcing effects")

        if forcing_indices is None:
            logger.warning("No forcing indices available for GT comparison")
            return

        # Get forcing and climate indices
        co2_idx = forcing_indices.get("co2", [])
        aerosol_idx = forcing_indices.get("aerosol", [])
        n_total = forcing_indices.get("n_total", learned_adj.shape[1])
        n_climate = n_total - len(co2_idx) - len(aerosol_idx)
        climate_idx = list(range(n_climate))

        all_forcing_idx = co2_idx + aerosol_idx

        # Extract forcing → climate submatrices (sum over tau)
        gt_forcing_to_climate = np.zeros((len(all_forcing_idx), n_climate))
        learned_forcing_to_climate = np.zeros((len(all_forcing_idx), n_climate))

        for fi, forcing_i in enumerate(all_forcing_idx):
            for ci, climate_i in enumerate(climate_idx):
                # Sum over all lags
                gt_forcing_to_climate[fi, ci] = np.sum(np.abs(gt_adj[:, forcing_i, climate_i]))
                learned_forcing_to_climate[fi, ci] = np.sum(np.abs(learned_adj[:, forcing_i, climate_i]))

        # Create comparison figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # GT
        im0 = axes[0].imshow(gt_forcing_to_climate, cmap="YlOrRd", aspect="auto")
        axes[0].set_title("Ground Truth\nForcing → Climate", fontsize=12)
        axes[0].set_xlabel("Climate Mode")
        axes[0].set_ylabel("Forcing Latent")
        fig.colorbar(im0, ax=axes[0], shrink=0.8)

        # Learned
        im1 = axes[1].imshow(learned_forcing_to_climate, cmap="YlOrRd", aspect="auto")
        axes[1].set_title("Learned\nForcing → Climate", fontsize=12)
        axes[1].set_xlabel("Climate Mode")
        fig.colorbar(im1, ax=axes[1], shrink=0.8)

        # Difference
        diff = learned_forcing_to_climate - gt_forcing_to_climate
        vabs = max(np.abs(diff).max(), 0.01)
        im2 = axes[2].imshow(diff, cmap="RdBu_r", vmin=-vabs, vmax=vabs, aspect="auto")
        axes[2].set_title("Difference\n(Learned - GT)", fontsize=12)
        axes[2].set_xlabel("Climate Mode")
        fig.colorbar(im2, ax=axes[2], shrink=0.8)

        # Add y-axis labels
        forcing_labels = [f"CO2_{i}" for i in range(len(co2_idx))] + [f"A{i}" for i in range(len(aerosol_idx))]
        for ax in axes:
            ax.set_yticks(range(len(forcing_labels)))
            ax.set_yticklabels(forcing_labels)
            ax.set_xticks(range(n_climate))
            ax.set_xticklabels([f"M{i}" for i in range(n_climate)])

        fig.suptitle(f"GT vs Learned Forcing Effects (iter={iteration})", fontsize=14)
        fig.tight_layout()
        filename = f"gt_vs_learned_forcing_{iteration}.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename}")

    def plot_forcing_latent_reconstruction_error(
        self,
        gt_co2_latent: Optional[np.ndarray],
        gt_aerosol_latent: Optional[np.ndarray],
        learned_co2_latent: Optional[np.ndarray],
        learned_aerosol_latent: Optional[np.ndarray],
        path: Path,
        iteration: int,
    ) -> None:
        """
        Track how well learned forcing latents match ground truth trajectories.

        Args:
            gt_co2_latent: Ground truth CO2 latent (time,) or (n, time)
            gt_aerosol_latent: Ground truth aerosol latents (n_aerosol, time)
            learned_co2_latent: Learned CO2 latent (time,) or (n, time)
            learned_aerosol_latent: Learned aerosol latents (n_aerosol, time)
            path: Save path
            iteration: Current iteration
        """
        logger.info("Computing forcing latent reconstruction error")

        n_plots = sum([gt_co2_latent is not None, gt_aerosol_latent is not None])
        if n_plots == 0:
            logger.warning("No ground truth latents available for comparison")
            return

        fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 5))
        if n_plots == 1:
            axes = [axes]

        plot_idx = 0

        # CO2 comparison
        if gt_co2_latent is not None and learned_co2_latent is not None:
            ax = axes[plot_idx]
            gt = gt_co2_latent.flatten() if gt_co2_latent.ndim > 1 else gt_co2_latent
            learned = learned_co2_latent.flatten() if learned_co2_latent.ndim > 1 else learned_co2_latent

            # Align lengths
            min_len = min(len(gt), len(learned))
            gt = gt[:min_len]
            learned = learned[:min_len]

            # Normalize for comparison (correlation doesn't care about scale)
            gt_norm = (gt - gt.mean()) / (gt.std() + 1e-8)
            learned_norm = (learned - learned.mean()) / (learned.std() + 1e-8)

            time_axis = np.arange(min_len)
            ax.plot(time_axis, gt_norm, label="GT", color="black", linewidth=1.5)
            ax.plot(time_axis, learned_norm, label="Learned", color="tab:red", linewidth=1.5, alpha=0.8)

            corr = np.corrcoef(gt_norm, learned_norm)[0, 1]
            mse = np.mean((gt_norm - learned_norm) ** 2)

            ax.set_title(f"CO2 Latent (r={corr:.3f}, MSE={mse:.3f})", fontsize=12)
            ax.set_xlabel("Time")
            ax.set_ylabel("Normalized value")
            ax.legend()
            ax.grid(alpha=0.3)
            plot_idx += 1

        # Aerosol comparison
        if gt_aerosol_latent is not None and learned_aerosol_latent is not None:
            ax = axes[plot_idx]

            # Handle different shapes
            gt_aero = gt_aerosol_latent
            learned_aero = learned_aerosol_latent

            if gt_aero.ndim == 1:
                gt_aero = gt_aero.reshape(1, -1)
            if learned_aero.ndim == 1:
                learned_aero = learned_aero.reshape(1, -1)

            n_gt = gt_aero.shape[0]
            n_learned = learned_aero.shape[0]
            n_plot = min(n_gt, n_learned)
            min_len = min(gt_aero.shape[1], learned_aero.shape[1])

            colors_gt = plt.cm.Blues(np.linspace(0.4, 0.9, n_plot))
            colors_learned = plt.cm.Reds(np.linspace(0.4, 0.9, n_plot))

            time_axis = np.arange(min_len)
            corrs = []

            for i in range(n_plot):
                gt_i = gt_aero[i, :min_len]
                learned_i = learned_aero[i, :min_len]

                gt_norm = (gt_i - gt_i.mean()) / (gt_i.std() + 1e-8)
                learned_norm = (learned_i - learned_i.mean()) / (learned_i.std() + 1e-8)

                ax.plot(time_axis, gt_norm, color=colors_gt[i], linewidth=1, label=f"GT A{i}" if i == 0 else None)
                ax.plot(
                    time_axis,
                    learned_norm,
                    color=colors_learned[i],
                    linewidth=1,
                    linestyle="--",
                    label=f"Learned A{i}" if i == 0 else None,
                )

                corrs.append(np.corrcoef(gt_norm, learned_norm)[0, 1])

            mean_corr = np.mean(corrs)
            ax.set_title(f"Aerosol Latents (mean r={mean_corr:.3f})", fontsize=12)
            ax.set_xlabel("Time")
            ax.set_ylabel("Normalized value")
            ax.legend(loc="upper right")
            ax.grid(alpha=0.3)

        fig.suptitle(f"Forcing Latent Reconstruction (iter={iteration})", fontsize=14)
        fig.tight_layout()
        filename = f"forcing_latent_reconstruction_{iteration}.png"
        fig.savefig(path / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved {filename}")

    # =========================================================================
    # INTEGRATION METHOD - Call all forcing diagnostics
    # =========================================================================

    def plot_forcing_diagnostics(
        self,
        savar_data: np.ndarray,
        co2_forcing: Optional[np.ndarray],
        aerosol_forcing: Optional[np.ndarray],
        gt_co2_latent: Optional[np.ndarray],
        gt_aerosol_latent: Optional[np.ndarray],
        lat: int,
        lon: int,
        path: Path,
        max_lag: int = 20,
        window_size: int = 200,
    ) -> None:
        """
        Generate all forcing diagnostic plots.

        This is the main entry point for comprehensive forcing analysis.
        Called during data generation and optionally during training.

        Args:
            savar_data: Climate data (spatial, time)
            co2_forcing: CO2 forcing (spatial, time) or None
            aerosol_forcing: Aerosol forcing (spatial, time) or None
            gt_co2_latent: Ground truth CO2 latent trajectory
            gt_aerosol_latent: Ground truth aerosol latent trajectories
            lat, lon: Grid dimensions
            path: Save path
            max_lag: Maximum lag for cross-correlation
            window_size: Window size for sliding correlations
        """
        logger.info("=" * 60)
        logger.info("GENERATING COMPREHENSIVE FORCING DIAGNOSTICS")
        logger.info("=" * 60)

        # 1. Global Correlation Analysis
        logger.info("--- Global Correlation Analysis ---")
        if co2_forcing is not None:
            self.plot_correlation_heatmap_over_time(co2_forcing, savar_data, "CO2", window_size, path)
        if aerosol_forcing is not None:
            self.plot_correlation_heatmap_over_time(aerosol_forcing, savar_data, "Aerosol", window_size, path)

        # 2. Spatial Correlation Analysis
        logger.info("--- Spatial Correlation Analysis ---")
        if co2_forcing is not None:
            self.plot_pointwise_correlation_map(co2_forcing, savar_data, "CO2", lat, lon, path, lag=0)
            self.plot_pointwise_correlation_map(co2_forcing, savar_data, "CO2", lat, lon, path, lag=1)
        if aerosol_forcing is not None:
            self.plot_pointwise_correlation_map(aerosol_forcing, savar_data, "Aerosol", lat, lon, path, lag=0)

        # 3. Joint Animations
        logger.info("--- Joint Animations ---")
        self.plot_joint_forcing_climate_animation(co2_forcing, aerosol_forcing, savar_data, lat, lon, path)

        # 4. Variance Attribution
        logger.info("--- Variance Attribution ---")
        self.plot_variance_explained_by_forcing(co2_forcing, aerosol_forcing, savar_data, lat, lon, path, window_size)
        self.plot_forcing_attribution_summary(co2_forcing, aerosol_forcing, savar_data, path)

        # 5. Causal/Information-Theoretic Analysis
        if gt_co2_latent is not None or gt_aerosol_latent is not None:
            logger.info("--- Causal & Information-Theoretic Analysis ---")
            # For SAVAR, we use the latent trajectories, not the full spatial data
            # We need to extract climate mode trajectories - for now use spatial mean as proxy
            climate_proxy = savar_data.mean(axis=0).reshape(1, -1)  # (1, time)

            # Mutual information
            self.plot_mutual_information_matrix(gt_co2_latent, gt_aerosol_latent, climate_proxy, path)

            # Conditional correlation network
            self.plot_conditional_correlation_network(gt_co2_latent, gt_aerosol_latent, climate_proxy, path)

            # Transfer entropy (if Tigramite available)
            if TIGRAMITE_AVAILABLE:
                self.plot_transfer_entropy_matrix(gt_co2_latent, gt_aerosol_latent, climate_proxy, path)

                # Tigramite causal graph
                var_list = []
                var_names = []
                if gt_co2_latent is not None:
                    var_list.append(gt_co2_latent if gt_co2_latent.ndim == 1 else gt_co2_latent[0])
                    var_names.append("CO2")
                if gt_aerosol_latent is not None:
                    if gt_aerosol_latent.ndim == 1:
                        var_list.append(gt_aerosol_latent)
                        var_names.append("Aero")
                    else:
                        for i in range(gt_aerosol_latent.shape[0]):
                            var_list.append(gt_aerosol_latent[i])
                            var_names.append(f"A{i}")
                var_list.append(climate_proxy[0])
                var_names.append("M0")

                if len(var_list) >= 2:
                    data_array = np.column_stack(var_list)
                    self.plot_causal_graph_tigramite(data_array, var_names, path, tau_max=5)

        logger.info("=" * 60)
        logger.info("FORCING DIAGNOSTICS COMPLETE")
        logger.info("=" * 60)

    def plot_training_forcing_diagnostics(
        self,
        learner,
        iteration: int,
        path: Path,
    ) -> None:
        """
        Subset of forcing diagnostics suitable for training checkpoints.

        Avoids expensive computations like full transfer entropy.
        Called at plot_freq intervals during training.

        Args:
            learner: TrainingLatent instance
            iteration: Current iteration
            path: Save path
        """
        logger.info(f"Generating training forcing diagnostics (iter={iteration})")

        # Get forcing data from datamodule
        datamodule = getattr(learner, "datamodule", None)
        if datamodule is None:
            return

        co2_forcing = getattr(datamodule, "co2_forcing", None)
        aerosol_forcing = getattr(datamodule, "aerosol_forcing", None)

        if co2_forcing is None and aerosol_forcing is None:
            return

        # Get climate data
        savar_data = getattr(datamodule, "savar_data", None)
        if savar_data is None:
            return

        # GT vs learned comparison (if available)
        gt_adj = getattr(datamodule, "savar_gt_adj", None)
        forcing_indices = getattr(datamodule, "forcing_indices", None)

        if gt_adj is not None and forcing_indices is not None:
            learned_adj = learner.model.module.get_adj().cpu().detach().numpy()
            self.plot_gt_vs_learned_forcing_effect(gt_adj, learned_adj, forcing_indices, path, iteration)

        # Forcing latent reconstruction (if model has forcing encoders)
        # This would require extracting latent trajectories from the model
        # For now, skip - can be added when model provides this interface

        # Less frequent: variance explained (every 5 * plot_freq)
        plot_freq = learner.plot_params.plot_freq
        if iteration % (5 * plot_freq) == 0:
            lat = learner.lat
            lon = learner.lon
            self.plot_variance_explained_by_forcing(
                co2_forcing, aerosol_forcing, savar_data, lat, lon, path, window_size=200
            )

    # ==========================================================================
    # Multivar SAVAR v2 plots — SLP → Temp → Precip with Gamma likelihood.
    # Every method here guards on artefact presence (see prepare_savar_context)
    # and returns early with a warning when the run wasn't v2.
    # ==========================================================================

    @staticmethod
    def _normalise_like_training(learner, field):
        """
        Apply the same global normalisation the datamodule applies at training.

        Every offline z_W recovery in the v2 plots does pinv(W_decoder) @ data — but W was trained on globally-
        normalised data. Feeding raw savar.npy (std ≈ 0.06) makes every recovered latent ~17× too small, which made the
        temp-mode-strength and gamma-shape plots wrongly suggest collapse.
        """
        if getattr(getattr(learner, "data_params", None), "global_normalization", True):
            return (field - field.mean()) / (field.std() + 1e-12)
        return field

    def _ensure_v2_artefacts_loaded(self, learner):
        """
        Lazy-load v2 artefacts onto ``learner`` if they aren't there yet.

        Needed because ``prepare_savar_context`` fires only at iteration 1 — but
        the v2-artefact-loading block was added *after* v2 runs may have already
        started. Also useful when the reconstructed dataset dir path in
        ``prepare_savar_context`` was wrong for a while: after fixing the path,
        this method picks up the artefacts on the next plot trigger without
        needing a restart.

        Idempotent: does nothing when ``gt_temp_field`` is already set.
        """
        if getattr(learner, "gt_temp_field", None) is not None:
            return
        savar_ds = getattr(getattr(learner, "datamodule", None), "savar", None)
        if savar_ds is None or not hasattr(savar_ds, "savar_dataset_dir"):
            return
        savar_dataset_dir = Path(savar_ds.savar_dataset_dir)
        v2_artefacts = {
            "gt_temp_field": "temp.npy",
            "gt_temp_modes": "temp_mode_weights.npy",
            "gt_temp_latent": "temp_latent_trajectory.npy",
            "gt_w_k": "gamma_shape_projector.npy",
            "gt_slow_drift": "slow_drift_latent.npy",
            "gt_slow_variance_env": "slow_variance_env.npy",
        }
        for attr, fname in v2_artefacts.items():
            fpath = savar_dataset_dir / fname
            if fpath.exists():
                setattr(learner, attr, np.load(fpath))
                logger.info(
                    "[v2 plots lazy] loaded %s → learner.%s shape=%s", fname, attr, getattr(learner, attr).shape
                )
            else:
                # Only set to None if not already present; don't overwrite lazy loads.
                if not hasattr(learner, attr):
                    setattr(learner, attr, None)
        t_links_path = savar_dataset_dir / "temp_link_coeffs.npy"
        if t_links_path.exists():
            learner.gt_temp_link_coeffs = np.load(t_links_path, allow_pickle=True).item()
        elif not hasattr(learner, "gt_temp_link_coeffs"):
            learner.gt_temp_link_coeffs = None
        # Also make sure savar_data_full is loaded (needed by plot_slow_drift /
        # plot_psd_by_variable which project SLP data onto z_W).
        if not hasattr(learner, "savar_data_full") or learner.savar_data_full is None:
            savar_path = savar_dataset_dir / "savar.npy"
            if savar_path.exists():
                learner.savar_data_full = np.load(savar_path)

    def plot_temp_L_matrices(self, learner, path):
        """
        Learned vs GT temperature link matrices.

        Row 1: L_TW (SLP → Temp), the ONLY temp link matrix the head-only model
        learns. Learned vs GT aligned via spatial-cosine Hungarian over W_T columns.
        Row 2: L_TT / L_TF_co2 / L_TF_aer as GT-only reference — labelled clearly
        so the mentor sees what the head-only model does not learn.
        """
        gt_links = getattr(learner, "gt_temp_link_coeffs", None)
        gt_w_t = getattr(learner, "gt_temp_modes", None)
        if gt_links is None or gt_w_t is None:
            logger.info("[plot_temp_L_matrices] no GT temp links / W_T on learner; skipping.")
            return
        inner = getattr(learner.model, "module", learner.model)
        temp_head = getattr(inner, "temp_head", None)
        if temp_head is None:
            logger.info("[plot_temp_L_matrices] model has no temp_head; skipping.")
            return

        path = Path(path)
        L_TW_gt = gt_links["L_TW"]  # (n_temp, n_slp)
        L_TT_gt = gt_links.get("L_TT")
        L_TF_co2_gt = gt_links.get("L_TF_co2")
        L_TF_aer_gt = gt_links.get("L_TF_aer")

        L_TW_learned = temp_head.L_TW.detach().cpu().numpy()  # (n_temp, n_slp)

        # Hungarian-align learned to GT via W_T column-space correspondence.
        # W_T_learned lives on the model; W_T_gt on disk. Both are (n_temp, lat, lon).
        n_temp = L_TW_gt.shape[0]
        W_T_learned = temp_head.W_T.detach().cpu().numpy().reshape(n_temp, learner.lat, learner.lon)
        gt_2d = gt_w_t[:n_temp]  # (n_temp, lat, lon)
        perm, signs, match_cos, ok = hungarian_align_modes(gt_2d, W_T_learned, min_cos_threshold=0.3)

        title_suffix = " (aligned to GT)" if ok else " (alignment failed — raw indices)"
        if ok:
            L_TW_plot = L_TW_learned[perm] * signs[:, None]
        else:
            L_TW_plot = L_TW_learned
            logger.warning(
                "[plot_temp_L_matrices] Hungarian on W_T rejected (min|cos|=%.3f); "
                "plotting L_TW_learned in raw indices — sign/permutation are not GT-aligned.",
                float(np.abs(match_cos).min()) if match_cos.size else float("nan"),
            )

        # Layout: row 1 = 3 panels for L_TW (GT | learned | diff),
        #         row 2 = 3 panels for L_TT / L_TF_co2 / L_TF_aer (GT-only ref).
        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        lmax = max(float(np.abs(L_TW_gt).max()), float(np.abs(L_TW_plot).max()), 1e-6)
        row1 = [
            (L_TW_gt, "L_TW GT (SLP → Temp)"),
            (L_TW_plot, "L_TW learned" + title_suffix),
            (L_TW_plot - L_TW_gt, "learned − GT") if ok else (None, "diff skipped — no alignment"),
        ]
        for ax, (mat, title) in zip(axes[0], row1):
            if mat is None:
                ax.axis("off")
                ax.set_title(title, fontsize=10)
                continue
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-lmax, vmax=lmax)
            ax.set_title(title)
            ax.set_xlabel("z_W index")
            ax.set_ylabel("z_T index")
            plt.colorbar(im, ax=ax, fraction=0.046)

        # Row 2 — GT-only references. Highlight visually that these aren't in the model.
        # NOTE: when is_forced=False, L_TF_co2 and L_TF_aer come out of temperature.py
        # with shape (n_temp, 0) — empty. Guard on both None and size==0.
        gt_only_panels = [
            (L_TT_gt, "L_TT GT (Temp AR self-links)"),
            (L_TF_co2_gt, "L_TF_co2 GT (CO2 → Temp)"),
            (L_TF_aer_gt, "L_TF_aer GT (aerosol → Temp)"),
        ]
        for ax, (mat, title) in zip(axes[1], gt_only_panels):
            if mat is None or getattr(mat, "size", 0) == 0:
                ax.axis("off")
                ax.set_title(title + " — empty (forcings off)", fontsize=10)
                continue
            vlim = float(np.abs(mat).max()) or 1e-6
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-vlim, vmax=vlim)
            ax.set_title(title + "\n[GT only — head-only model does not learn this]", fontsize=10, color="firebrick")
            plt.colorbar(im, ax=ax, fraction=0.046)

        fig.suptitle(
            "Temperature link matrices — head-only Temp head learns L_TW; L_TT / L_TF are GT-only reference",
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(path / "temp_L_matrices.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved temp_L_matrices.png (alignment_ok=%s)", ok)

        # Metrics only when alignment passed.
        if ok:
            thresh = 0.05
            learned_edges = (np.abs(L_TW_plot) > thresh).astype(int)
            gt_edges = (np.abs(L_TW_gt) > 0).astype(int)
            tp = int(((learned_edges == 1) & (gt_edges == 1)).sum())
            fp = int(((learned_edges == 1) & (gt_edges == 0)).sum())
            fn = int(((learned_edges == 0) & (gt_edges == 1)).sum())
            shd = int((learned_edges != gt_edges).sum())
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            logger.info(
                "[TempHead L_TW] SHD=%d precision=%.3f recall=%.3f  match_cos=%s",
                shd,
                precision,
                recall,
                [f"{c:+.2f}" for c in match_cos.tolist()],
            )

    def plot_temp_reconstruction(self, learner, datamodule, lat: int, lon: int, path, n_show: int = 4):
        """
        Run one val batch through model.temp_head; plot GT Temp vs decoded Temp + residual.

        Mirrors plot_precip_reconstruction but for the TempHead output. GT target comes from batch["gt_temp_target"]
        (populated by SavarDataset when enable_temp=True). No-op when either the head or the batch key is absent.
        """
        path = Path(path)
        inner = getattr(learner.model, "module", learner.model)
        if getattr(inner, "temp_head", None) is None:
            logger.info("[plot_temp_reconstruction] no temp_head; skipping.")
            return
        was_training = learner.model.training
        learner.model.eval()
        try:
            device = next(inner.parameters()).device
            with torch.no_grad():
                batch = next(iter(datamodule.val_dataloader()))
                if not isinstance(batch, dict):
                    logger.info("[plot_temp_reconstruction] tuple batch has no gt_temp; skipping.")
                    return
                gt_temp_b = batch.get("gt_temp_target", None)
                if gt_temp_b is None:
                    logger.info("[plot_temp_reconstruction] batch missing gt_temp_target; skipping.")
                    return
                x_b = batch["x"].to(device)
                y_b = batch["y"].to(device)
                y_co2_b = batch.get("co2_forcing", None)
                y_aer_b = batch.get("aerosol_forcing", None)
                if y_co2_b is not None:
                    y_co2_b = y_co2_b.to(device)
                if y_aer_b is not None:
                    y_aer_b = y_aer_b.to(device)
                n_climate = getattr(inner, "n_climate_latents", inner.d_z)
                y_target = y_b[:, 0]
                _z, q_mu_y, _q_std = inner.encode(x_b, y_target, y_co2=y_co2_b, y_aerosol=y_aer_b)
                z_w_target = q_mu_y[:, :n_climate]  # q_mu_y is flat (b, n_total); var 0 (SLP) starts at offset 0
                _z_t, temp_pred, _ = inner.temp_head(z_w_target)
                temp_pred_2d = temp_pred.cpu().numpy().reshape(-1, lat, lon)
                gt_temp_2d = gt_temp_b.cpu().numpy().reshape(-1, lat, lon)

            n_show = min(n_show, temp_pred_2d.shape[0])
            vmax_snap = float(np.abs(gt_temp_2d[:n_show]).max()) or 1e-6

            gt_var = gt_temp_2d.var(axis=0)
            pred_var = temp_pred_2d.var(axis=0)
            vmax_var = float(max(gt_var.max(), pred_var.max(), 1e-12))

            gt_centered = gt_temp_2d - gt_temp_2d.mean(axis=0, keepdims=True)
            pred_centered = temp_pred_2d - temp_pred_2d.mean(axis=0, keepdims=True)
            num = (gt_centered * pred_centered).mean(axis=0)
            denom = gt_centered.std(axis=0) * pred_centered.std(axis=0) + 1e-12
            corr_map = num / denom
            rmse_pp = np.sqrt(((temp_pred_2d - gt_temp_2d) ** 2).mean(axis=0))

            fig, axes = plt.subplots(n_show + 2, 3, figsize=(9, 3 * (n_show + 2)))
            # Row 0 — variance maps
            for j, (img, title, cmap, vlim) in enumerate(
                [
                    (gt_var, "GT temp var", "viridis", (0, vmax_var)),
                    (pred_var, "pred temp var", "viridis", (0, vmax_var)),
                    (pred_var - gt_var, "pred − GT var", "RdBu_r", (-vmax_var, vmax_var)),
                ]
            ):
                im = axes[0, j].imshow(img, cmap=cmap, vmin=vlim[0], vmax=vlim[1])
                axes[0, j].set_title(title)
                axes[0, j].axis("off")
                plt.colorbar(im, ax=axes[0, j], fraction=0.046)

            # Row 1 — per-pixel correlation + RMSE
            im = axes[1, 0].imshow(corr_map, cmap="RdBu_r", vmin=-1, vmax=1)
            axes[1, 0].set_title(f"per-pixel corr(GT, pred)  mean={corr_map.mean():.2f}")
            axes[1, 0].axis("off")
            plt.colorbar(im, ax=axes[1, 0], fraction=0.046)
            im = axes[1, 1].imshow(rmse_pp, cmap="magma")
            axes[1, 1].set_title(f"per-pixel RMSE  mean={rmse_pp.mean():.3f}")
            axes[1, 1].axis("off")
            plt.colorbar(im, ax=axes[1, 1], fraction=0.046)
            axes[1, 2].axis("off")

            # Rows 2+ — per-sample snapshots
            for i in range(n_show):
                for j, (img, title) in enumerate(
                    [
                        (gt_temp_2d[i], "GT temp"),
                        (temp_pred_2d[i], "pred temp"),
                        (temp_pred_2d[i] - gt_temp_2d[i], "residual"),
                    ]
                ):
                    im = axes[i + 2, j].imshow(img, cmap="RdBu_r", vmin=-vmax_snap, vmax=vmax_snap)
                    axes[i + 2, j].set_title(f"sample {i} | {title}")
                    axes[i + 2, j].axis("off")
                    plt.colorbar(im, ax=axes[i + 2, j], fraction=0.046)

            fig.tight_layout()
            fig.savefig(path / "temp_reconstruction.png", dpi=100, bbox_inches="tight")
            plt.close(fig)
            logger.info(
                "Saved temp_reconstruction.png (mean |corr|=%.3f, mean RMSE=%.3f)",
                float(np.abs(corr_map).mean()),
                float(rmse_pp.mean()),
            )
        finally:
            if was_training:
                learner.model.train()

    def plot_gamma_shape(self, learner, datamodule, path, sample_timesteps=(500, 2500, 5000)):
        """The v2 sanity check: GT Gamma shape vs recovered shape vs empirical 1/CV².

        Three columns per sampled timestep window:
          * GT k(x, t) = softplus(W_k_gt · z_T_gt) + k_min
          * learned k(x, t) = softplus(W_k · z_T_recovered) + k_min, Hungarian-aligned
          * empirical rolling-window 1/CV² of the precip field (Gamma CV = 1/√k, so 1/CV² ≈ k)

        Title prints spatial correlation between GT k and empirical 1/CV², which is
        the number you care about: if it's high, the Gamma likelihood assumption
        is holding and Temp is really modulating precip variance.
        """
        gt_z_t = getattr(learner, "gt_temp_latent", None)
        gt_w_k = getattr(learner, "gt_w_k", None)
        gt_temp_modes = getattr(learner, "gt_temp_modes", None)
        gt_precip_field = None
        # precip field lives on the datamodule / savar dataset attr.
        savar = getattr(datamodule, "savar", None)
        if savar is not None:
            gt_precip_field = getattr(savar, "precip_field", None)
        if gt_z_t is None or gt_w_k is None or gt_precip_field is None:
            logger.info("[plot_gamma_shape] missing GT z_T / W_k_gt / precip_field; skipping.")
            return
        inner = getattr(learner.model, "module", learner.model)
        precip_head = getattr(inner, "precip_head", None)
        if precip_head is None or getattr(precip_head, "W_k", None) is None:
            logger.info("[plot_gamma_shape] model has no PrecipHead.W_k (v2 Gamma channel); skipping.")
            return

        path = Path(path)
        n_temp = gt_z_t.shape[0]
        T = gt_z_t.shape[1]
        k_min = float(getattr(precip_head, "k_min", 0.5))
        lat, lon = learner.lat, learner.lon

        # Recover z_T over the full training period by projecting the SLP field
        # onto the model's z_W space, then applying the learned L_TW. Approximate
        # but self-contained (no batching required).
        temp_head = getattr(inner, "temp_head", None)
        if temp_head is None:
            logger.info("[plot_gamma_shape] no temp_head to produce z_T; skipping.")
            return
        was_training = learner.model.training
        learner.model.eval()
        try:
            with torch.no_grad():
                slp = torch.from_numpy(learner.savar_data_full).float().to(next(inner.parameters()).device)
                slp = slp.T  # (T, spatial)
                # Approx z_W via w_encoder pseudo-inverse: cheap projection via decoder W.T
                ae = inner.autoencoder
                w_dec = ae.get_w_decoder().detach().cpu().numpy()  # (1, d_x, d_z)
                w = w_dec[0]  # (d_x, d_z)
                n_climate = getattr(inner, "n_climate_latents", inner.d_z)
                w_climate = w[:, :n_climate]  # (d_x, n_climate)
                # z_W ≈ pinv(W_climate) @ slp.T
                slp_np = slp.cpu().numpy()  # (T, d_x)
                slp_np = self._normalise_like_training(learner, slp_np)
                z_w_recovered = np.linalg.pinv(w_climate) @ slp_np.T  # (n_climate, T)
                # z_T = L_TW @ z_W
                L_TW_learned = temp_head.L_TW.detach().cpu().numpy()  # (n_temp_learned, n_climate)
                z_t_recovered = L_TW_learned @ z_w_recovered  # (n_temp_learned, T)
                W_k_learned = precip_head.W_k.detach().cpu().numpy()  # (spatial, n_temp_learned)
                log_k_bias = float(precip_head.log_k_bias.detach().cpu().numpy().item())

            # Align learned temp latents to GT via W_T column-space Hungarian.
            W_T_learned = temp_head.W_T.detach().cpu().numpy().reshape(L_TW_learned.shape[0], lat, lon)
            gt_2d = gt_temp_modes[:n_temp]
            perm, signs, match_cos, ok = hungarian_align_modes(gt_2d, W_T_learned, min_cos_threshold=0.3)
            if ok:
                z_t_recovered_aligned = z_t_recovered[perm] * signs[:, None]
                W_k_aligned = W_k_learned[:, perm] * signs[None, :]
            else:
                z_t_recovered_aligned = z_t_recovered
                W_k_aligned = W_k_learned
                logger.warning("[plot_gamma_shape] Hungarian on W_T rejected — using raw indices.")

            # Compute GT and learned k(x, t) at sample_timesteps
            def _softplus_np(x):
                return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -30, 20))))

            valid_ts = [t for t in sample_timesteps if 0 <= t < T]
            if not valid_ts:
                logger.info("[plot_gamma_shape] no valid sample_timesteps; skipping.")
                return

            fig, axes = plt.subplots(len(valid_ts), 3, figsize=(12, 3.5 * len(valid_ts)))
            if len(valid_ts) == 1:
                axes = axes[None, :]
            gt_precip_field_2d = gt_precip_field.T.reshape(T, lat, lon)  # (T, lat, lon)
            corrs = []
            for row_idx, t in enumerate(valid_ts):
                # GT k
                k_gt = _softplus_np(gt_w_k @ gt_z_t[:, t]) + k_min
                # Learned k (using aligned latents/projector)
                k_learned = _softplus_np(W_k_aligned @ z_t_recovered_aligned[:, t] + log_k_bias) + k_min
                # Empirical CV over rolling window
                win = 200
                lo = max(0, t - win // 2)
                hi = min(T, t + win // 2)
                window = gt_precip_field_2d[lo:hi]  # (win, lat, lon)
                mean = window.mean(axis=0)
                std = window.std(axis=0)
                cv = std / np.clip(mean, 1e-6, None)
                emp_inv_cv2 = 1.0 / np.clip(cv**2, 1e-6, None)

                k_gt_2d = k_gt.reshape(lat, lon)
                k_learned_2d = k_learned.reshape(lat, lon)
                # Spatial correlation between k_gt and emp 1/CV²
                a = k_gt_2d.ravel() - k_gt_2d.mean()
                b = emp_inv_cv2.ravel() - emp_inv_cv2.mean()
                corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                corrs.append(corr)

                vmax = float(max(k_gt.max(), k_learned.max(), 1e-6))
                im = axes[row_idx, 0].imshow(k_gt_2d, cmap="viridis", vmin=k_min, vmax=vmax)
                axes[row_idx, 0].set_title(f"GT k(x)  t={t}")
                axes[row_idx, 0].axis("off")
                plt.colorbar(im, ax=axes[row_idx, 0], fraction=0.046)
                im = axes[row_idx, 1].imshow(k_learned_2d, cmap="viridis", vmin=k_min, vmax=vmax)
                axes[row_idx, 1].set_title(f"learned k(x)  t={t}" + ("" if ok else "  [unaligned]"))
                axes[row_idx, 1].axis("off")
                plt.colorbar(im, ax=axes[row_idx, 1], fraction=0.046)
                im = axes[row_idx, 2].imshow(emp_inv_cv2, cmap="magma")
                axes[row_idx, 2].set_title(f"empirical 1/CV²  t={t} (win={win})")
                axes[row_idx, 2].axis("off")
                plt.colorbar(im, ax=axes[row_idx, 2], fraction=0.046)

            fig.suptitle(
                "Gamma shape channel: GT vs learned k(x) vs empirical 1/CV²  |  "
                "corr(GT k, 1/CV²)=" + ", ".join(f"{c:+.2f}" for c in corrs),
                fontsize=11,
            )
            fig.tight_layout()
            fig.savefig(path / "gamma_shape.png", dpi=120, bbox_inches="tight")
            plt.close(fig)
            logger.info("Saved gamma_shape.png (spatial corrs = %s)", [f"{c:+.2f}" for c in corrs])
        finally:
            if was_training:
                learner.model.train()

    def plot_temp_mode_strength_recovered(self, learner, path, last_n_steps=None):
        """
        GT Temp mode amplitude vs recovered — mirror of climate mode strength.

        Projects the GT Temp field onto GT Temp modes to get GT amplitudes, then projects the reconstructed Temp field
        (via TempHead) onto the same GT modes to get recovered amplitudes. Panels per mode: GT | learned side-by-side.
        """
        gt_temp_field = getattr(learner, "gt_temp_field", None)
        gt_temp_modes = getattr(learner, "gt_temp_modes", None)
        if gt_temp_field is None or gt_temp_modes is None:
            logger.info("[plot_temp_mode_strength_recovered] no GT Temp artefacts; skipping.")
            return
        inner = getattr(learner.model, "module", learner.model)
        temp_head = getattr(inner, "temp_head", None)
        if temp_head is None:
            logger.info("[plot_temp_mode_strength_recovered] no temp_head; skipping.")
            return

        path = Path(path)
        n_temp = gt_temp_modes.shape[0]
        T = gt_temp_field.shape[1]

        # GT z_T via projection of GT Temp field onto GT modes.
        gt_modes_flat = gt_temp_modes.reshape(n_temp, -1)
        gt_norms = (gt_modes_flat**2).sum(axis=1, keepdims=True) + 1e-12
        gt_z_t = (gt_modes_flat @ gt_temp_field) / gt_norms  # (n_temp, T)

        # Recovered Temp field via TempHead using recovered z_W (same trick as gamma_shape).
        was_training = learner.model.training
        learner.model.eval()
        try:
            with torch.no_grad():
                ae = inner.autoencoder
                w_dec = ae.get_w_decoder().detach().cpu().numpy()[0]  # (d_x, d_z)
                n_climate = getattr(inner, "n_climate_latents", inner.d_z)
                w_climate = w_dec[:, :n_climate]  # (d_x, n_climate)
                z_w_recovered = np.linalg.pinv(w_climate) @ self._normalise_like_training(
                    learner, learner.savar_data_full
                )  # (n_climate, T)
                L_TW_learned = temp_head.L_TW.detach().cpu().numpy()
                z_t_recovered = L_TW_learned @ z_w_recovered  # (n_temp_learned, T)
                # Decode Temp via W_T learned
                W_T_learned = temp_head.W_T.detach().cpu().numpy()  # (n_temp_learned, spatial)
                temp_recons = W_T_learned.T @ z_t_recovered  # (spatial, T)
                # Project recovered Temp field onto GT modes (same basis as GT amplitudes).
                inf_z_t = (gt_modes_flat @ temp_recons) / gt_norms  # (n_temp, T)
        finally:
            if was_training:
                learner.model.train()

        # Optional slice
        if last_n_steps is not None:
            T_show = min(last_n_steps, T)
            gt_z_t = gt_z_t[:, -T_show:]
            inf_z_t = inf_z_t[:, -T_show:]
        else:
            T_show = T
        years = np.linspace(1850.0, 2100.0, T)[-T_show:]

        # Per-mode ratio of std (informative summary)
        fig, axes = plt.subplots(n_temp, 2, figsize=(11, 2.2 * n_temp), sharex=True, sharey="row")
        axes = np.atleast_2d(axes)
        for k in range(n_temp):
            gt_std = float(gt_z_t[k].std())
            lr_std = float(inf_z_t[k].std())
            ratio = lr_std / gt_std if gt_std > 0 else float("nan")
            axes[k, 0].plot(years, gt_z_t[k], color="black", linewidth=0.9)
            axes[k, 0].axhline(0, color="grey", linewidth=0.4)
            axes[k, 0].set_title(f"GT z_T[{k}]  std={gt_std:.3f}")
            axes[k, 1].plot(years, inf_z_t[k], color="tab:orange", linewidth=0.9)
            axes[k, 1].axhline(0, color="grey", linewidth=0.4)
            axes[k, 1].set_title(f"learned z_T[{k}]  std={lr_std:.3f}  ratio={ratio:.2f}")
        axes[-1, 0].set_xlabel("time")
        axes[-1, 1].set_xlabel("time")
        fig.suptitle("Temperature mode strength (GT projection basis)", fontsize=12)
        fig.tight_layout()
        fig.savefig(path / "temp_mode_strength_recovered.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved temp_mode_strength_recovered.png (n_temp=%d)", n_temp)

    def plot_precip_predictive_distribution(self, learner, datamodule, path, n_pixels: int = 6):
        """
        Empirical precip histogram vs fitted Gamma(k, μ/k) PDF at a handful of pixels.

        Tests whether the Gamma likelihood assumption actually holds. Picks
        ``n_pixels`` pixels whose GT precip variance is highest (most informative),
        computes the model's μ and k there over a val batch, and overlays the
        Gamma PDF on the empirical histogram.
        """
        inner = getattr(learner.model, "module", learner.model)
        precip_head = getattr(inner, "precip_head", None)
        if precip_head is None or getattr(precip_head, "W_k", None) is None:
            logger.info("[plot_precip_predictive_distribution] no v2 PrecipHead; skipping.")
            return
        temp_head = getattr(inner, "temp_head", None)
        if temp_head is None:
            logger.info("[plot_precip_predictive_distribution] no temp_head → no z_T for shape; skipping.")
            return

        path = Path(path)
        from scipy.stats import gamma as gamma_dist

        was_training = learner.model.training
        learner.model.eval()
        try:
            device = next(inner.parameters()).device
            with torch.no_grad():
                batch = next(iter(datamodule.val_dataloader()))
                if not isinstance(batch, dict):
                    return
                gt_pr_b = batch.get("gt_precip", None)
                if gt_pr_b is None:
                    return
                x_b = batch["x"].to(device)
                y_b = batch["y"].to(device)
                y_co2_b = batch.get("co2_forcing", None)
                y_aer_b = batch.get("aerosol_forcing", None)
                if y_co2_b is not None:
                    y_co2_b = y_co2_b.to(device)
                if y_aer_b is not None:
                    y_aer_b = y_aer_b.to(device)
                n_climate = getattr(inner, "n_climate_latents", inner.d_z)
                y_target = y_b[:, 0]
                _z, q_mu_y, _q_std = inner.encode(x_b, y_target, y_co2=y_co2_b, y_aerosol=y_aer_b)
                z_w_target = q_mu_y[:, :n_climate]  # q_mu_y is flat (b, n_total); var 0 (SLP) starts at offset 0
                z_t_target, _, _ = temp_head(z_w_target)
                _z_p, mu, k, _ = precip_head(z_w_target, z_t=z_t_target, gt_precip=gt_pr_b)
                mu_np = mu.cpu().numpy()  # (batch, spatial)
                k_np = k.cpu().numpy()  # (batch, spatial)
                gt_pr_np = gt_pr_b.cpu().numpy().reshape(gt_pr_b.shape[0], -1)  # (batch, spatial)

            # Pick pixels with highest variance in GT precip (most informative for Gamma fit).
            var_per_pixel = gt_pr_np.var(axis=0)
            top_pixels = np.argsort(-var_per_pixel)[:n_pixels]

            cols = 3
            rows = int(np.ceil(n_pixels / cols))
            fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
            axes = np.atleast_2d(axes)
            for i, px in enumerate(top_pixels):
                ax = axes[i // cols, i % cols]
                obs = gt_pr_np[:, px]
                obs = obs[obs > 0]  # Gamma support
                if obs.size < 5:
                    ax.axis("off")
                    continue
                # Model params at this pixel (average over batch for stability).
                mu_mean = float(mu_np[:, px].mean())
                k_mean = float(k_np[:, px].mean())
                theta = mu_mean / max(k_mean, 1e-6)
                # Empirical hist + Gamma PDF
                bins = 30
                ax.hist(obs, bins=bins, density=True, color="lightblue", edgecolor="steelblue", alpha=0.75)
                xs = np.linspace(1e-6, obs.max() * 1.05, 200)
                pdf = gamma_dist.pdf(xs, a=k_mean, scale=theta)
                ax.plot(xs, pdf, color="crimson", linewidth=1.5, label=f"Γ(k={k_mean:.2f}, θ={theta:.3f})")
                ax.set_title(f"pixel {int(px)}  μ={mu_mean:.3f}", fontsize=10)
                ax.legend(fontsize=8)
            for j in range(len(top_pixels), rows * cols):
                axes[j // cols, j % cols].axis("off")
            fig.suptitle("Precip: empirical histogram vs fitted Gamma PDF (top-variance pixels)")
            fig.tight_layout()
            fig.savefig(path / "precip_predictive_distribution.png", dpi=120, bbox_inches="tight")
            plt.close(fig)
            logger.info("Saved precip_predictive_distribution.png (%d pixels)", n_pixels)
        finally:
            if was_training:
                learner.model.train()

    def plot_temp_latent_forcing_response(self, learner, path):
        """
        Per recovered z_T latent, plot its time series against CO2 / aerosol trajectories.

        Head-only means the response is *indirect* through z_W — we're just looking for visual confirmation that Temp
        latents track the forcings.
        """
        gt_z_t = getattr(learner, "gt_temp_latent", None)
        savar = getattr(getattr(learner, "datamodule", None), "savar", None)
        co2_traj = getattr(savar, "co2_latent_trajectory", None) if savar is not None else None
        aer_traj = getattr(savar, "aerosol_latent_trajectory", None) if savar is not None else None
        if gt_z_t is None or (co2_traj is None and aer_traj is None):
            logger.info("[plot_temp_latent_forcing_response] missing GT z_T or forcing trajectories; skipping.")
            return

        path = Path(path)
        n_temp, T = gt_z_t.shape
        # Recover learned z_T over full range (same trick as elsewhere).
        inner = getattr(learner.model, "module", learner.model)
        temp_head = getattr(inner, "temp_head", None)
        learned_z_t = None
        if temp_head is not None:
            try:
                ae = inner.autoencoder
                w_dec = ae.get_w_decoder().detach().cpu().numpy()[0]
                n_climate = getattr(inner, "n_climate_latents", inner.d_z)
                w_climate = w_dec[:, :n_climate]
                z_w_recovered = np.linalg.pinv(w_climate) @ self._normalise_like_training(
                    learner, learner.savar_data_full
                )
                L_TW_learned = temp_head.L_TW.detach().cpu().numpy()
                learned_z_t = L_TW_learned @ z_w_recovered  # (n_temp_learned, T)
            except Exception as exc:
                logger.warning("[plot_temp_latent_forcing_response] recovering learned z_T failed: %s", exc)

        fig, axes = plt.subplots(n_temp, 1, figsize=(11, 2.5 * n_temp), sharex=True)
        if n_temp == 1:
            axes = [axes]
        for k in range(n_temp):
            ax = axes[k]
            ax.plot(gt_z_t[k], color="black", linewidth=0.8, label=f"GT z_T[{k}]")
            if learned_z_t is not None and k < learned_z_t.shape[0]:
                lz = learned_z_t[k]
                # Rescale learned z_T to GT std so the visual comparison is on-axis.
                scale = gt_z_t[k].std() / max(lz.std(), 1e-6)
                ax.plot(lz * scale, color="tab:orange", linewidth=0.8, alpha=0.85, label=f"learned z_T[{k}] (rescaled)")
            ax2 = ax.twinx()
            if co2_traj is not None:
                ax2.plot(co2_traj[0], color="tab:red", linewidth=0.6, alpha=0.55, label="CO2 traj")
            if aer_traj is not None:
                ax2.plot(aer_traj.mean(axis=0), color="tab:blue", linewidth=0.6, alpha=0.55, label="mean aer traj")
            ax2.tick_params(axis="y", labelsize=8)
            ax.legend(loc="upper left", fontsize=8)
            ax2.legend(loc="upper right", fontsize=8)
            ax.set_ylabel(f"z_T[{k}]")
            ax.axhline(0, color="grey", linewidth=0.4)
        axes[-1].set_xlabel("timestep")
        fig.suptitle("Temperature latents vs forcing trajectories")
        fig.tight_layout()
        fig.savefig(path / "temp_latent_forcing_response.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved temp_latent_forcing_response.png")

    def plot_slow_drift(self, learner, path):
        """
        GT slow-drift OU signal per SLP latent, with low-pass of recovered z_W overlaid.

        Confirms the slow channel is present in the data. Model doesn't try to recover it explicitly — we're just
        showing that a Butterworth low-pass of the recovered z_W trajectory picks up the drift, so it's visible even
        when the model can't model it.
        """
        gt_drift = getattr(learner, "gt_slow_drift", None)
        if gt_drift is None:
            return
        path = Path(path)
        n_slp, T_total = gt_drift.shape

        # Recover z_W and low-pass.
        inner = getattr(learner.model, "module", learner.model)
        try:
            ae = inner.autoencoder
            w_dec = ae.get_w_decoder().detach().cpu().numpy()[0]
            n_climate = getattr(inner, "n_climate_latents", inner.d_z)
            w_climate = w_dec[:, :n_climate]
            z_w_recovered = np.linalg.pinv(w_climate) @ self._normalise_like_training(
                learner, learner.savar_data_full
            )  # (n_climate, T)
        except Exception as exc:
            logger.warning("[plot_slow_drift] recovering z_W failed: %s", exc)
            z_w_recovered = None

        # Butterworth low-pass. Cutoff ~ 1/(τ_slow); pick something conservative.
        cutoff_norm = 0.01  # fraction of Nyquist
        try:
            b, a = signal.butter(N=4, Wn=cutoff_norm, btype="low")
        except ValueError:
            b, a = None, None

        # Match GT drift to the actual training slice: gt_drift is (T + transient);
        # drop the transient for a fair overlay.
        transient = max(0, T_total - (z_w_recovered.shape[1] if z_w_recovered is not None else T_total))
        gt_drift_show = gt_drift[:, transient:]
        T = gt_drift_show.shape[1]

        n_plot = min(n_slp, gt_drift_show.shape[0])
        fig, axes = plt.subplots(n_plot, 1, figsize=(10, 1.8 * n_plot), sharex=True)
        if n_plot == 1:
            axes = [axes]
        for k in range(n_plot):
            ax = axes[k]
            ax.plot(gt_drift_show[k], color="black", linewidth=0.7, label="GT slow drift")
            if z_w_recovered is not None and a is not None:
                zw = z_w_recovered[k, :T]
                zw_lp = signal.filtfilt(b, a, zw)
                # Normalise low-passed z_W to GT drift std for visual comparison.
                s = gt_drift_show[k].std() / max(zw_lp.std(), 1e-6)
                ax.plot(
                    zw_lp * s, color="tab:orange", linewidth=0.8, alpha=0.85, label="low-pass(recovered z_W) rescaled"
                )
            ax.axhline(0, color="grey", linewidth=0.4)
            ax.set_ylabel(f"z_W[{k}]")
            ax.legend(loc="upper right", fontsize=8)
        axes[-1].set_xlabel("timestep")
        fig.suptitle("Slow mean-drift signal (GT vs low-pass of recovered z_W)")
        fig.tight_layout()
        fig.savefig(path / "slow_drift.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved slow_drift.png")

    def plot_slow_variance_env(self, learner, path):
        """GT variance envelope vs rolling-window std of recovered z_W."""
        env = getattr(learner, "gt_slow_variance_env", None)
        if env is None:
            return
        path = Path(path)
        inner = getattr(learner.model, "module", learner.model)
        try:
            ae = inner.autoencoder
            w_dec = ae.get_w_decoder().detach().cpu().numpy()[0]
            n_climate = getattr(inner, "n_climate_latents", inner.d_z)
            w_climate = w_dec[:, :n_climate]
            z_w_recovered = np.linalg.pinv(w_climate) @ self._normalise_like_training(learner, learner.savar_data_full)
        except Exception as exc:
            logger.warning("[plot_slow_variance_env] recovering z_W failed: %s", exc)
            return

        T = z_w_recovered.shape[1]
        transient = max(0, env.shape[0] - T)
        env_show = env[transient:]

        win = 200
        # Rolling std of each recovered z_W latent
        rstd = np.zeros_like(z_w_recovered)
        for t in range(T):
            lo = max(0, t - win // 2)
            hi = min(T, t + win // 2)
            window = z_w_recovered[:, lo:hi]
            rstd[:, t] = window.std(axis=1)
        # Average across latents & normalise to env mean for the overlay
        rstd_mean = rstd.mean(axis=0)
        rstd_mean_normed = rstd_mean / (rstd_mean.mean() + 1e-12) * env_show.mean()

        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(env_show, color="black", linewidth=0.9, label="GT slow variance envelope")
        ax.plot(
            rstd_mean_normed,
            color="tab:orange",
            linewidth=0.9,
            alpha=0.85,
            label=f"rolling-std of recovered z_W (win={win}), normalised",
        )
        ax.set_xlabel("timestep")
        ax.set_ylabel("relative std")
        ax.set_title("Slow variance envelope — GT vs rolling std of recovered z_W")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path / "slow_variance_env.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved slow_variance_env.png")

    def plot_psd_by_variable(self, learner, path, nperseg: int = 512):
        """
        PSDs of z_W, z_T (from head), forcing trajectories on one axis.

        Low-frequency shoulder marks slow-dynamics band. Same-axis view lets the mentor quickly see which band each
        variable dominates.
        """
        path = Path(path)
        inner = getattr(learner.model, "module", learner.model)
        try:
            ae = inner.autoencoder
            w_dec = ae.get_w_decoder().detach().cpu().numpy()[0]
            n_climate = getattr(inner, "n_climate_latents", inner.d_z)
            w_climate = w_dec[:, :n_climate]
            z_w_recovered = np.linalg.pinv(w_climate) @ self._normalise_like_training(
                learner, learner.savar_data_full
            )  # (n_climate, T)
        except Exception as exc:
            logger.warning("[plot_psd_by_variable] recovering z_W failed: %s", exc)
            return

        # z_T from head, applied to recovered z_W.
        temp_head = getattr(inner, "temp_head", None)
        z_t = None
        if temp_head is not None:
            try:
                L_TW = temp_head.L_TW.detach().cpu().numpy()
                z_t = L_TW @ z_w_recovered
            except Exception as exc:
                logger.warning("[plot_psd_by_variable] z_T computation failed: %s", exc)

        # Forcings from datamodule / savar.
        savar = getattr(getattr(learner, "datamodule", None), "savar", None)
        co2_traj = getattr(savar, "co2_latent_trajectory", None) if savar is not None else None
        aer_traj = getattr(savar, "aerosol_latent_trajectory", None) if savar is not None else None

        def _psd(sig1d):
            f, p = signal.welch(sig1d, fs=1.0, nperseg=min(nperseg, len(sig1d)))
            return f, p

        fig, ax = plt.subplots(figsize=(9, 5))
        # Plot per-latent, colour-coded by group.
        for k in range(z_w_recovered.shape[0]):
            f, p = _psd(z_w_recovered[k])
            ax.loglog(f, p, color="tab:blue", alpha=0.5, linewidth=0.8, label="z_W" if k == 0 else None)
        if z_t is not None:
            for k in range(z_t.shape[0]):
                f, p = _psd(z_t[k])
                ax.loglog(f, p, color="tab:orange", alpha=0.7, linewidth=0.9, label="z_T" if k == 0 else None)
        if co2_traj is not None:
            for k in range(co2_traj.shape[0]):
                f, p = _psd(co2_traj[k])
                ax.loglog(f, p, color="tab:red", alpha=0.7, linewidth=0.9, label="CO2" if k == 0 else None)
        if aer_traj is not None:
            for k in range(aer_traj.shape[0]):
                f, p = _psd(aer_traj[k])
                ax.loglog(f, p, color="tab:green", alpha=0.7, linewidth=0.9, label="aerosol" if k == 0 else None)
        ax.set_xlabel("frequency (cycles/timestep)")
        ax.set_ylabel("PSD")
        ax.set_title("Power spectral density by variable (log-log)")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(path / "psd_by_variable.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved psd_by_variable.png")

    def plot_sparsity(self, learner, save=False):
        """
        Override parent method to handle SAVAR-specific plotting completely.

        This avoids conflicts with parent's SAVAR handling by implementing the full plotting logic for SAVAR
        experiments.
        """
        # Save coordinates
        np.save(learner.plots_path / "coordinates.npy", learner.coordinates)

        if save:
            self.save(learner)

        # 1. Plot learning curves (same for all experiments)
        if learner.latent:
            self.plot_learning_curves(
                train_loss=learner.train_loss_list,
                train_recons=learner.train_recons_list,
                train_kl=learner.train_kl_list,
                valid_loss=learner.valid_loss_list,
                valid_recons=learner.valid_recons_list,
                valid_kl=learner.valid_kl_list,
                best_metrics=learner.best_metrics,
                iteration=learner.iteration,
                plot_through_time=learner.plot_params.plot_through_time,
                path=learner.plots_path,
            )

            # Plot penalties and losses
            losses = [
                {"name": "tr ortho", "data": learner.train_ortho_cons_list, "s": ":"},
                {"name": "mu ortho", "data": learner.mu_ortho_list, "s": ":"},
                {"name": "tr sparsity", "data": learner.train_sparsity_cons_list, "s": ":"},
                {"name": "tr var adj", "data": learner.train_transition_var_list, "s": ":"},
                {"name": "mu sparsity", "data": learner.mu_sparsity_list, "s": ":"},
            ]
            self.plot_learning_curves2(
                losses=losses,
                iteration=learner.iteration,
                plot_through_time=learner.plot_params.plot_through_time,
                path=learner.plots_path,
                fname="penalties",
                yaxis_log=True,
            )

            losses = [
                {"name": "tr loss", "data": learner.train_loss_list, "s": "-."},
                {"name": "tr recons", "data": learner.train_recons_list, "s": "-"},
                {"name": "val recons", "data": learner.valid_recons_list, "s": "-"},
                {"name": "KL", "data": learner.train_kl_list, "s": "-"},
                {"name": "val loss", "data": learner.valid_loss_list, "s": "-."},
                {"name": "tr ELBO", "data": learner.train_elbo_list, "s": "-."},
                {"name": "val ELBO", "data": learner.valid_elbo_list, "s": "-."},
            ]
            self.plot_learning_curves2(
                losses=losses,
                iteration=learner.iteration,
                plot_through_time=learner.plot_params.plot_through_time,
                path=learner.plots_path,
                fname="losses",
            )

            logvar = [
                {"name": "logvar encoder", "data": learner.logvar_encoder_tt, "s": "-"},
                {"name": "logvar decoder", "data": learner.logvar_decoder_tt, "s": "-"},
                {"name": "logvar transition", "data": learner.logvar_transition_tt, "s": "-"},
            ]
            self.plot_learning_curves2(
                losses=logvar,
                iteration=learner.iteration,
                plot_through_time=learner.plot_params.plot_through_time,
                path=learner.plots_path,
                fname="logvar",
            )

        # 2. SAVAR-specific: prepare context and plot original data
        logger.info("Preparing SAVAR-specific visualizations")
        modes_gt = self.prepare_savar_context(learner)

        # 3. Get adjacency matrices
        adj = learner.model.module.get_adj().cpu().detach().numpy()
        adj_w = learner.model.module.autoencoder.get_w_decoder().cpu().detach().numpy()
        adj_w2 = learner.model.module.autoencoder.get_w_encoder().cpu().detach().numpy()

        # 4. Plot SAVAR adjacency matrix with spatial alignment
        self.plot_adjacency_matrix_savar(
            learner=learner,
            mat1=adj,
            mat2=learner.datamodule.savar_gt_adj,
            modes_gt=modes_gt,
            modes_inferred=adj_w,
            path=learner.plots_path,
            name_suffix="transition",
            no_gt=False,
            iteration=learner.iteration,
            plot_through_time=learner.plot_params.plot_through_time,
        )

        # 5. Plot weight matrices
        if learner.latent:
            # Plot decoder and encoder weight matrices
            self.plot_adjacency_matrix_w(adj_w, None, learner.plots_path, "w", no_gt=True)
            adj_w2 = np.swapaxes(adj_w2, 1, 2)
            self.plot_adjacency_matrix_w(adj_w2, None, learner.plots_path, "encoder_w", no_gt=True)

            # Plot SAVAR feature maps (spatial patterns of learned latents)
            self.plot_savar_feature_maps(
                learner,
                adj_w,
                coordinates=learner.coordinates,
                iteration=learner.iteration,
                plot_through_time=learner.plot_params.plot_through_time,
                path=learner.plots_path,
            )

            # GT vs learned per-mode signal strength
            if modes_gt is not None and hasattr(learner, "savar_params") and learner.savar_params is not None:
                n_climate = learner.savar_params.n_per_col**2
                try:
                    self.plot_climate_mode_strength_recovered(
                        learner,
                        modes_gt=modes_gt,
                        w_decoder=adj_w,
                        n_climate=n_climate,
                        iteration=learner.iteration,
                        plot_through_time=learner.plot_params.plot_through_time,
                        path=learner.plots_path,
                    )
                except Exception as exc:
                    logger.warning("plot_climate_mode_strength_recovered failed: %s", exc, exc_info=True)

                try:
                    self.plot_forcing_strength_recovered(
                        learner,
                        iteration=learner.iteration,
                        plot_through_time=learner.plot_params.plot_through_time,
                        path=learner.plots_path,
                    )
                except Exception as exc:
                    logger.warning("plot_forcing_strength_recovered failed: %s", exc, exc_info=True)

            # Plot decoder connectivity heatmap (NEW)
            self.plot_decoder_connectivity_heatmap(
                learner,
                adj_w,
                iteration=learner.iteration,
                plot_through_time=learner.plot_params.plot_through_time,
                path=learner.plots_path,
            )

            # --- Multivar SAVAR v2: end-of-training diagnostic suite. -----------
            # All calls guard on artefact presence internally, so this is a no-op
            # on legacy runs. Wrapped in try/except individually so one plot
            # failing doesn't skip the rest.
            if getattr(learner, "gt_temp_field", None) is not None:
                logger.info("Running v2 end-of-training plots (Temp + Gamma)")
                v2_plots = [
                    ("plot_temp_L_matrices", (learner, learner.plots_path)),
                    (
                        "plot_temp_reconstruction",
                        (learner, learner.datamodule, learner.lat, learner.lon, learner.plots_path),
                    ),
                    ("plot_temp_mode_strength_recovered", (learner, learner.plots_path)),
                    ("plot_gamma_shape", (learner, learner.datamodule, learner.plots_path)),
                    ("plot_precip_predictive_distribution", (learner, learner.datamodule, learner.plots_path)),
                    ("plot_temp_latent_forcing_response", (learner, learner.plots_path)),
                ]
                for name, args in v2_plots:
                    try:
                        getattr(self, name)(*args)
                    except Exception as exc:
                        logger.warning("[v2 plots @ end] %s failed: %s", name, exc, exc_info=True)

            if getattr(learner, "gt_slow_drift", None) is not None:
                logger.info("Running slow-dynamics diagnostics")
                for name, args in [
                    ("plot_slow_drift", (learner, learner.plots_path)),
                    ("plot_slow_variance_env", (learner, learner.plots_path)),
                    ("plot_psd_by_variable", (learner, learner.plots_path)),
                ]:
                    try:
                        getattr(self, name)(*args)
                    except Exception as exc:
                        logger.warning("[slow-dyn plots @ end] %s failed: %s", name, exc, exc_info=True)

        # Standing diagnostic: does the graph keep the structure its own latents contain?
        # Cheap and always on — the gap it exposes was invisible in every other plot.
        try:
            self.plot_edge_recoverability_audit(
                learner=learner,
                adj=adj,
                iteration=learner.iteration,
                path=learner.plots_path,
                plot_through_time=learner.plot_params.plot_through_time,
            )
        except Exception as exc:  # never let a diagnostic kill a run
            logger.warning("[edge audit] skipped: %s", exc)

        logger.info("Completed SAVAR-specific plotting")


def plot_climate_mode_strength(
    data_field: np.ndarray,
    mode_weights: np.ndarray,
    save_dir: Path,
    scenario: Optional[str] = None,
    smooth_window: int = 200,
    start_year: float = 1850.0,
    end_year: float = 2100.0,
    historical_end_year: float = 2014.0,
    filename: str = "climate_mode_strength.png",
) -> None:
    """
    Plot smoothed |amplitude| of each climate mode on a single axis.

    Projects ``data_field`` (spatial, time) onto the spatial pattern of every
    climate mode in ``mode_weights`` (n_modes, nx, ny) to recover the per-mode
    latent trajectory, then plots a rolling-mean ``|amplitude|`` per mode along
    a year axis spanning ``[start_year, end_year]``.
    """
    save_dir = Path(save_dir)
    n_modes = mode_weights.shape[0]
    W = mode_weights.reshape(n_modes, -1).astype(np.float64)
    norms = (W * W).sum(axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    latents = (W @ data_field) / norms  # (n_modes, T)

    total_steps = latents.shape[1]
    years = np.linspace(start_year, end_year, total_steps)

    if smooth_window > 1:
        kernel = np.ones(smooth_window) / smooth_window
        strengths = np.stack([np.convolve(np.abs(latents[m]), kernel, mode="same") for m in range(n_modes)])
    else:
        strengths = np.abs(latents)

    fig, ax = plt.subplots(figsize=(9, 5))
    cmap = plt.get_cmap("tab10" if n_modes <= 10 else "tab20")
    for m in range(n_modes):
        ax.plot(years, strengths[m], label=f"mode {m}", linewidth=1.8, color=cmap(m % cmap.N))

    title = "Climate mode signal strength"
    if scenario:
        title += f" — scenario={scenario}"
    ax.set_title(title)
    ax.set_xlabel("year")
    ax.set_ylabel("|mode amplitude| (rolling mean)")
    if start_year <= historical_end_year <= end_year:
        ax.axvline(
            historical_end_year,
            color="grey",
            linestyle=":",
            alpha=0.6,
            label=f"{int(historical_end_year)} (historical end)",
        )
    ax.legend(ncol=2, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / filename, dpi=150)
    plt.close(fig)
    logger.info("Saved climate-mode strength plot to %s", save_dir / filename)
