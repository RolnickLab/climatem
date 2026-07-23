"""
Precipitation generation for multi-variable SAVAR (v3 design).

Phase 1: data-generation only. Adds an optional precipitation field
alongside the existing SLP (savar.npy) output. The data loader and model
are not yet aware of precipitation — they continue to read only SLP.

Architecture (agreed at the 2026-06 meeting, simpler than the doc's v3):

    z_W (SLP latents)      —— existing SAVAR AR + forcings (unchanged)
    z_F (CO2 + aerosol)    —— existing SAVAR forcing latents (unchanged)
    z_P (precipitation)    —— NEW: downstream-only latents, no AR self-loops
                              parents: local z_W ONLY (kernel-weighted)
                              NOTE: forcings act on z_P only transitively through
                              z_W — there are no direct z_F → z_P edges, per
                              the agreed design.

    z_P(t) = link_coeffs @ z_W(t) + epsilon_latent     (lag=0, same time)
    P(x, t) = W_P @ z_P(t) + epsilon_obs

This module is GATED. `savarParams.enable_precip=False` by default, so toggling
the flag is the only switch needed to disable. Deleting the feature means
dropping this file + the single call site in `generate_save_savar_data`.

All log messages from this module are prefixed with `[PRECIP]` for grep-ability.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from climatem.synthetic_data.utils import create_random_mode
from climatem.utils import get_logger

logger = get_logger(__name__)


# --- Defaults ---------------------------------------------------------------
# Promoted to module-level constants (not config knobs yet) to keep the public
# surface minimal for the first iteration. If/when we need to ablate these,
# promote to savarParams.
DEFAULT_N_PRECIP_MODES = 4
DEFAULT_KERNEL_SIGMA = 0.18  # in normalized [0, 1] grid units. 0.18 → local 1-to-1 SLP→precip coupling given the current mode geometry (nearest SLP mode ~0.04 away, next ~0.48). 0.30 (old) reached the far modes → 12/16-dense weak-tail graph. See PROJECT_STATE §precip-locality.
DEFAULT_STRENGTH_SLP = 0.40  # max link coefficient SLP -> P (before kernel decay)
DEFAULT_LINK_THRESHOLD = 0.05  # prune links below this magnitude
DEFAULT_LATENT_NOISE_STD = 0.05
DEFAULT_OBS_NOISE_SCALE = 0.10
DEFAULT_NOISE_DISTRIBUTION = "gaussian"  # "gaussian" | "gamma"


# --- Geometry helpers -------------------------------------------------------


def _slp_mode_centres(n_per_col: int) -> np.ndarray:
    """
    Return centres of the n_per_col × n_per_col SLP mode grid in [0, 1]^2.

    Row-major ordering matches the loop in generate_savar_datasets:
        idx = k * n_per_col + j  for k in rows, j in cols.
    """
    coords = []
    for k in range(n_per_col):
        for j in range(n_per_col):
            coords.append(((k + 0.5) / n_per_col, (j + 0.5) / n_per_col))
    return np.asarray(coords)


def _template_centre(template_2d: np.ndarray, nx: int, ny: int) -> Tuple[float, float]:
    """Return the |argmax| of a 2-D spatial template in normalized [0, 1] coords."""
    flat_idx = int(np.argmax(np.abs(template_2d)))
    row, col = np.unravel_index(flat_idx, (nx, ny))
    return ((row + 0.5) / nx, (col + 0.5) / ny)


def _gaussian_kernel(distance: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-(distance**2) / (2.0 * sigma**2))


# --- Builders ---------------------------------------------------------------


def build_precip_modes(
    n_precip_modes: int,
    nx: int,
    ny: int,
    comp_size: int,
    n_per_col: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Build W_P spatial templates for precipitation modes.

    Reuses the n_per_col × n_per_col grid that SLP uses; picks `n_precip_modes`
    distinct grid slots (without replacement) and places a random Gaussian
    blob in each. Returns shape (n_precip_modes, nx, ny).
    """
    if n_precip_modes <= 0:
        return np.zeros((0, nx, ny))
    n_slots = n_per_col**2
    if n_precip_modes > n_slots:
        raise ValueError(
            f"[PRECIP] n_precip_modes ({n_precip_modes}) > n_per_col**2 ({n_slots}). "
            "Reduce n_precip_modes or raise n_per_col."
        )

    slot_ids = rng.choice(n_slots, size=n_precip_modes, replace=False)
    modes = np.zeros((n_precip_modes, nx, ny))
    for p_idx, slot in enumerate(slot_ids):
        k = slot // n_per_col
        j = slot % n_per_col
        x_start = k * comp_size
        y_start = j * comp_size
        modes[p_idx, x_start : x_start + comp_size, y_start : y_start + comp_size] = create_random_mode(
            (comp_size, comp_size), random=True
        )
    return modes


def build_precip_links(
    precip_centres: np.ndarray,
    slp_centres: np.ndarray,
    kernel_sigma: float = DEFAULT_KERNEL_SIGMA,
    base_strength_slp: float = DEFAULT_STRENGTH_SLP,
    threshold: float = DEFAULT_LINK_THRESHOLD,
) -> np.ndarray:
    """
    Build the (n_precip, n_slp) link coefficient matrix.

    z_P parents = z_W ONLY. Weights are Gaussian-kernel-decayed by mode-centre
    distance; below ``threshold`` they're pruned to 0. Forcings affect z_P only
    transitively through z_W — there are no direct z_F → z_P edges (per the
    agreed design).
    """
    n_precip = precip_centres.shape[0]
    n_slp = slp_centres.shape[0]
    coeffs = np.zeros((n_precip, n_slp))
    for p in range(n_precip):
        dists = np.linalg.norm(slp_centres - precip_centres[p], axis=1)
        weights = _gaussian_kernel(dists, kernel_sigma) * base_strength_slp
        weights[weights < threshold] = 0.0
        coeffs[p, :] = weights
    return coeffs


# --- Dynamics & decode ------------------------------------------------------


def compute_precip_latents(
    z_slp: np.ndarray,
    link_coeffs: np.ndarray,
    noise_std: float,
    lag: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Compute z_P(t) = link_coeffs @ z_slp(t-lag) + eps.

    z_slp: (n_slp, T)
    link_coeffs: (n_precip, n_slp)

    First ``lag`` timesteps are zero (no parent history). Returns (n_precip, T).
    """
    n_precip = link_coeffs.shape[0]
    T = z_slp.shape[1]
    z_p = np.zeros((n_precip, T))
    for t in range(lag, T):
        deterministic = link_coeffs @ z_slp[:, t - lag]
        noise = rng.normal(scale=noise_std, size=n_precip)
        z_p[:, t] = deterministic + noise
    return z_p


def decode_precip_field(
    z_p: np.ndarray,
    w_p: np.ndarray,
    noise_distribution: str,
    obs_noise_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Decode z_P → P field: P(x, t) = W_P @ z_P(t) + epsilon.

    z_p: (n_precip, T)
    w_p: (n_precip, nx, ny)
    Returns (nx * ny, T) — same layout as savar.npy.

    `noise_distribution` ∈ {"gaussian", "gamma"}. "gamma" subtracts the mean so
    the noise is centered (anomaly-style), keeping the framing consistent with
    SAVAR's anomaly outputs while still being right-skewed. Legacy v1 path —
    for v2 (Gamma likelihood with Temp-driven shape) use
    :func:`decode_precip_field_gamma_v2` instead.
    """
    n_precip, nx, ny = w_p.shape
    w_flat = w_p.reshape(n_precip, nx * ny)  # (n_precip, spatial)
    deterministic = w_flat.T @ z_p  # (spatial, T)

    if noise_distribution == "gaussian":
        noise = rng.normal(scale=obs_noise_scale, size=deterministic.shape)
    elif noise_distribution == "gamma":
        shape_k = 2.0
        scale_theta = obs_noise_scale / np.sqrt(shape_k)
        raw = rng.gamma(shape=shape_k, scale=scale_theta, size=deterministic.shape)
        noise = raw - shape_k * scale_theta  # zero-mean
    else:
        raise ValueError(f"[PRECIP] Unknown noise_distribution '{noise_distribution}'. Use 'gaussian' or 'gamma'.")

    return deterministic + noise


def _softplus(x: np.ndarray) -> np.ndarray:
    """Numerically stable softplus."""
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, a_min=-30.0, a_max=20.0))))


def decode_precip_field_gamma_v2(
    z_p: np.ndarray,
    z_t: np.ndarray,
    w_p: np.ndarray,
    w_k_gt: np.ndarray,
    k_min: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """v2 decoder: strictly positive Gamma-distributed precip.

    Mean μ(x, t)   = softplus(W_P · z_P(t))                (SLP-driven, via z_P)
    Shape k(x, t)  = softplus(W_k_gt · z_T(t)) + k_min     (Temp-driven, per-pixel)
    Precip(x, t)   ~ Gamma(shape=k, scale=μ/k)

    This is the ground-truth mirror of what the model's PrecipHead computes
    at training time (with learnable W_k in place of W_k_gt). The Gamma sample
    is drawn per pixel per timestep, so returned values are always > 0.

    Args
    ----
    z_p    : (n_precip, T)
    z_t    : (n_temp, T)
    w_p    : (n_precip, nx, ny)   — spatial templates for the mean channel
    w_k_gt : (nx * ny, n_temp)    — spatial projector for the shape channel
    k_min  : float                — floor on the Gamma shape parameter

    Returns
    -------
    (nx * ny, T) strictly positive precipitation field.
    """
    n_precip, nx, ny = w_p.shape
    n_pixels = nx * ny
    w_p_flat = w_p.reshape(n_precip, n_pixels)  # (n_precip, spatial)

    # Mean channel: μ = softplus(W_P^T · z_P), shape (spatial, T)
    linear_mean = w_p_flat.T @ z_p
    mu = _softplus(linear_mean)
    mu = np.clip(mu, a_min=1e-6, a_max=None)

    # Shape channel: k = softplus(W_k_gt · z_T) + k_min, shape (spatial, T)
    linear_shape = w_k_gt @ z_t
    k = _softplus(linear_shape) + k_min

    # Gamma sample per pixel per timestep. numpy.random.gamma parameterizes
    # by (shape, scale) with mean = shape*scale = k * (μ/k) = μ.
    scale = mu / k
    precip = rng.gamma(shape=k, scale=scale)
    return precip


# --- High-level orchestrator -----------------------------------------------


def generate_precipitation(
    slp_field: np.ndarray,
    mode_weights: np.ndarray,
    n_per_col: int,
    comp_size: int,
    nx: int,
    ny: int,
    save_dir: Path,
    random_seed: int,
    *,
    n_precip_modes: int = DEFAULT_N_PRECIP_MODES,
    kernel_sigma: float = DEFAULT_KERNEL_SIGMA,
    base_strength_slp: float = DEFAULT_STRENGTH_SLP,
    link_threshold: float = DEFAULT_LINK_THRESHOLD,
    latent_noise_std: float = DEFAULT_LATENT_NOISE_STD,
    obs_noise_scale: float = DEFAULT_OBS_NOISE_SCALE,
    noise_distribution: str = DEFAULT_NOISE_DISTRIBUTION,
    # v2 (Gamma likelihood) inputs. When both z_t and w_k_gt are provided,
    # the Gamma path is used and noise_distribution / obs_noise_scale are ignored.
    z_t: Optional[np.ndarray] = None,
    w_k_gt: Optional[np.ndarray] = None,
    gamma_k_min: float = 0.5,
    # Target std of the pre-softplus mean logits (W_P·z_P) in the Gamma path.
    # Without rescaling, create_random_mode blob amplitudes give logit std
    # ~0.01: softplus barely moves off ln(2) and the mean channel is
    # unrecoverable (oracle head explains 0.0% of precip variance). std=1.0
    # makes μ range ≈ softplus(±1) ≈ 0.31–1.31 — visible against Gamma noise.
    mean_logit_std: float = 1.0,
) -> dict:
    """
    Build precipitation modes/links, compute z_P, decode to grid, save artefacts.

    Two decoder paths:

      * **Legacy (Gaussian or centered-Gamma noise)** — when ``z_t`` and
        ``w_k_gt`` are None. Precip is real-valued (can be negative) and
        decoded via :func:`decode_precip_field`.
      * **v2 (Gamma likelihood)** — when both ``z_t`` and ``w_k_gt`` are
        provided. Precip is strictly positive and decoded via
        :func:`decode_precip_field_gamma_v2`. In this mode the shape of the
        Gamma is Temp-driven (via ``w_k_gt @ z_t``), consistent with the
        model's PrecipHead. This is the v2 architecture — see
        docs/MULTIVAR_V2_GUIDE.md.

    Returns a dict mapping artefact name → saved Path.

    Inputs:
        slp_field: (spatial, T) — typically `savar_model.data_field`
        mode_weights: (n_slp, nx, ny) — SLP mixing matrix W_slp

    z_P parents are z_W only — forcings act on z_P transitively via z_W, and
    Temp only enters via the Gamma shape channel (not via z_P).
    """
    save_dir = Path(save_dir)
    rng = np.random.default_rng(random_seed)
    n_slp = mode_weights.shape[0]
    T = slp_field.shape[1]
    use_gamma_v2 = z_t is not None and w_k_gt is not None

    logger.info(
        "[PRECIP] start: n_precip=%d, kernel_sigma=%.3f, decoder=%s, T=%d",
        n_precip_modes,
        kernel_sigma,
        "gamma_v2" if use_gamma_v2 else noise_distribution,
        T,
    )

    # --- Spatial templates ---
    w_p = build_precip_modes(n_precip_modes, nx, ny, comp_size, n_per_col, rng)

    # --- Mode centres for kernel-weighted links ---
    slp_centres = _slp_mode_centres(n_per_col)
    precip_centres = np.asarray([_template_centre(w_p[p], nx, ny) for p in range(n_precip_modes)])

    # --- Link coefficients (z_W -> z_P only) ---
    link_coeffs = build_precip_links(
        precip_centres=precip_centres,
        slp_centres=slp_centres,
        kernel_sigma=kernel_sigma,
        base_strength_slp=base_strength_slp,
        threshold=link_threshold,
    )
    logger.info(
        "[PRECIP] link_coeffs shape=%s, nonzero=%d / %d",
        link_coeffs.shape,
        int(np.count_nonzero(link_coeffs)),
        link_coeffs.size,
    )

    # --- z_W trajectory: project SLP field onto mode weights ---
    z_slp = mode_weights.reshape(n_slp, -1) @ slp_field  # (n_slp, T)

    # --- z_P trajectory (lag=0, matches the agreed design) ---
    z_p = compute_precip_latents(
        z_slp=z_slp,
        link_coeffs=link_coeffs,
        noise_std=latent_noise_std,
        lag=0,
        rng=rng,
    )

    # --- Decode to grid ---
    if use_gamma_v2:
        # Rescale W_P so the mean-channel logits are recoverable (see param doc).
        # Measured on active pixels only; the rescaled W_P is what gets saved,
        # so the model's frozen decoder stays consistent with the data.
        w_p_flat_tmp = w_p.reshape(n_precip_modes, -1)
        logits = w_p_flat_tmp.T @ z_p
        active = np.abs(w_p_flat_tmp).sum(axis=0) > 0
        logit_std = logits[active].std() if active.any() else logits.std()
        if logit_std > 1e-12:
            w_p = w_p * (mean_logit_std / logit_std)
            logger.info(
                "[PRECIP] rescaled W_P by %.2f: active-pixel logit std %.4f → %.2f",
                mean_logit_std / logit_std,
                logit_std,
                mean_logit_std,
            )
        pr_field = decode_precip_field_gamma_v2(
            z_p=z_p,
            z_t=z_t,
            w_p=w_p,
            w_k_gt=w_k_gt,
            k_min=gamma_k_min,
            rng=rng,
        )
        logger.info(
            "[PRECIP] v2 Gamma decoder: pr_min=%.4f, pr_mean=%.4f, pr_max=%.4f",
            float(pr_field.min()),
            float(pr_field.mean()),
            float(pr_field.max()),
        )
    else:
        pr_field = decode_precip_field(
            z_p=z_p,
            w_p=w_p,
            noise_distribution=noise_distribution,
            obs_noise_scale=obs_noise_scale,
            rng=rng,
        )

    # --- Save artefacts ---
    paths = {
        "pr": save_dir / "pr.npy",
        "precip_mode_weights": save_dir / "precip_mode_weights.npy",
        "precip_z_latent": save_dir / "precip_z_latent_trajectory.npy",
        "precip_link_coeffs": save_dir / "precip_link_coeffs.npy",
    }
    np.save(paths["pr"], pr_field)
    np.save(paths["precip_mode_weights"], w_p)
    np.save(paths["precip_z_latent"], z_p)
    np.save(paths["precip_link_coeffs"], link_coeffs)
    logger.info("[PRECIP] saved %d artefacts to %s", len(paths), save_dir)

    return paths
