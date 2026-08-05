"""
Temperature generation for multi-variable SAVAR v2.

Adds a Temp intermediate latent block between SLP and Precip:

    z_W (SLP)   —— existing SAVAR AR + forcings (unchanged)
    z_F         —— existing SAVAR forcing latents (unchanged)
    z_T (Temp)  —— NEW: AR + z_W(t) parents + direct forcing parents
                    z_T(t) = L_TT @ z_T(t-1) + L_TW @ z_W(t)
                             + L_TF_co2 · co2(t) + L_TF_aer · aer(t) + eps
    z_P (Precip) — unchanged upstream (still z_W-only for its mean channel);
                   its GAMMA SHAPE is projected from z_T via W_k_gt (built here).

Decoded observations:
    Temp(x, t)  = W_T @ z_T(t) + eps            (Gaussian obs noise)
    Precip mean μ(x, t)     = softplus(W_P @ z_P(t))
    Precip shape k(x, t)    = softplus(W_k_gt @ z_T(t))  clamped >= k_min
    Precip(x, t)            ~ Gamma(shape=k, scale=μ/k)

This module is GATED by ``savarParams.enable_temp``. When False, nothing here is
called and the pipeline behaves as before.

All log messages from this module are prefixed with ``[TEMP]`` for grep-ability.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from climatem.synthetic_data.utils import create_random_mode
from climatem.utils import get_logger

logger = get_logger(__name__)


# --- Defaults ---------------------------------------------------------------
# Kept module-level (not exposed via config) for defaults that we haven't yet
# needed to ablate. Promote to savarParams if that changes.
# SLP -> Temp coupling width, in normalized [0, 1] grid units. 0.20 gives each Temp
# mode its ~4 spatially adjacent SLP drivers. The old 0.35 barely decayed over the
# domain (mode-centre distances are min 0.24 / median 0.53 / max 0.97), producing a
# 93%-dense near-complete-bipartite block: almost no causal structure to discover, and
# Temp latents that are near-copies of the same positive sum of all SLP latents. Same
# defect, and same fix, as precip_kernel_sigma (0.30 -> 0.18). See PROJECT_STATE.
DEFAULT_KERNEL_SIGMA_SLP_TO_TEMP = 0.20
DEFAULT_LINK_THRESHOLD = 0.05  # prune |L_TW| below this
# Real SLP -> temperature coupling is DIPOLAR: advection warms one flank of a pressure
# centre and cools the other (positive NAO = mild NW Europe AND cold Greenland). An
# all-positive L_TW makes every Temp mode a positive sum of its SLP drivers, which is
# both unphysical and a direct source of Temp-latent collinearity. L_TT off-diagonals
# already carry random signs; this gives L_TW the same treatment.
DEFAULT_TEMP_LINK_SIGNED = True
# Fraction of a Temp mode's NON-adjacent SLP modes that become a long-range
# "teleconnection" link. A pure distance kernel cannot express ENSO-type remote
# forcing, which is a real and STRONG feature of the climate system. Magnitudes are
# drawn from the same range as local links (a teleconnection is a strong remote
# driver, not a weak one) — a kernel-decayed remote link would sit below the
# identifiability floor and silently corrupt recall.
DEFAULT_TEMP_TELECONNECTION_PROB = 0.10
# Random displacement of each Temp mode centre, as a fraction of comp_size, applied on
# top of the deterministic half-tile offset. The perfectly regular grid puts every Temp
# mode exactly equidistant from its 4 nearest SLP modes, so a narrow kernel yields
# edges of IDENTICAL magnitude — an artifact with no counterpart in real data, where a
# region has one dominant driver plus weaker secondaries. Jitter breaks the degeneracy
# and produces a natural magnitude hierarchy. Bounded well below 0.5 so modes stay
# spatially separable (Hungarian mode-alignment must keep working).
DEFAULT_TEMP_MODE_JITTER_FRAC = 0.15
# Magnitude range for ALL L_TW edges (local and teleconnection alike). The kernel decides
# WHICH edges exist and their relative ORDERING; this range decides their scale.
#
# Set from a MEASURED result, not a guess: scripts/measure_edge_identifiability.py on the
# [9,5] run found recovery of 57%/60% below |coef| 0.222 but 83%/100% above it, i.e. the
# identifiability floor sits at |coef| ~ 0.222. With the previous natural kernel range
# (0.146-0.255) roughly half the local edges fell UNDER that floor, so they were labelled
# ground truth while being undetectable in principle — the exact recall corruption that
# temperature.py:180-186 warns about. Keeping the low end at 0.25 means every GT edge is
# fair to score against. NOTE this raises headline recall for reasons unrelated to method
# quality; the earlier stratified numbers are the honest comparison point.
DEFAULT_TEMP_LINK_MAGNITUDE_RANGE = (0.25, 0.40)
DEFAULT_LATENT_NOISE_STD = 0.05
DEFAULT_OBS_NOISE_SCALE = 0.10
# Target signal-to-noise ratio (std ratio) of the decoded deterministic Temp
# field vs the obs noise. W_T is rescaled at generation to hit this. Without
# it, create_random_mode blobs give per-pixel signal std ~0.007 against noise
# std 0.10 — a 99.5%-noise field where the optimal model head is zero and
# TempHead training provably collapses (oracle linear head explains 0.2%).
DEFAULT_TEMP_TARGET_SNR = 3.0
# Spatial displacement of Temp modes off the SLP mode grid, as a fraction of
# comp_size. 0.0 reproduces the original (degenerate) co-located layout.
DEFAULT_TEMP_MODE_OFFSET_FRAC = 0.5
# Off-diagonal L_TT structure: an edge exists with this probability, and when it
# does its magnitude is drawn from this range (comparable to the SLP link scale).
# Absent edges are EXACTLY zero so the GT adjacency is unambiguous.
DEFAULT_TEMP_OFF_DIAG_PROB = 0.25
DEFAULT_TEMP_OFF_DIAG_RANGE = (0.15, 0.30)


# --- Geometry helpers -------------------------------------------------------


def _grid_slot_centre(slot_idx: int, n_per_col: int) -> Tuple[float, float]:
    """Return the centre of grid slot ``slot_idx`` in normalized [0, 1]^2 coords."""
    k = slot_idx // n_per_col
    j = slot_idx % n_per_col
    return ((k + 0.5) / n_per_col, (j + 0.5) / n_per_col)


def _template_centre(template_2d: np.ndarray, nx: int, ny: int) -> Tuple[float, float]:
    """Return |argmax| of a 2-D spatial template in normalized [0, 1] coords."""
    flat_idx = int(np.argmax(np.abs(template_2d)))
    row, col = np.unravel_index(flat_idx, (nx, ny))
    return ((row + 0.5) / nx, (col + 0.5) / ny)


def _gaussian_kernel(distance: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-(distance**2) / (2.0 * sigma**2))


def _pixel_coords(nx: int, ny: int) -> np.ndarray:
    """
    Return an (nx*ny, 2) array of normalized [0, 1] pixel centre coordinates.

    Row-major, matching how ``savar.py`` and ``precipitation.py`` flatten fields.
    """
    xs = (np.arange(nx) + 0.5) / nx
    ys = (np.arange(ny) + 0.5) / ny
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([xx.ravel(), yy.ravel()], axis=1)


# --- Builders ---------------------------------------------------------------


def build_temp_modes(
    n_temp_modes: int,
    nx: int,
    ny: int,
    comp_size: int,
    n_per_col: int,
    rng: np.random.Generator,
    mode_offset_frac: float = DEFAULT_TEMP_MODE_OFFSET_FRAC,
    mode_jitter_frac: float = DEFAULT_TEMP_MODE_JITTER_FRAC,
    grid_multiplier: int = 1,
) -> np.ndarray:
    """
    Build W_T spatial templates for temperature modes.

    Temp modes occupy one tile each of an ``(n_per_col * grid_multiplier)`` square grid, chosen without replacement, with
    a random Gaussian blob in each. One blob per tile is what keeps the modes spatially separable — co-located
    temp/SLP modes measured 92-98% collinear and made the benchmark ill-posed.

    ``grid_multiplier`` decouples the temperature mode count from the SLP one. With the default of 1 the temp grid is
    the SLP grid, so at most ``n_per_col**2`` temp modes fit — which forces ``n_temp <= n_slp`` even though physically
    surface temperature has at least as many degrees of freedom as pressure (pressure is smooth and large-scale;
    temperature is not). A multiplier of ``m`` gives ``m**2`` times the tiles, proportionally smaller, so temperature
    can carry more modes than SLP while every mode still owns its own patch.

    Returns shape ``(n_temp_modes, nx, ny)``.
    """
    if n_temp_modes <= 0:
        return np.zeros((0, nx, ny))
    if grid_multiplier < 1:
        raise ValueError(f"[TEMP] grid_multiplier must be >= 1, got {grid_multiplier}.")

    npc_t = int(n_per_col * grid_multiplier)
    if nx % npc_t or ny % npc_t:
        raise ValueError(
            f"[TEMP] field {nx}x{ny} is not divisible by the temp grid {npc_t} "
            f"(n_per_col={n_per_col} * grid_multiplier={grid_multiplier}); tiles would be ragged."
        )
    cs_t = nx // npc_t  # temp tile size; equals comp_size when grid_multiplier == 1

    n_slots = npc_t**2
    if n_temp_modes > n_slots:
        raise ValueError(
            f"[TEMP] n_temp_modes ({n_temp_modes}) > available tiles ({n_slots}) on a "
            f"{npc_t}x{npc_t} temp grid. Raise savar_params.temp_grid_multiplier "
            f"(currently {grid_multiplier}) or n_per_col, or reduce n_temp_modes."
        )

    slot_ids = rng.choice(n_slots, size=n_temp_modes, replace=False)
    modes = np.zeros((n_temp_modes, nx, ny))
    for t_idx, slot in enumerate(slot_ids):
        k = slot // npc_t
        j = slot % npc_t
        x_start = k * cs_t
        y_start = j * cs_t
        modes[t_idx, x_start : x_start + cs_t, y_start : y_start + cs_t] = create_random_mode((cs_t, cs_t), random=True)

    # Displace the Temp modes off the SLP mode grid. Without this the tiles
    # coincide exactly and `create_random_mode` blobs are ~92-98% collinear with
    # the SLP modes (measured), which makes the benchmark ILL-POSED: with a shared
    # latent space no method can attribute variance to SLP vs Temp, and recovered
    # mode amplitudes leak across variable blocks. A half-tile offset is also the
    # physically sensible choice — thermal centres sit displaced from pressure
    # centres rather than on top of them. Wraparound keeps the field periodic.
    if mode_offset_frac:
        # Offset by a fraction of the TEMP tile, not the SLP tile. Identical when
        # grid_multiplier == 1; with a finer temp grid the analogous displacement is
        # half a temp tile, and using the SLP tile would jump a mode several tiles.
        shift_x = int(round(mode_offset_frac * cs_t))
        shift_y = int(round(mode_offset_frac * cs_t))
        modes = np.roll(modes, shift=(shift_x, shift_y), axis=(1, 2))

    # Per-mode random jitter on top of the uniform half-tile offset. The uniform shift
    # leaves every Temp mode exactly equidistant from its 4 nearest SLP modes, so a
    # narrow kernel gives edges of identical magnitude — a lattice artifact. Real
    # regions have one dominant driver plus weaker secondaries; jitter recreates that
    # hierarchy. Rolled per mode (not per field) so each Temp centre moves independently.
    if mode_jitter_frac:
        max_shift = mode_jitter_frac * cs_t  # temp tile, as above
        for t_idx in range(n_temp_modes):
            jx = int(round(rng.uniform(-max_shift, max_shift)))
            jy = int(round(rng.uniform(-max_shift, max_shift)))
            if jx or jy:
                modes[t_idx] = np.roll(modes[t_idx], shift=(jx, jy), axis=(0, 1))
    return modes


def build_temp_links(
    temp_centres: np.ndarray,
    slp_centres: np.ndarray,
    n_co2: int,
    n_aerosol: int,
    ar_diag_range: Tuple[float, float],
    slp_effect_strength: float,
    co2_effect_strength: float,
    aerosol_effect_strength: float,
    rng: np.random.Generator,
    kernel_sigma: float = DEFAULT_KERNEL_SIGMA_SLP_TO_TEMP,
    link_threshold: float = DEFAULT_LINK_THRESHOLD,
    off_diag_prob: float = DEFAULT_TEMP_OFF_DIAG_PROB,
    off_diag_range: Tuple[float, float] = DEFAULT_TEMP_OFF_DIAG_RANGE,
    link_signed: bool = DEFAULT_TEMP_LINK_SIGNED,
    teleconnection_prob: float = DEFAULT_TEMP_TELECONNECTION_PROB,
    magnitude_range: Tuple[float, float] = DEFAULT_TEMP_LINK_MAGNITUDE_RANGE,
) -> dict:
    """
    Build the four link matrices for z_T dynamics.

    Returns dict with keys:
      * ``L_TT``  : (n_temp, n_temp)  — Temp AR self-links. Diagonal-heavy
        (persistence in ``ar_diag_range``); sparse off-diagonal with small
        random magnitudes so temp modes gently interact.
      * ``L_TW``  : (n_temp, n_slp)   — SLP → Temp at lag 0, Gaussian-kernel-
        decayed by mode-centre distance and pruned below ``link_threshold``.
      * ``L_TF_co2`` : (n_temp, n_co2) — CO2 → Temp coefficients (POSITIVE, per
        the aerosol sign convention: forcing trajectories are positive, coeffs
        are positive; the physical sign lives in the CMIP preset).
      * ``L_TF_aer`` : (n_temp, n_aerosol) — aerosol → Temp coefficients (also
        POSITIVE, same convention).
    """
    n_temp = temp_centres.shape[0]
    n_slp = slp_centres.shape[0]

    # AR self-links: strong diagonal in ar_diag_range, SPARSE off-diagonal.
    # The off-diagonal must be a genuine causal structure — an edge is either
    # present with a detectable magnitude or exactly absent. Dense small Gaussian
    # noise (the previous behaviour, ~0.01-0.05 against a 0.6-0.8 diagonal) makes
    # the GT adjacency ill-defined: extract_adjacency_matrix binarises at
    # |coef| > 0.01, so that fog was labelled as 6/6 "GT edges" no method could
    # detect, corrupting the recall metric. Magnitudes here match the SLP link
    # scale (~0.2-0.4) so a present edge is genuinely findable.
    diag_low, diag_high = ar_diag_range
    diag = rng.uniform(diag_low, diag_high, size=n_temp)
    L_TT = np.diag(diag)
    for i in range(n_temp):
        for j in range(n_temp):
            if i != j and rng.random() < off_diag_prob:
                L_TT[i, j] = rng.uniform(*off_diag_range) * rng.choice([-1.0, 1.0])

    # SLP → Temp. Structure mirrors real teleconnections rather than a plain
    # distance kernel (see module docstring constants):
    #   * LOCAL links: kernel-decayed by mode-centre distance (advective coupling).
    #   * TELECONNECTION links: a small fraction of the remaining (non-local) pairs
    #     get a link regardless of distance, with magnitude drawn from the SAME range
    #     as local links — ENSO is a strong remote driver. Kernel-decaying it would
    #     put it below the identifiability floor and corrupt recall.
    #   * SIGNS: dipolar (advection warms one flank, cools the other).
    # `provenance` records, per edge, which mechanism produced it, so recovery can be
    # reported separately for local vs long-range edges instead of blended into one
    # number that hides whether a method can find remote causation at all.
    L_TW = np.zeros((n_temp, n_slp))
    provenance = np.full((n_temp, n_slp), "", dtype=object)
    mag_lo, mag_hi = magnitude_range
    for t in range(n_temp):
        dists = np.linalg.norm(slp_centres - temp_centres[t], axis=1)
        weights = _gaussian_kernel(dists, kernel_sigma) * slp_effect_strength
        is_local = weights >= link_threshold
        weights[~is_local] = 0.0
        L_TW[t, :] = weights
        provenance[t, is_local] = "local"

        # Long-range teleconnections drawn from the non-local remainder.
        remote_idx = np.flatnonzero(~is_local)
        for j in remote_idx:
            if rng.random() < teleconnection_prob:
                L_TW[t, j] = rng.uniform(mag_lo, mag_hi)
                provenance[t, j] = "teleconnection"

    # Lift LOCAL magnitudes into [mag_lo, mag_hi]. The kernel already chose which edges
    # exist and how they rank; this affine map only sets their scale, so the spatial
    # hierarchy (dominant driver + weaker secondaries) is preserved exactly while every
    # edge clears the measured identifiability floor. Teleconnections are already drawn
    # from the same range above, so local and remote links are scale-comparable — a
    # method cannot pick remote edges out by magnitude alone.
    local_mask = provenance == "local"
    if local_mask.any():
        vals = L_TW[local_mask]
        v_lo, v_hi = vals.min(), vals.max()
        if v_hi - v_lo < 1e-12:
            L_TW[local_mask] = mag_hi  # degenerate (all equal) -> no hierarchy to preserve
        else:
            L_TW[local_mask] = mag_lo + (vals - v_lo) * (mag_hi - mag_lo) / (v_hi - v_lo)

    if link_signed:
        # Dipolar signs. Applied after magnitudes so |L_TW| — which is what
        # extract_adjacency_matrix binarises on — is unchanged: the sign makes the
        # benchmark harder and more physical WITHOUT moving any edge toward the
        # detection threshold, so GT adjacency stays exactly as well-defined.
        signs = rng.choice([-1.0, 1.0], size=L_TW.shape)
        L_TW = L_TW * signs

    # Forcing → Temp: positive coefficients, small jitter across temp modes
    def _forcing_coeffs(n_forc: int, base_strength: float) -> np.ndarray:
        if n_forc == 0:
            return np.zeros((n_temp, 0))
        # Base positive strength with per-latent jitter (±20%)
        jitter = rng.uniform(0.8, 1.2, size=(n_temp, n_forc))
        return base_strength * jitter

    L_TF_co2 = _forcing_coeffs(n_co2, co2_effect_strength)
    L_TF_aer = _forcing_coeffs(n_aerosol, aerosol_effect_strength)

    return {
        "L_TT": L_TT,
        "L_TW": L_TW,
        "L_TF_co2": L_TF_co2,
        "L_TF_aer": L_TF_aer,
        # (n_temp, n_slp) of "", "local" or "teleconnection". Saved as a generation
        # artefact so edge recovery can be reported per class and plotted against true
        # |coefficient| to locate the identifiability floor empirically.
        "L_TW_provenance": provenance,
    }


def build_temp_gamma_projector(
    temp_centres: np.ndarray,
    precip_pixel_coords: np.ndarray,
    kernel_scale: float,
    rng: np.random.Generator,
    positive_only: bool = True,
) -> np.ndarray:
    """Build W_k_gt: the ground-truth per-pixel projector from z_T → Gamma shape.

    Distance-decayed weights between each precip pixel and each temp mode centre.
    Larger ``kernel_scale`` means sharper spatial decay (each mode influences
    a smaller neighborhood of pixels).

    Args
    ----
    temp_centres : (n_temp, 2)   normalized [0, 1] mode centres.
    precip_pixel_coords : (n_precip_pixels, 2)   normalized pixel coords.
    kernel_scale : float         inverse-length spatial scale.
    positive_only : bool         if True, all weights are non-negative — matches
        the convention that k(x) = softplus(W_k · z_T) with typically-positive z_T.

    Returns
    -------
    W_k_gt : (n_precip_pixels, n_temp)
    """
    n_pixels = precip_pixel_coords.shape[0]
    n_temp = temp_centres.shape[0]
    W_k = np.zeros((n_pixels, n_temp))
    sigma = 1.0 / max(kernel_scale, 1e-6)
    for t in range(n_temp):
        dists = np.linalg.norm(precip_pixel_coords - temp_centres[t], axis=1)
        weights = _gaussian_kernel(dists, sigma)
        if not positive_only:
            weights = weights * rng.choice([-1.0, 1.0], size=n_pixels)
        W_k[:, t] = weights
    return W_k


# --- Dynamics & decode ------------------------------------------------------


def compute_temp_latents(
    z_slp: np.ndarray,
    co2_trajectory: Optional[np.ndarray],
    aerosol_trajectory: Optional[np.ndarray],
    links: dict,
    noise_std: float,
    rng: np.random.Generator,
    slp_lag: int = 0,
) -> np.ndarray:
    """
    Compute z_T evolution.

    z_T(t) = L_TT @ z_T(t-1) + L_TW @ z_W(t - slp_lag)
             + L_TF_co2 · co2(t) + L_TF_aer · aer(t) + eps

    ``slp_lag`` controls the SLP → Temp coupling lag. The original v2 design
    used lag 0 (instantaneous); the dual-channel model's transition is
    lagged-only (``instantaneous=False``), so ``slp_lag=1`` makes the GT edge
    representable by the model class. Set via ``savarParams.temp_slp_lag``.

    Args
    ----
    z_slp : (n_slp, T)    full SLP-latent trajectory (already computed by SAVAR).
    co2_trajectory : (n_co2, T) or None    CO2 latent trajectory (or None if disabled).
    aerosol_trajectory : (n_aer, T) or None    aerosol latent trajectory.
    links : dict          from ``build_temp_links``.
    noise_std : float     Gaussian noise std on z_T innovation.
    rng : np.random.Generator
    slp_lag : int         lag of the z_W parent (0 = same timestep, 1 = previous).

    Returns
    -------
    z_T : (n_temp, T)
    """
    L_TT = links["L_TT"]
    L_TW = links["L_TW"]
    L_TF_co2 = links["L_TF_co2"]
    L_TF_aer = links["L_TF_aer"]

    n_temp = L_TT.shape[0]
    T = z_slp.shape[1]
    z_t = np.zeros((n_temp, T))

    # Initial condition: driven purely by SLP (at its earliest valid lag) + forcing at t=0
    z_t[:, 0] = L_TW @ z_slp[:, 0] + rng.normal(scale=noise_std, size=n_temp)
    if co2_trajectory is not None and L_TF_co2.shape[1] > 0:
        z_t[:, 0] = z_t[:, 0] + L_TF_co2 @ co2_trajectory[:, 0]
    if aerosol_trajectory is not None and L_TF_aer.shape[1] > 0:
        z_t[:, 0] = z_t[:, 0] + L_TF_aer @ aerosol_trajectory[:, 0]

    for t in range(1, T):
        ar_term = L_TT @ z_t[:, t - 1]
        slp_term = L_TW @ z_slp[:, max(t - slp_lag, 0)]
        forcing_term = np.zeros(n_temp)
        if co2_trajectory is not None and L_TF_co2.shape[1] > 0:
            forcing_term = forcing_term + L_TF_co2 @ co2_trajectory[:, t]
        if aerosol_trajectory is not None and L_TF_aer.shape[1] > 0:
            forcing_term = forcing_term + L_TF_aer @ aerosol_trajectory[:, t]
        noise = rng.normal(scale=noise_std, size=n_temp)
        z_t[:, t] = ar_term + slp_term + forcing_term + noise

    return z_t


def decode_temp_field(
    z_t: np.ndarray,
    w_t: np.ndarray,
    obs_noise_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Decode z_T → Temp field: T(x, t) = W_T @ z_T(t) + eps (Gaussian).

    z_t : (n_temp, T)
    w_t : (n_temp, nx, ny)
    Returns (nx * ny, T) — same layout as ``savar.npy`` / ``pr.npy``.
    """
    n_temp, nx, ny = w_t.shape
    w_flat = w_t.reshape(n_temp, nx * ny)
    deterministic = w_flat.T @ z_t
    noise = rng.normal(scale=obs_noise_scale, size=deterministic.shape)
    return deterministic + noise


# --- High-level orchestrator -----------------------------------------------


def generate_temperature(
    slp_field: np.ndarray,
    slp_mode_weights: np.ndarray,
    co2_trajectory: Optional[np.ndarray],
    aerosol_trajectory: Optional[np.ndarray],
    n_per_col: int,
    comp_size: int,
    nx: int,
    ny: int,
    save_dir: Path,
    random_seed: int,
    *,
    n_temp_modes: int,
    ar_diag_range: Tuple[float, float],
    slp_effect_strength: float,
    co2_effect_strength: float,
    aerosol_effect_strength: float,
    gamma_shape_kernel_scale: float,
    latent_noise_std: float = DEFAULT_LATENT_NOISE_STD,
    obs_noise_scale: float = DEFAULT_OBS_NOISE_SCALE,
    target_snr: float = DEFAULT_TEMP_TARGET_SNR,
    slp_lag: int = 0,
    mode_offset_frac: float = DEFAULT_TEMP_MODE_OFFSET_FRAC,
    mode_jitter_frac: float = DEFAULT_TEMP_MODE_JITTER_FRAC,
    kernel_sigma: float = DEFAULT_KERNEL_SIGMA_SLP_TO_TEMP,
    link_signed: bool = DEFAULT_TEMP_LINK_SIGNED,
    teleconnection_prob: float = DEFAULT_TEMP_TELECONNECTION_PROB,
    link_magnitude_range: Tuple[float, float] = DEFAULT_TEMP_LINK_MAGNITUDE_RANGE,
    grid_multiplier: int = 1,
) -> dict:
    """
    Build temperature modes/links, compute z_T, decode Temp field, save artefacts.

    Also builds and saves ``W_k_gt`` (Gamma-shape projector) so ``precipitation.py``
    can consume it when generating precip with the Gamma likelihood.

    Returns a dict mapping artefact name → saved Path.

    Inputs
    ------
    slp_field : (spatial, T)         typically ``savar_model.data_field``.
    slp_mode_weights : (n_slp, nx, ny)   SLP mixing matrix, used to project SLP
        obs onto z_W (which is what drives z_T here).
    co2_trajectory / aerosol_trajectory : (n_forc, T) or None    from SAVAR generator.
    """
    save_dir = Path(save_dir)
    rng = np.random.default_rng(random_seed)
    n_slp = slp_mode_weights.shape[0]
    T = slp_field.shape[1]
    # SAVAR emits the CO2 latent as a 1-D (time,) series — a single scalar forcing — while
    # aerosols come out as (n_aerosol, time). Everything below indexes forcings as
    # (n_forcing, time), so promote the 1-D case here. Without this, n_co2 is read as the
    # NUMBER OF TIMESTEPS, L_TF_co2 is built with one column per timestep, and generation
    # dies indexing a 1-D array with two indices as soon as is_forced=True.
    if co2_trajectory is not None:
        co2_trajectory = np.atleast_2d(co2_trajectory)
    if aerosol_trajectory is not None:
        aerosol_trajectory = np.atleast_2d(aerosol_trajectory)
    n_co2 = 0 if co2_trajectory is None else co2_trajectory.shape[0]
    n_aer = 0 if aerosol_trajectory is None else aerosol_trajectory.shape[0]

    logger.info(
        "[TEMP] start: n_temp=%d, n_co2=%d, n_aer=%d, T=%d",
        n_temp_modes,
        n_co2,
        n_aer,
        T,
    )

    # --- Spatial templates for Temp obs ---
    w_t = build_temp_modes(
        n_temp_modes,
        nx,
        ny,
        comp_size,
        n_per_col,
        rng,
        mode_offset_frac=mode_offset_frac,
        mode_jitter_frac=mode_jitter_frac,
        grid_multiplier=grid_multiplier,
    )

    # --- Mode centres for link building ---
    slp_centres = np.asarray([_grid_slot_centre(idx, n_per_col) for idx in range(n_per_col**2)])[:n_slp]
    temp_centres = np.asarray([_template_centre(w_t[t], nx, ny) for t in range(n_temp_modes)])

    # --- Links ---
    links = build_temp_links(
        temp_centres=temp_centres,
        slp_centres=slp_centres,
        n_co2=n_co2,
        n_aerosol=n_aer,
        ar_diag_range=ar_diag_range,
        slp_effect_strength=slp_effect_strength,
        co2_effect_strength=co2_effect_strength,
        aerosol_effect_strength=aerosol_effect_strength,
        rng=rng,
        kernel_sigma=kernel_sigma,
        link_signed=link_signed,
        teleconnection_prob=teleconnection_prob,
        magnitude_range=link_magnitude_range,
    )
    _prov = links["L_TW_provenance"]
    _mag = np.abs(links["L_TW"])[_prov != ""]
    logger.info(
        "[TEMP] links: L_TT %s (diag mean=%.3f), L_TW %s (nonzero=%d), " "L_TF_co2 %s, L_TF_aer %s",
        links["L_TT"].shape,
        float(np.diag(links["L_TT"]).mean()),
        links["L_TW"].shape,
        int(np.count_nonzero(links["L_TW"])),
        links["L_TF_co2"].shape,
        links["L_TF_aer"].shape,
    )
    # Report the structure explicitly: a dense or weak-tailed L_TW is the failure mode
    # this design guards against, so make it visible at generation time rather than
    # discovering it later from an adjacency plot.
    logger.info(
        "[TEMP] L_TW structure: %d local + %d teleconnection = %d/%d edges (%.0f%% dense), "
        "|coef| min=%.3f med=%.3f max=%.3f, signed=%s, sigma=%.2f",
        int((_prov == "local").sum()),
        int((_prov == "teleconnection").sum()),
        _mag.size,
        _prov.size,
        100.0 * _mag.size / max(_prov.size, 1),
        float(_mag.min()) if _mag.size else 0.0,
        float(np.median(_mag)) if _mag.size else 0.0,
        float(_mag.max()) if _mag.size else 0.0,
        link_signed,
        kernel_sigma,
    )

    # --- Project SLP obs onto z_W ---
    z_slp = slp_mode_weights.reshape(n_slp, -1) @ slp_field  # (n_slp, T)

    # --- z_T trajectory ---
    z_t = compute_temp_latents(
        z_slp=z_slp,
        co2_trajectory=co2_trajectory,
        aerosol_trajectory=aerosol_trajectory,
        links=links,
        noise_std=latent_noise_std,
        rng=rng,
        slp_lag=slp_lag,
    )

    # --- Rescale W_T so the decoded signal hits target_snr vs the obs noise ---
    # Only the pixels covered by the modes carry signal; measure std there so
    # the SNR target refers to the active region, not the empty background.
    w_t_flat = w_t.reshape(n_temp_modes, -1)
    det = w_t_flat.T @ z_t  # (spatial, T)
    active = np.abs(w_t_flat).sum(axis=0) > 0
    sig_std = det[active].std() if active.any() else det.std()
    if sig_std > 1e-12:
        w_scale = (obs_noise_scale * target_snr) / sig_std
        w_t = w_t * w_scale
        logger.info(
            "[TEMP] rescaled W_T by %.2f: active-pixel signal std %.4f → %.4f " "(obs noise %.2f, target SNR %.1f)",
            w_scale,
            sig_std,
            sig_std * w_scale,
            obs_noise_scale,
            target_snr,
        )

    # --- Decode Temp obs ---
    temp_field = decode_temp_field(z_t=z_t, w_t=w_t, obs_noise_scale=obs_noise_scale, rng=rng)

    # --- Build Gamma-shape projector (consumed by precipitation.py in v2 mode) ---
    precip_pixel_coords = _pixel_coords(nx, ny)
    w_k_gt = build_temp_gamma_projector(
        temp_centres=temp_centres,
        precip_pixel_coords=precip_pixel_coords,
        kernel_scale=gamma_shape_kernel_scale,
        rng=rng,
    )
    logger.info(
        "[TEMP] W_k_gt shape=%s, mean=%.3f, min=%.3f, max=%.3f",
        w_k_gt.shape,
        float(w_k_gt.mean()),
        float(w_k_gt.min()),
        float(w_k_gt.max()),
    )

    # --- Save artefacts ---
    paths = {
        "temp": save_dir / "temp.npy",
        "temp_mode_weights": save_dir / "temp_mode_weights.npy",
        "temp_latent": save_dir / "temp_latent_trajectory.npy",
        "temp_link_coeffs": save_dir / "temp_link_coeffs.npy",
        "gamma_shape_projector": save_dir / "gamma_shape_projector.npy",
    }
    np.save(paths["temp"], temp_field)
    np.save(paths["temp_mode_weights"], w_t)
    np.save(paths["temp_latent"], z_t)
    # Save links dict as a 0-d object array to keep structure at load time.
    np.save(paths["temp_link_coeffs"], np.asarray(links, dtype=object))
    np.save(paths["gamma_shape_projector"], w_k_gt)
    logger.info("[TEMP] saved %d artefacts to %s", len(paths), save_dir)

    return paths
