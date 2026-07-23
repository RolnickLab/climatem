# Multivariable SAVAR v2 — SLP → Temp → Precip with Gamma likelihood

This document describes the v2 architecture as it is *actually implemented* on
branch `ilija_clean`. It's the reference for anyone (mentor, reviewer, future
you) trying to understand what the pipeline does end-to-end. Every filename
and line reference is real.

Companion to the earlier [MULTIVAR_PRECIP_GUIDE.md](MULTIVAR_PRECIP_GUIDE.md).
The v1 model-side section of that earlier guide is superseded by this file for
the SLP → Temp → Precip topology.

---

## 1. Overview

SAVAR v1 had two variables: SLP (encoded, transitioned, decoded) and precip
(head-only, driven by SLP latents, Gaussian likelihood). v2 inserts a
**Temperature** intermediate latent and switches precip to a **Gamma**
likelihood whose shape parameter is modulated by Temp:

```
                           forcings (CO2, aerosol)
                                │ │
                                ▼ ▼
        z_W(t-τ..t-1) ────► z_W(t) ────► z_T(t) ────► z_P(t)
                              │            │            │
                              │            │            │
                              ▼            ▼            ▼
                          SLP obs      Temp obs      Precip obs
                          (Gaussian    (Gaussian     (GAMMA:
                           via W)      via W_T)       μ=SLP-driven,
                                                      k=TEMP-driven)
                          ↑
              Slow "changes in mean/variance"
              (OU drift + variance envelope,
               feeds z_W only)
```

Read left-to-right, top-to-bottom: SLP latents evolve with AR + forcings and
the *slow* channel; Temp latents are driven by z_W + forcings; precip is
z_W-driven for the mean and z_T-driven for the shape.

Same topology as a rendered graph (**solid = learnable in the current
head-only model; dashed = GT-generation only, or unobserved by the model**):

```mermaid
flowchart LR
    subgraph exo["Exogenous — unobserved by the model"]
        CO2["CO₂ trajectory"]
        AER["aerosol trajectories"]
        SLOW["slow mean drift +<br/>variance envelope<br/>(OU, τ = 2000)"]
    end

    subgraph lat["Latent space"]
        ZW["z_W — SLP latents<br/>AR(τ) dynamics"]
        ZT["z_T — Temp latents"]
        ZP["z_P — Precip latents<br/>lag-0, no AR"]
    end

    subgraph obs["Observations"]
        SLP["SLP field<br/>(Gaussian)"]
        TEMP["Temp field<br/>(Gaussian)"]
        PR["Precip field<br/>Γ(k, μ/k) — strictly positive"]
    end

    SLP -->|"encoded — encoder posterior q(z_W | SLP window)"| ZW

    ZW -->|"P_climate — AR mask, learnable"| ZW
    CO2 -.->|"P_forcing (learnable when forced latents on)"| ZW
    AER -.->|"P_forcing"| ZW
    SLOW -.->|"additive drift + noise-std modulation"| ZW

    ZW -->|"L_TW — lag-0, learnable"| ZT
    ZT -.->|"L_TT — AR self-links, GT only"| ZT
    CO2 -.->|"L_TF_co2 — GT only"| ZT
    AER -.->|"L_TF_aer — GT only"| ZT

    ZW -->|"L_PW — lag-0, learnable"| ZP

    ZW -->|"W — learnable decoder"| SLP
    ZT -->|"W_T — learnable decoder"| TEMP
    ZP -->|"μ = softplus(W_P · z_P) — frozen W_P"| PR
    ZT -->|"k = softplus(W_k · z_T) + k_min — learnable W_k"| PR

    classDef slp fill:#dbeafe,stroke:#2a78d6,color:#17222b
    classDef temp fill:#fdf3e0,stroke:#b97e00,color:#17222b
    classDef pr fill:#e7f4ec,stroke:#148a60,color:#17222b
    classDef exog fill:#fdecec,stroke:#c0504d,color:#17222b
    class ZW,SLP slp
    class ZT,TEMP temp
    class ZP,PR pr
    class CO2,AER,SLOW exog
```

### Goal architecture (dual-channel encoder — planned)

Same graph as above, edited in place so the two are directly comparable.
**Thick arrows tagged `NEW` are the delta**: the three GT-only dashed edges
flip to mask-learnable, and one edge is added (Temp obs feeding the encoder —
the dual-channel input). Everything else is unchanged; the slow channel stays
dashed because it remains unobserved by design. Precip stays head-only in
both versions.

```mermaid
flowchart LR
    subgraph exo["Exogenous — unobserved by the model"]
        CO2["CO₂ trajectory"]
        AER["aerosol trajectories"]
        SLOW["slow mean drift +<br/>variance envelope<br/>(OU, τ = 2000)"]
    end

    subgraph lat["Latent space"]
        ZW["z_W — SLP latents<br/>AR(τ) dynamics"]
        ZT["z_T — Temp latents<br/>AR(τ) dynamics"]
        ZP["z_P — Precip latents<br/>lag-0, no AR"]
    end

    subgraph obs["Observations"]
        SLP["SLP field<br/>(Gaussian)"]
        TEMP["Temp field<br/>(Gaussian)"]
        PR["Precip field<br/>Γ(k, μ/k) — strictly positive"]
    end

    SLP -->|"encoded — encoder posterior (as today)"| ZW

    ZW -->|"P_climate — AR mask, learnable"| ZW
    CO2 -->|"P_forcing — forced latents on"| ZW
    AER -->|"P_forcing"| ZW
    SLOW -.->|"additive drift + noise-std modulation"| ZW

    ZW -->|"SLP → Temp — mask-discovered"| ZT
    ZT ==>|"NEW: L_TT — mask (AR self-loops)"| ZT
    CO2 ==>|"NEW: L_TF_co2 — mask"| ZT
    AER ==>|"NEW: L_TF_aer — mask"| ZT
    TEMP ==>|"NEW: encoded — Temp promoted from target-only to encoder input (B, τ, 2, d_x)"| ZT

    ZW -->|"L_PW — lag-0, learnable"| ZP

    ZW -->|"W_slp — block of block-diagonal W"| SLP
    ZT -->|"W_temp — block of block-diagonal W"| TEMP
    ZP -->|"μ = softplus(W_P · z_P) — frozen W_P"| PR
    ZT -->|"k = softplus(W_k · z_T) + k_min — learnable W_k"| PR

    classDef slp fill:#dbeafe,stroke:#2a78d6,color:#17222b
    classDef temp fill:#fdf3e0,stroke:#b97e00,color:#17222b
    classDef pr fill:#e7f4ec,stroke:#148a60,color:#17222b
    classDef exog fill:#fdecec,stroke:#c0504d,color:#17222b
    class ZW,SLP slp
    class ZT,TEMP temp
    class ZP,PR pr
    class CO2,AER,SLOW exog
```

**Delta from current → goal** (each dashed edge in the current diagram flips
solid, plus structural changes):

| aspect | current (head-only) | goal (dual-channel) |
|---|---|---|
| encoder input | SLP only | SLP + Temp, `(B, τ, 2, d_x)` |
| z_T source | lag-0 projection `L_TW · z_W` | encoder posterior |
| z_T dynamics | none | AR self-loops in the transition |
| `L_TT`, `L_TF_*` | GT-only | mask-learnable |
| SLP → Temp | dense matrix, MSE-fit | mask-discovered, sparsity-constrained |
| decoder | `W` + head-owned `W_T` | block-diagonal `[W_slp \| W_temp]`, block-wise ortho |
| Temp in ELBO | auxiliary MSE | full participant (recons + KL + transition) |
| Temp rollouts | recomputed from z_W each step | rolled out through the transition |

---

## 2. Latent-space topology

| latent | size            | dynamics       | parents                     | decoder / target                                                            |
|--------|-----------------|----------------|-----------------------------|-----------------------------------------------------------------------------|
| z_W    | `n_slp` (= n_per_col²) | AR + slow drift/var + forcings | z_W(t-1..t-τ), CO2(t-*), Aer(t-*), slow drift, slow-variance-modulated noise | Learnable `W` decoder → SLP obs, Gaussian MSE                              |
| z_T    | `n_temp_latents`        | GT: AR + z_W(t) + forcings. Model (head-only): lag-0 from z_W(t)             | z_T(t-1) (GT only), z_W(t), CO2(t), Aer(t) | Learnable `W_T` decoder → Temp obs, Gaussian MSE                            |
| z_F    | `n_co2 + n_aer` | pre-computed (CMIP preset) | none (exogenous)            | not decoded to obs                                                          |
| z_P    | `n_precip_latents`     | lag-0                                                                        | z_W(t) only (SLP-driven mean channel)      | Frozen `W_P` decoder → μ(x,t); Temp enters via Gamma shape (`W_k · z_T`)   |

> **Note on the head-only Temp deviation.** The plan explicitly called for a
> *dual-channel encoder* where SLP and Temp are both encoded and z_T lives
> inside the transition model with its own AR self-loops. This first
> implementation instead uses a **head-only** TempHead (analogous to
> PrecipHead): the encoder still takes SLP only, and z_T is computed by a
> learnable lag-0 projection of the target-timestep z_W. This is a strict
> subset of the plan's design — it recovers the SLP → Temp mean projection
> and the Temp → Gamma-shape channel, but *not* the AR self-loops of z_T. The
> generator still produces AR-ful z_T (so the ground-truth data is faithful);
> the model just can't discover the AR component. Full dual-channel encoding
> is deferred.

---

## 3. Ground-truth generation walkthrough

Everything below runs when `savarParams.enable_temp: true` (and `enable_precip: true`
for Gamma-decoded precip; `enable_slow_dynamics: true` for the slow channel).
With all three off, the pipeline behaves byte-identically to v1.

### 3.1 [climatem/synthetic_data/savar.py](../climatem/synthetic_data/savar.py)

- **`generate_slow_dynamics()`** (module-level, ~line 74) — pre-generates two
  independent Ornstein–Uhlenbeck processes:
  - `drift_latent` shape `(n_climate_modes, T+transient)` — additive slow-mean
    signal per latent.
  - `variance_env` shape `(T+transient,)` — positive envelope, mean ≈ 1,
    used as multiplicative modulator on the extra noise channel.
  - `variance_noise_latent` shape `(n_climate_modes, T+transient)` — unit
    Gaussian latent noise for the variance channel.
  - OU update: `x(t) = α·x(t-1) + σ_eff · ε` with `α = exp(-1/τ_slow)`,
    `σ_eff = √(1 - α²)`, chosen so stationary std = `drift_amplitude`.
  - Verified: autocorrelation matches `exp(-lag/τ)` to within sampling noise
    at length 10⁵ (see plan smoke test).

- **`SAVAR._create_linear()`** — inside the AR time loop, after the
  climate-to-climate and forcing-to-climate contributions are computed, the
  slow channel is injected in *latent* space and projected to obs via `W⁻¹`:
  ```
  if has_slow_drift:
      ar_contribution += weights_inv @ slow_drift_torch[:, t:t+1]
  if has_slow_variance:
      deviation = slow_variance_env_torch[t] - 1.0
      extra_noise_latent = deviation * slow_variance_noise_torch[:, t:t+1]
      ar_contribution += weights_inv @ extra_noise_latent
  ```
  Both gates are None-safe — passing `None` for any of the three arrays
  disables that channel. z_T and z_P do NOT receive the slow channel (matches
  the diagram — the red-ellipse arrow ends at SLP).

### 3.2 [climatem/synthetic_data/temperature.py](../climatem/synthetic_data/temperature.py) (new)

Mirrors [precipitation.py](../climatem/synthetic_data/precipitation.py) but
for a *full AR latent* block.

- `build_temp_modes(n_temp_modes, nx, ny, comp_size, n_per_col, rng)` — spatial
  templates `W_T` shape `(n_temp, nx, ny)`. Same grid-slot placement pattern
  as `build_precip_modes`.

- `build_temp_links(temp_centres, slp_centres, n_co2, n_aerosol, ar_diag_range,
  slp_effect_strength, co2_effect_strength, aerosol_effect_strength, rng, ...)`
  → dict of four matrices:
  - `L_TT`: `(n_temp, n_temp)` — diagonal-heavy AR self-links, diagonal drawn
    uniformly from `temp_ar_diag_range`, small random off-diagonal.
  - `L_TW`: `(n_temp, n_slp)` — Gaussian-kernel-decayed by mode-centre distance.
  - `L_TF_co2`, `L_TF_aer` — positive coefficient blocks with ±20% jitter.
    Sign convention matches the aerosol fix: forcing trajectories positive,
    coefficients positive.

- `compute_temp_latents(z_slp, co2_traj, aer_traj, links, noise_std, rng)`
  → z_T shape `(n_temp, T)`. Exact update:
  ```
  z_T(t) = L_TT @ z_T(t-1) + L_TW @ z_W(t) + L_TF_co2·co2(t) + L_TF_aer·aer(t) + ε
  ```

- `build_temp_gamma_projector(temp_centres, precip_pixel_coords, kernel_scale,
  rng, positive_only=True)` → `W_k_gt` shape `(n_precip_pixels, n_temp)`.
  Non-negative Gaussian-kernel-decayed spatial projector from temp mode centres
  to precip pixels; used as ground truth for the Gamma shape channel *and* as
  initialisation for the model's learnable `W_k`.

- `decode_temp_field(z_t, w_t, obs_noise_scale, rng)` → Temp obs shape
  `(nx·ny, T)` with additive Gaussian noise.

- `generate_temperature(...)` — orchestrator. Saves:
  - `temp.npy` — Temp obs, `(spatial, T)`
  - `temp_mode_weights.npy` — `W_T`, `(n_temp, nx, ny)`
  - `temp_latent_trajectory.npy` — `z_T`, `(n_temp, T)`
  - `temp_link_coeffs.npy` — dict of L matrices (pickled 0-d object array)
  - `gamma_shape_projector.npy` — `W_k_gt`, `(nx·ny, n_temp)`

### 3.3 [climatem/synthetic_data/precipitation.py](../climatem/synthetic_data/precipitation.py)

Extended with a v2 Gamma decoder while keeping the legacy Gaussian path.

- `decode_precip_field_gamma_v2(z_p, z_t, w_p, w_k_gt, k_min, rng)`:
  ```
  μ(x, t) = softplus(W_P_flat.T @ z_P(t))          — strictly positive mean
  k(x, t) = softplus(W_k_gt @ z_T(t)) + k_min      — Temp-driven shape (>= k_min)
  scale   = μ / k
  precip  ~ Gamma(shape=k, scale=scale)            — per-pixel per-timestep
  ```
  Uses `numpy.random.gamma` so precip is strictly positive.

- `generate_precipitation(...)` dispatch:
  - When `z_t is not None and w_k_gt is not None` → Gamma v2 path.
  - Otherwise → legacy Gaussian/centered-Gamma path (unchanged, `noise_distribution`
    still respected).
  - `z_P` is *always* driven by z_W only — Temp does **not** enter the mean
    channel, only the shape (matches the diagram).

### 3.4 [climatem/synthetic_data/generate_savar_datasets.py](../climatem/synthetic_data/generate_savar_datasets.py)

Orchestrator changes (`generate_save_savar_data`):
- New keyword args: `enable_temp`, `n_temp_latents`, all `temp_*_effect_strength`,
  `temp_ar_diag_range`, `gamma_k_min`, `gamma_shape_kernel_scale`,
  `enable_slow_dynamics`, `slow_drift_correlation_time`, `slow_drift_amplitude`,
  `slow_variance_amplitude`.
- **Pre-generation step** (runs before SAVAR init when `enable_slow_dynamics=true`):
  calls `generate_slow_dynamics` with `total_length = time_len + transient (200)`
  and forwards the three arrays to `SAVAR(...)` as `slow_drift_latent`,
  `slow_variance_env`, `slow_variance_noise_latent`.
- **Order of temp/precip generation**: after SAVAR data is produced, first Temp
  (needs `co2_latent_trajectory`, `aerosol_latent_trajectory` from SAVAR), then
  Precip — the precip call is passed `z_t` (loaded from `temp_latent_trajectory.npy`)
  and `w_k_gt` (loaded from `gamma_shape_projector.npy`) so it uses the Gamma path.
- Slow-dynamics arrays are additionally saved as `slow_drift_latent.npy`,
  `slow_variance_env.npy`, `slow_variance_noise_latent.npy` for diagnostics.

---

## 4. Model walkthrough

### 4.1 [climatem/model/tsdcd_latent.py](../climatem/model/tsdcd_latent.py)

Two heads:

**`PrecipHead`** (rewritten, backward-compatible)
```python
PrecipHead(
    n_slp_latents=n_climate_latents,
    n_precip_latents=N,
    w_p_init=<(N, lat, lon)>,     # frozen decoder for the mean channel
    n_temp_latents=M,             # 0 disables Gamma v2
    w_k_init=<(spatial, M)>,      # initialised from GT W_k_gt when possible
    k_min=0.5,
)
```
Forward has two paths:
- Legacy (`z_t is None`): returns `(z_p, pr_pred, None, None)` — caller does MSE.
- v2 (`z_t provided`): returns `(z_p, mu, k, gamma_nll)` where
  `mu = softplus(z_p @ W_P) + eps`, `k = softplus(z_t @ W_k.T + log_k_bias) + k_min`,
  `gamma_nll = -Gamma(concentration=k, rate=k/mu).log_prob(gt_precip).mean()`.

**`TempHead`** (new)
```python
TempHead(
    n_slp_latents=n_climate_latents,
    n_temp_latents=M,
    w_t_init=<(M, lat, lon)>,     # learnable Temp decoder, init from GT modes
)
```
Forward: `z_T = z_W @ L_TW.T`, `temp_pred = z_T @ W_T`, MSE against `gt_temp`.
Lag-0 head only — no AR self-loop for z_T inside the model (see §2 note).

`L_TW` initialisation is **partial-identity + noise** (diagonal seeded at 0.3,
off-diagonal N(0, 0.05)), NOT pure small-random. Pure N(0, 0.1) sends z_T ≈ 0,
which is a flat local minimum: k(x) and temp_pred both go uniform and neither
loss produces useful gradient on L_TW.

**`LatentTSDCD.__init__`** additions:
- `n_temp_latents` — count for TempHead + Gamma-shape channel.
- `temp_w_init` — `W_T` initialiser, passed via datamodule from disk.
- `gamma_shape_projector_init` — `W_k_gt` initialiser, similarly.
- `gamma_k_min` — Gamma shape floor.

**`LatentTSDCD.forward`** returns a 9-tuple now: the existing 8 plus
`temp_recons_loss`. When TempHead is present, `z_T` is computed from the target-
timestep z_W and threaded into PrecipHead so the Gamma-shape channel activates.

### 4.2 [climatem/model/train_model.py](../climatem/model/train_model.py)

- `get_nll(..., gt_temp=None)` returns a 9-tuple ending with `temp_recons_loss`.
- Train step and valid step pull `batch.get("gt_temp_target", None)` alongside
  `gt_precip`, nan_to_num it, and thread it into `get_nll`.
- Total loss adds `optim_params.temp_recons_coeff * temp_recons_loss` in both
  the scheduler-off and scheduler-on branches.
- **Decoder utilization penalty (reactivated for climate latents)**:
  `decoder_utilization_coeff · Σ relu(min_forcing_decoder_norm − ‖W[:, k]‖)²`
  over the climate columns of the observation decoder, gated on
  `iteration > schedule_ortho`. Reintroduced because aggressive orthogonality
  (`ortho_mu_init ≥ 1e5`) can park one z_W decoder column near zero (a "dead
  latent"), which cripples everything downstream of z_W — including z_T and
  the Gamma-shape channel. The threshold field name
  (`min_forcing_decoder_norm`) is legacy; it applies to climate columns here.

---

## 5. Config surface (new fields)

`savarParams`:
| field                            | default        | meaning                                                             |
|----------------------------------|----------------|---------------------------------------------------------------------|
| `enable_temp`                    | `False`        | Master gate for Temp generation                                     |
| `n_temp_latents`                 | `3`            | Number of Temp latents                                              |
| `temp_ar_diag_range`             | `(0.5, 0.8)`   | Diagonal (persistence) range for `L_TT`                              |
| `temp_slp_effect_strength`       | `0.4`          | Max magnitude for `L_TW`                                             |
| `temp_co2_effect_strength`       | `0.5`          | CO2 → Temp coefficient magnitude (positive)                          |
| `temp_aerosol_effect_strength`   | `0.3`          | Aerosol → Temp coefficient magnitude (positive)                      |
| `gamma_k_min`                    | `0.5`          | Floor on Gamma shape                                                 |
| `gamma_shape_kernel_scale`       | `5.0`          | Spatial decay for `W_k_gt`                                           |
| `enable_slow_dynamics`           | `False`        | Master gate for the slow mean/variance signal                        |
| `slow_drift_correlation_time`    | `2000`         | OU relaxation time τ_slow                                            |
| `slow_drift_amplitude`           | `0.15`         | Std of the drift channel                                             |
| `slow_variance_amplitude`        | `0.3`          | Relative amplitude of the variance envelope (0 disables that channel)|

`modelParams`:
| field                    | default   | meaning                                                              |
|--------------------------|-----------|----------------------------------------------------------------------|
| `n_temp_latents`         | `0`       | 0 disables TempHead + Gamma v2 in PrecipHead                          |
| `dual_channel_encoder`   | `False`   | Reserved for the deferred full dual-channel encoder                  |

`optimParams`:
| field                | default | meaning                                        |
|----------------------|---------|------------------------------------------------|
| `temp_recons_coeff`  | `1.0`   | Weight on Temp reconstruction MSE (from TempHead) |

---

## 6. Data flow (batch dict)

```
disk artefacts                                dataloader batch dict keys
─────────────────                            ────────────────────────────
savar.npy         →  SavarDataset.data_field   x, y            (SLP encoder input + target)
co2_forcing.npy   →  co2_forcing              co2_forcing
aerosol_*.npy     →  aerosol_forcing          aerosol_forcing
co2_latent_*.npy  →  gt_co2_latent            gt_co2_latent
aer_latent_*.npy  →  gt_aerosol_latent        gt_aerosol_latent
pr.npy            →  precip_field             gt_precip        (target-timestep only)
temp.npy          →  temp_field               gt_temp_x        (encoder-input Temp window,
                                                                reserved for dual-channel encoder)
                                              gt_temp_y        (Temp decoder target sequence,
                                                                reserved for dual-channel encoder)
                                              gt_temp_target   (Temp at target time — used today by
                                                                TempHead MSE)
temp_mode_weights → SavarDataset.temp_w      (fed into model as temp_w_init at construction time)
gamma_shape_proj  → SavarDataset.gt_gamma_shape_projector  (fed as gamma_shape_projector_init)
```

Note the last two rows: `W_T` and `W_k_gt` don't flow through the batch — they
initialise learnable model parameters at construction time (see main_picabu.py:253).

---

## 7. Distributional choices — why Gamma for precip

Precipitation is strictly non-negative and right-skewed. Gaussian noise on the
precip field can produce negative values (see v1). A Gamma likelihood is:
- strictly positive by construction;
- parameterised naturally by mean μ and shape k = 1/CV²;
- lets Temp modulate variability without touching the mean.

Numerical guards (all live in `PrecipHead.forward`):
- `mu = softplus(...) + 1e-6` — floor to keep `log(mu)` finite when linear output → -∞.
- `k = softplus(...) + k_min` (default 0.5) — floor to keep `Γ(k)` well-behaved
  and to bound CV ≤ 1/√k_min = ~1.4 in worst case.
- `gt_precip.clamp_min(1e-6)` inside the NLL — precip GT is already positive from
  the Gamma sampler at generation, but clamp handles floating-point zeros.

---

## 8. Slow-dynamics rationale

The mentor's diagram has a red ellipse "Slow changes in the mean/variance" with
an arrow into the SLP latent (and no arrow to Temp or Precip). Physically this
represents multidecadal internal variability that the model doesn't observe —
things like slow AMO/PDO drift, secular baseline shifts, non-stationary noise
regimes. We split it into:

- **Mean drift**: OU process on each z_W latent with correlation time
  `slow_drift_correlation_time` (default 2000 steps ≈ 20× typical AR timescale)
  and amplitude `slow_drift_amplitude`. Adds slowly-varying bias to each SLP mode.

- **Variance envelope**: `exp(OU)` process, mean-normalised to 1, with amplitude
  `slow_variance_amplitude`. Multiplies unit-Gaussian latent noise added at each
  step (on top of the baseline noise from `_add_noise_field`), giving a
  time-varying-variance channel.

Both channels are latent-space and get projected to observation space by W⁻¹
inside `_create_linear`, so no separate obs-space handling is needed.

**Toggle for ablation**: set `enable_slow_dynamics: false` and either channel
individually via `slow_drift_amplitude: 0` or `slow_variance_amplitude: 0`.

**How to inspect the effect**: compare the SLP PSD with `enable_slow_dynamics: true`
vs `false` at the same seed. The `true` run should show a low-frequency shoulder
below the AR/forcing bands. `slow_drift_latent.npy` / `slow_variance_env.npy` are
saved to the dataset directory for direct inspection.

---

## 8b. Spatial identifiability of Temp vs SLP modes

`build_temp_modes` draws Temp templates from the **same** `n_per_col x n_per_col`
grid the SLP modes use. With `temp_mode_offset_frac = 0` the tiles coincide
exactly and the blobs are **92-98% collinear** with SLP modes (measured on the
`_temp3_lag1` dataset: SLP0-Temp1 0.97, SLP1-Temp0 0.92, SLP3-Temp2 0.98).

That makes the benchmark **ill-posed for the dual-channel model**: SLP and Temp
share a latent space, so variance along a shared spatial direction can be
explained by either variable's block. Observed consequence — all four SLP
*patterns* recovered at cos = 1.00, but *amplitudes* leaked across blocks
(sigma-ratio 0.81 / 0.47 on the collinear pairs).

Fix (`temp_mode_offset_frac = 0.5`, the default): Temp modes are rolled by half
a tile, so thermal centres sit displaced from pressure centres — physically the
realistic layout — and max |cos| drops to **0.12**. This makes the problem
well-posed; it does NOT make it easier in the sense that matters (the causal
edges, AR structure, and noise are untouched). Set to 0.0 to reproduce the
degenerate layout for an ablation.

## 9. What is and isn't identifiable

> **Benchmark philosophy (July 2026).** This dataset exists to measure PICABU
> honestly before real data — the data generation must be *right* (physically
> sensible, non-degenerate SNR, well-defined GT), but the model gets **no GT
> crutches**: learnable parameters (`W_k`, `W_T`, `L_TW`) start from random
> init (`model_params.init_heads_from_gt=False`, the default; the flag exists
> for debugging only). Frozen `W_P` is the one exception — it is part of the
> mentor-agreed head *design*, not an initialisation aid. If the model fails
> to recover something, that is a reportable finding, not a reason to tune
> the generator. `temp_slp_lag` is an explicit design knob: lag-0 GT vs the
> lagged-only model class is a deliberate misspecification experiment, not a
> bug to hide.

**Should recover well**:
- SLP mode shapes (via the existing `W` decoder + Hungarian alignment).
- Temp mode shapes (via `W_T` — initialised from GT and refined during training).
- SLP → Temp lag-0 coefficients (via the head-only `L_TW` matrix — direct mapping).
- Precip Gamma-shape modulation (via learnable `W_k`, initialised from `W_k_gt`).

**Known ambiguities / limitations**:
- **AR self-loops on z_T** are in the GT but *not modelled* — head-only TempHead
  is a lag-0 projection. Recovered z_T will match the SLP-driven component
  reasonably well but will miss the persistence.
- **Sign flips** on any `W_*` decoder are only identified up to a sign per
  latent; Hungarian assignment handles this in metrics but visually the maps
  may need flipping.
- **Slow drift** confuses with forcing trends when they span comparable
  timescales. Diagnostic: check PSD split between the AR band, the forcing
  band, and the slow-drift band.
- **Aerosol vs CO2** attribution in `L_TF_*` can collapse into a linear combination
  when the two forcing trajectories are highly correlated at generation time.

---

## 10. Sanity-check cookbook

Run these on the compute node (needs CUDA for SAVAR):

```bash
# 1) Regenerate with everything v2 on (cache-busting via reload_climate_set_data)
# In configs/single_param_file_savar.json:
#   savar_params.enable_temp = true
#   savar_params.enable_slow_dynamics = true
#   model_params.n_temp_latents = 3
#   data_params.reload_climate_set_data = false   # forces regen, flip back after
accelerate launch --num_processes=1 --gpu_ids='all' \
    scripts/main_picabu.py --config-path configs/single_param_file_savar.json
```

Check on disk in the resulting `SAVAR_DATA_TEST/m_..._temp3_slow2000/` dir:

- [ ] `temp.npy` shape matches `savar.npy` shape (400, T).
- [ ] `pr.npy` strictly positive: `python -c "import numpy as np; print(np.load('pr.npy').min())"`.
- [ ] `temp_latent_trajectory.npy` shape `(3, T)`, correlates positively with
      `co2_latent_trajectory.npy`.
- [ ] `slow_drift_latent.npy` shape `(n_slp, T+200)`, PSD peaks well below the
      AR/forcing bands.
- [ ] `gamma_shape_projector.npy` shape `(400, 3)`, non-negative.

At training time watch the loss dashboard:
- [ ] `temp_recons_loss` should decrease during phase 2.
- [ ] `precip_recons_loss` (now Gamma NLL) should stay finite and decrease.
- [ ] No NaNs in any loss.

Post-training plots (once the plotting suite lands):
- Recovered `W_k @ z_T` next to GT `W_k_gt @ z_T_gt` (Hungarian-aligned).
- Per-pixel rolling-window CV of precip vs recovered `1/√k`.
- Recovered `L_TW` next to GT `L_TW` (Hungarian-aligned).

---

## 11. File index

| Path                                                                              | Change type | Notes                                                          |
|-----------------------------------------------------------------------------------|-------------|----------------------------------------------------------------|
| [climatem/config.py](../climatem/config.py)                                       | edit        | New savarParams/modelParams/optimParams fields                 |
| [climatem/synthetic_data/temperature.py](../climatem/synthetic_data/temperature.py) | new       | ~350 LOC — modes/links/dynamics/decode/Gamma projector/orchestrator |
| [climatem/synthetic_data/savar.py](../climatem/synthetic_data/savar.py)           | edit        | `generate_slow_dynamics` helper + injection in `_create_linear` |
| [climatem/synthetic_data/precipitation.py](../climatem/synthetic_data/precipitation.py) | edit  | `decode_precip_field_gamma_v2` + dispatch in `generate_precipitation` |
| [climatem/synthetic_data/generate_savar_datasets.py](../climatem/synthetic_data/generate_savar_datasets.py) | edit | New kwargs; slow-dynamics pregen; Temp/Precip call ordering + Gamma wiring |
| [climatem/data_loader/savar_dataset.py](../climatem/data_loader/savar_dataset.py) | edit        | v2 hparams; Temp artefact loading; `_extract_temp_sequences`; cache-key suffix |
| [climatem/data_loader/causal_datamodule.py](../climatem/data_loader/causal_datamodule.py) | edit  | `CausalDataset` gets `gt_temp_*`; returns dict when ANY GT field present (not only when forcings are on — critical for `is_forced=false` runs) |
| [climatem/data_loader/climate_datamodule.py](../climatem/data_loader/climate_datamodule.py) | edit  | Declares all 12 v2 params in `__init__` so Lightning's `save_hyperparameters()` captures them — without this the v2 flags silently default to off downstream |
| [climatem/model/tsdcd_latent.py](../climatem/model/tsdcd_latent.py)               | edit        | `PrecipHead` v2 rewrite (Gamma NLL, backward-compat); new `TempHead`; `LatentTSDCD.__init__`/`forward` wiring; 9-tuple return |
| [climatem/model/train_model.py](../climatem/model/train_model.py)                 | edit        | `get_nll(..., gt_temp=)`; 9-tuple unpack; `temp_recons_coeff · temp_recons_loss` in total loss |
| [scripts/main_picabu.py](../scripts/main_picabu.py)                               | edit        | Pass Temp/Gamma init to `LatentTSDCD`                          |
| [configs/single_param_file_savar.json](../configs/single_param_file_savar.json)   | edit        | New fields, all defaulted to off                                |

Implementation status of the goal architecture:
- **Dual-channel encoder: IMPLEMENTED (July 2026)** via the native `d` dimension —
  Temp is encoder variable 2 (`d=2`, per-variable `d_z=4`), the causal mask is
  `(tau, 8, 8)` with cross-variable edges, so `L_TT` and SLP→Temp are
  mask-discovered under the sparsity constraint. `TempHead` is disabled in this
  mode; the Gamma-shape channel reads the var-1 posterior slice. GT generation
  uses `temp_slp_lag=1` so the SLP→Temp edge is representable by the
  lagged-only transition. Gate: `model_params.dual_channel_encoder`.
- Still deferred: forcing latents in dual mode (`use_forced_latents` guarded),
  per-variable unequal latent counts (spare-latent padding used instead).

---

## 12. Diagnostic plots (v2 suite)

The plot suite lives in [climatem/plotting/plot_savar_output.py](../climatem/plotting/plot_savar_output.py) on the `SavarPlotter` class. Every method guards on artefact presence (loaded by `prepare_savar_context`), so **legacy runs behave identically** — the whole suite is a no-op when v2 artefacts aren't on disk.

Trigger points:
- **Per-iteration (train + valid)** at `iteration % plot_freq == 0` in [climatem/model/train_model.py](../climatem/model/train_model.py) — fires `plot_temp_reconstruction`, `plot_gamma_shape`, `plot_temp_mode_strength_recovered`. `plot_temp_L_matrices` fires less often (every `5 × plot_freq`) to keep disk usage sane.
- **End-of-training** inside `SavarPlotter.plot_sparsity` — fires the full v2 suite: all Temp plots, Gamma diagnostics, and (only when `enable_slow_dynamics: true`) the slow-dynamics diagnostics.
- **Post-training** in [scripts/main_picabu.py](../scripts/main_picabu.py) — additionally saves `temp_L_TW_learned.npy`, `temp_W_T_learned.npy`, `precip_W_k_learned.npy` and re-runs the v2 plot suite explicitly (idempotent — same figures overwrite).

### The identifiability question each plot answers

| Plot | Question it answers | What to look at |
|------|---------------------|-----------------|
| `plot_temp_L_matrices` | Is `L_TW` (SLP → Temp) being recovered? Also: what are we *not* learning in head-only mode? | Row 1: learned vs GT `L_TW` diff. Row 2: `L_TT`/`L_TF_co2`/`L_TF_aer` are GT-only red-labelled — those edges live only in the generator, not the model. |
| `plot_temp_reconstruction` | Is `W_T` decoding sensible Temp fields? | Per-pixel correlation map + RMSE map + a few sample snapshots. Correlation mean > 0.5 = model is tracking Temp. |
| `plot_temp_mode_strength_recovered` | Are the Temp latent amplitudes recovered in the right frame? | GT vs learned time series per mode, projected onto GT `W_T` basis. Ratio ≈ 1 = right scale. |
| `plot_gamma_shape` | **v2's key test** — is Temp actually modulating the Gamma shape? | Three columns per sampled timestep: GT `k(x)`, learned `k(x)` (Hungarian-aligned), and empirical `1/CV²` of precip. Title prints spatial correlation between GT k and empirical 1/CV² — this is the number that matters. |
| `plot_precip_predictive_distribution` | Does the Gamma likelihood assumption actually hold spatially? | Empirical precip histogram at top-variance pixels vs the fitted `Γ(k, μ/k)` PDF. If the PDF hugs the histogram → assumption holds. |
| `plot_temp_latent_forcing_response` | Are Temp latents tracking the forcings (indirectly through z_W)? | Per-latent time series with CO2 / mean-aerosol overlaid on twin axis. |
| `plot_slow_drift` | Is the slow OU mean-drift channel visible in the data? | GT drift per SLP latent, with Butterworth low-pass of recovered z_W overlaid. Overlay should track. |
| `plot_slow_variance_env` | Is the slow variance envelope visible? | GT envelope vs rolling-window std of recovered z_W (normalised). |
| `plot_psd_by_variable` | Which frequency band does each variable live in? | log-log PSD of z_W, z_T, CO2, aerosol on one axis. Slow-dynamics low-frequency shoulder should be visible on z_W. |

### Shared utility

`hungarian_align_modes(gt_modes_2d, inf_modes_2d, min_cos_threshold=0.3)` — module-level helper factored out and used by every v2 plot that needs to align learned modes to GT via spatial-cosine Hungarian. Returns `(permutation, signs, match_cos, alignment_ok)`. The 0.3 threshold matches the gate used inline by `plot_precip_L_matrices` and `plot_adjacency_matrix_savar`; when alignment fails, plots fall back to raw indices with a clearly labelled warning banner.

`SavarPlotter.prepare_savar_context` reconstructs the dataset dir including the
v2 cache-key suffixes (`_temp{N}`, `_slow{tau}`) and prefers the datamodule's
own `savar_dataset_dir` when available. A lazy loader
(`_ensure_v2_artefacts_loaded`) re-attempts artefact loading at every plot
trigger, so a run that started before artefacts existed still picks them up.

All 9 plot functions were verified against a mock learner + model on CPU
(each produced a valid PNG) before the first GPU run.

---

## 13. Empirical findings so far (July 2026)

### 13.0 Dual-channel results — run 4 (2026-07-19)

First fully honest dual-channel run: Temp modes offset off the SLP grid, sparse
`L_TT`, and **no GT initialisation of any learnable parameter**.

**Representation — solved** (converged by iteration 5000):

| check | result |
|---|---|
| SLP mode recovery | **4/4 at sigma-ratio 1.00** |
| SLP decoder columns | own SLP modes at cos = 1.00, cross-variable leakage 0.01-0.04 |
| Temp decoder columns | own the 3 Temp modes at cos 0.98-1.00, + 1 spare (norm 0.027) |

**Causal graph** (permutation-aligned — raw unaligned numbers are meaningless,
the learned latent order is not the GT order):

| block | GT | learned | P | R |
|---|---|---|---|---|
| SLP -> SLP | 10 | 9 | 1.00 | 0.90 |
| **SLP -> Temp (`L_TW`)** | 7 | 8 | **0.88** | **1.00** |
| Temp -> Temp (`L_TT`) | 4 | 12 | 0.25 | 0.75 |
| Temp -> SLP (anti-causal) | **0** | **17** | 0.00 | — |
| overall | 21 | 46 | 0.41 | 0.90 |

`SLP -> Temp` is the capability the dual-channel architecture exists to provide,
and it works: every GT edge found, one false positive. `L_TT` recovers all 3 AR
self-loops but misses the single real off-diagonal edge (coef 0.263).

### 13.1b LIMITATION — precipitation collapses to a spatially-flat Gamma

**Status: open limitation, parameter mitigation under test (not a wiring bug).**

Under the frozen-`W_P` PrecipHead with a Gamma NLL, the model reliably converges
to a spatially-constant precipitation prediction and does not recover the
SLP->precip coupling `L_PW`.

Evidence it is a training-dynamics trap, not a broken head:
- The head is correctly constructed (`W_k`, `log_k_bias`, `L` all present and
  wired; the Gamma NLL is nonzero and finite; init gradient on `L` has norm 3.88).
- **Isolation test** — fit only `L, W_k` on clean GT latents (Adam, 800 steps):
  reaches **corr 0.98** with GT `L_PW`. The head *can* represent the mapping.
- **Full training** — trained `L` has mean|abs| 0.002 and **corr 0.01** with GT
  (i.e. random). Both channels collapse: `mu = softplus(z_P·W_P) ≈ softplus(0)
  ≈ 0.69` and `k = softplus(z_T·W_k + log_k_bias) ≈ 1.04`, uniform in space.

Why it happens: GT precip has mean 0.78, std 1.06. A *constant* Gamma(k=1.04,
mean=0.69) already matches the mean and scores a decent NLL. That flat solution
is a strong local optimum; the frozen-`W_P` design means the only route to
spatial structure is through `L` (and `z_W`), and gradient descent parks at the
constant before developing it. The loss/penalty curves confirm the encoder+ELBO
converge by ~iteration 1500, so the head has thousands of flat-reconstruction
iterations available and still does not escape — ruling out slow convergence.

This is the *same* constant-mean attractor first seen in the head-only precip
(the original `mu = 0.693` collapse). The Gamma shape channel (`W_k`) inherits
the same fate: with `z_P` and thus `mu` flat, there is no residual structure for
the shape term to explain.

Mitigation being tested (parameter-only, no code change): raise
`precip_recons_coeff` (100 -> 500) so the precip gradient dominates enough to
leave the flat basin. Since the mean is already matched at the flat solution,
extra weight lands mostly on the structure-learning gradient. If this fails, the
honest conclusion is that a frozen-`W_P` + Gamma-NLL head is prone to a
degenerate optimum on this benchmark — a reportable limitation of that head
design, independent of the causal-discovery machinery.

### 13.1 The over-connection was a mis-specified budget, not a model failure

The model learned 46 edges against a 21-edge ground truth, 17 of them in the
anti-causal block. Cause:

`scripts/main_picabu.py` **overrides** `optim_params.sparsity_upper_threshold`
by difficulty (the JSON value is ignored for SAVAR runs). For `med_hard` it was
`3 / (d_z * tau)` — "allow ~3N edges out of N^2*tau possible", correct for d=1.
The dual-channel work moved `sparsity_normalization` to `(d*d_z)^2 * tau` but
left the formula on per-variable `d_z`, so for d=2 the budget came out **2x too
large**: threshold 0.15 -> **48 allowed edges**. The model filled it (46) and
the ALM correctly reported the constraint SATISFIED (0.1437 < 0.15) — no pruning
pressure was ever applied.

Ruled out first: thresholding is *not* the cause. The mask is already saturated
before binarisation (median 0.000, zero entries in 0.1-0.5), so the threshold
step changes the L1 norm by 1.00x.

Fixed: the formula now uses `n_latents_total = d_z * (2 if dual_channel else 1)`.
d=2 budget 48 -> **24 edges** (GT 21); d=1 unchanged at 12. The next run is the
first in which the anti-causal edges face real pruning pressure — a genuine test
of whether the sparsity constraint alone can enforce causal asymmetry.

### 13.2 Earlier findings


- **Generation validates quantitatively.** Pixel-by-pixel correlation between
  the designed Gamma shape `k(x)` and the empirical `1/CV²` of generated precip
  is **r = +0.80** (400 pixels). Per-pixel histograms follow the designed
  `Γ(k, θ)` densities. See `meeting_assets/` at the repo root.
- **Dead-latent issue — RESOLVED (cause: slow-dynamics channel).** On v2 data
  with slow dynamics, one of four SLP climate modes consistently failed to
  recover (σ-ratio ≈ 0.03–0.09; always the same GT mode). Two controls:
  (1) heads disabled, slow dynamics on → failure reproduces (heads exonerated);
  (2) heads disabled, slow dynamics off → **perfect 4/4 recovery**
  (σ-ratio = 1.00, 1.00, 1.01, 1.00). The unobserved OU drift + variance
  envelope costs one mode of recovery at default amplitudes
  (`slow_drift_amplitude=0.15`, `slow_variance_amplitude=0.3`). This is a
  quantified robustness result, not a bug — the channel was designed as a
  stressor. Follow-ups: amplitude-sweep ablation; test Temp/Gamma head
  recovery on slow-free data first.
- **Head-collapse issue — RESOLVED (cause: generation SNR, independent of the
  dead latent).** Even with a fully healthy z_W (post slow-dynamics fix), the
  Temp/Precip heads collapsed toward zero (`μ = softplus(0) ≈ 0.693`
  everywhere). Oracle diagnostic: the GT temp field was **99.5% observation
  noise** (`create_random_mode` blob amplitudes ~0.007 vs `obs_noise_scale`
  0.10), so the best possible linear head could explain only 0.2% of temp
  variance — zero was effectively the optimum, and every training-side fix
  (init, coeff, penalty) was aimed at an unwinnable objective. Fixed at
  generation: `W_T` rescaled to hit `target_snr = 3.0` (temp signal fraction
  0.5% → 87%; oracle 0.2% → 39%), and in the Gamma path `W_P` rescaled so
  mean-channel logits have std `mean_logit_std = 1.0` (precip mean oracle
  0.0% → 22%). The Gamma *shape* channel validated at r = +0.80 all along
  because it measures variability, not level, and never fought the obs noise.
  Remaining unexplained variance is by-design: z_T's AR component (invisible
  to a lag-0 head) and Gamma sampling noise.
