# Multi-variable SAVAR with Precipitation — Implementation Guide

Status: implemented and runnable end-to-end as of 2026-06-17.
Toggle: `savarParams.enable_precip` (default `false`). Setting it to `true` activates everything below.

This document describes the current state of the multivariable extension: what was added, where it lives, and how it interacts with the existing SLP-only pipeline. It is the answer to "how does the precipitation extension work".

---

## 1. Design choice (one paragraph)

We extended SAVAR from one variable (SLP) to two variables (SLP + precipitation). The agreed design from the project meeting:

- **z_W**: SLP climate latents — unchanged from the original SAVAR setup, with AR dynamics and (when forcings are enabled) influence from z_F.
- **z_F**: CO₂ + aerosol forcing latents — unchanged.
- **z_P**: NEW precipitation latents — *downstream-only*. No AR self-loops, no direct edges from z_F. Their only parents are z_W.

The precipitation field is a linear decode of z_P through a fixed spatial decoder W_P.

```
z_W(t)  =  AR(z_W(t-1..t-tau))  +  P_c · z_W(t)  +  P_f · z_F(t)  +  noise        (existing SAVAR)
z_P(t)  =  L · z_W(t)  +  latent_noise                                            (NEW, lag = 0)
P(x,t)  =  W_P · z_P(t)  +  obs_noise                                             (NEW, linear, frozen W_P)
```

The lag of zero between z_W and z_P is intentional: precipitation responds to SLP at the same time step.

---

## 2. Data flow diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       SYNTHETIC DATA GENERATION                              │
│                       (climatem/synthetic_data)                              │
│                                                                              │
│  forcing trajectories          GT mode weights W_W (spatial Gaussians)       │
│      │                                  │                                    │
│      ▼                                  ▼                                    │
│  ┌──────────────────────────────────────────────────────┐                    │
│  │  SAVAR (savar.py): z_W AR dynamics + forcings,        │                   │
│  │  decode SLP = W_W · z_W + noise        ── savar.npy   │                   │
│  └──────────────────────────────────────────────────────┘                    │
│                              │                                               │
│                              │ z_W trajectory                                │
│                              ▼                                               │
│  ┌──────────────────────────────────────────────────────┐                    │
│  │  precipitation.py (NEW):                              │                   │
│  │    1. Build precip mode CENTRES + W_P spatial         │                   │
│  │       templates (Gaussian blobs)                      │                   │
│  │    2. Build link coeffs L:                            │                   │
│  │       L[p, w] = kernel(dist(centre_p, centre_w))     │                   │
│  │       Gaussian decay, threshold prune, sign-flip      │                   │
│  │    3. z_P(t) = L · z_W(t) + latent_noise              │                   │
│  │    4. pr(t) = W_P · z_P(t) + obs_noise                │                   │
│  │                                                       │                   │
│  │  Saves: pr.npy, precip_mode_weights.npy,              │                   │
│  │         precip_link_coeffs.npy                        │                   │
│  └──────────────────────────────────────────────────────┘                    │
└─────────────────────────────────────────────────────────────────────────────┘
                                   │
                                   │ disk: pr.npy + W_P + GT L
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         DATA LOADER                                          │
│                  (climatem/data_loader/savar_dataset.py)                     │
│                                                                              │
│  Loads SLP sequences (x, y) as before.                                       │
│  Additionally when enable_precip:                                            │
│    - loads pr.npy, W_P, GT L                                                 │
│    - emits gt_precip[t] alongside (x, y) — per-batch precip target           │
│    - exposes datamodule.precip_w (frozen W_P) and                            │
│      datamodule.gt_precip_link_coeffs (GT L, for plots only)                 │
└─────────────────────────────────────────────────────────────────────────────┘
                                   │
                                   │ batch = {x, y, gt_precip, …}
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           MODEL                                              │
│              (climatem/model/tsdcd_latent.py — LatentTSDCD)                  │
│                                                                              │
│   x (history) ───► encoder ───► q_mu_y[:, 0, :n_climate] = z_W estimate      │
│                                       │                                      │
│                                       │                                      │
│                                       ▼                                      │
│                                  ┌─────────────────────────────┐             │
│                                  │ existing SLP forward path:  │             │
│                                  │  transition → pz_mu  ──┐    │             │
│                                  │  decoder W → x̂        │     │             │
│                                  │  forcing decoders     │     │             │
│                                  │  → recons + KL losses │     │             │
│                                  └───────────────────────┼─────┘             │
│                                                          │                   │
│                                       z_W ──────────────►│                   │
│                                                          │                   │
│                                  ┌───────────────────────┴─────┐             │
│                                  │  NEW: PrecipHead             │             │
│                                  │   z_W ─► z_P = L · z_W        │            │
│                                  │   z_P ─► pr_pred = W_P · z_P │             │
│                                  │   loss = MSE(pr_pred, gt_pr) │             │
│                                  │   L is learnable, W_P frozen│             │
│                                  └─────────────────────────────┘             │
│                                                                              │
│  Total loss = elbo + crps + spectral + forcing_recons + forcing_latent      │
│             + sparsity_reg + ortho_reg + decoder_util                       │
│             + precip_recons_coeff · precip_recons_loss   (NEW)              │
└─────────────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       END-OF-TRAINING ARTEFACTS                              │
│                                                                              │
│  - precip_L_learned.npy   (raw L from PrecipHead)                            │
│  - precip_L_gt.npy        (GT L from data gen)                               │
│  - precip_L_matrices.png  (side-by-side L_gt | L_aligned | diff)             │
│  - precip_L_thresholded.png  (binary edge masks)                             │
│  - precip_reconstruction.png  (per-pixel variance, correlation, snapshots)   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Data generation (`climatem/synthetic_data/precipitation.py`)

A new, self-contained module that runs *after* SAVAR data is generated. It reuses the SLP trajectory `z_W` produced by SAVAR — no re-simulation.

**Inputs**: SLP latents `z_W` (from SAVAR), grid geometry, RNG.

**Outputs** (saved to the same dataset dir, with `_precip` suffix added to the directory name):
- `pr.npy`: precipitation field, shape `(spatial, time)` like SLP
- `precip_mode_weights.npy`: GT spatial templates W_P, shape `(n_precip, lat, lon)`
- `precip_link_coeffs.npy`: GT L matrix (the z_W → z_P coefficient matrix), shape `(n_precip, n_slp)`

### Key choices

| What | How | Why |
|------|-----|-----|
| Precip mode locations | Random in `[0,1]²` per SAVAR convention | Independent of SLP mode centres so each precip mode is at a distinct location |
| W_P spatial shape | Same Gaussian-blob generator as SAVAR modes | Visually comparable to SLP modes |
| Link L[p, w] | `0.40 · exp(-dist(centre_p, centre_w)² / (2σ²))` with σ = 0.30, then threshold-prune at 0.05 | Encodes "nearby SLP latent drives nearby precip latent". Threshold gives sparsity. |
| Sign flips | Random ±1 per (p,w) link | So L isn't strictly positive — captures negative SLP→precip relationships |
| Latent noise | std 0.05 added to `z_P = L · z_W + ε_latent` | Models residual variability not explained by SLP |
| Observation noise | std 0.10 per pixel, Gaussian | Models measurement error / fine-scale variability |

### Lag = 0 convention

`z_P(t) = L · z_W(t) + ε_latent` — *not* `z_W(t-1)`. Precipitation responds instantaneously (within the daily/monthly resolution) to the SLP pattern. This matches climate physics: pressure gradient drives precip in the same time bin.

---

## 4. Model: `PrecipHead`

Defined in [climatem/model/tsdcd_latent.py:224](climatem/model/tsdcd_latent.py#L224). It's a small `nn.Module` attached to the main `LatentTSDCD` model.

```python
class PrecipHead(nn.Module):
    def __init__(self, n_slp_latents, n_precip_latents, w_p_init):
        self.L = nn.Parameter(torch.empty(n_precip_latents, n_slp_latents))
        nn.init.normal_(self.L, mean=0.0, std=0.1)
        # Frozen W_P — loaded from data gen, stays fixed during training
        self.register_buffer("w_p_flat", torch.as_tensor(w_p_init.reshape(n_p, -1)))

    def forward(self, z_w):
        z_p = z_w @ self.L.T            # (batch, n_precip)
        pr_pred = z_p @ self.w_p_flat    # (batch, spatial)
        return z_p, pr_pred
```

### Why W_P is frozen

The precip spatial decoder W_P is given from the data generator. The model learns only the **causal link matrix L** — i.e. *which SLP latent influences which precip latent*. This is the actual scientific question; the spatial decoder is identifiability-equivalent to choosing a basis for z_P, so we fix it.

### Where it's wired in

[climatem/model/tsdcd_latent.py:419-432](climatem/model/tsdcd_latent.py#L419-L432) — `LatentTSDCD.__init__` constructs the head iff `n_precip_latents > 0 AND precip_w_init is not None`. Otherwise `self.precip_head = None` and the entire feature is a no-op.

[climatem/model/tsdcd_latent.py:910-916](climatem/model/tsdcd_latent.py#L910-L916) — `LatentTSDCD.forward` computes the precip loss when `gt_precip is not None`:

```python
if self.precip_head is not None and gt_precip is not None:
    z_w_target = q_mu_y[:, 0, :n_climate_latents]
    _z_p, pr_pred = self.precip_head(z_w_target)
    gt_flat = gt_precip.reshape(gt_precip.shape[0], -1)
    precip_recons_loss = torch.mean((pr_pred - gt_flat) ** 2)
```

Note that the input to PrecipHead is the **encoder posterior mean at the target time**, sliced to climate latents only. This is the model's current estimate of `z_W(t)` — consistent with the data-gen lag-0 convention.

### Loss aggregation

[climatem/model/train_model.py:740](climatem/model/train_model.py#L740) — added to the total loss with coefficient `precip_recons_coeff`:

```
total_loss = ... existing terms ...
           + optim_params.precip_recons_coeff * precip_recons_loss
```

Default coeff is 100 in the savar config. Precip MSE is ~0.01 (because per-pixel std is ~0.1), so coeff=100 brings the precip term into the same order of magnitude as the other reconstruction losses.

---

## 5. Training: what gradient flows where

```
gt_precip ──────────────────────┐
                                ▼
x ──► encoder ──► q_mu_y ──► z_W ──► L ──► z_P ──► W_P (frozen) ──► pr_pred ──► MSE(gt_pr)
       (trained)       │         (trained)      │ (frozen)                    │
                       │                        │                             │
                       ▼                        ▼                             ▼
              existing SLP loss      identifiability:               grads only reach
              (recons, KL,           L absorbs the                  L; can't change W_P
              forcings, …)          z_W → z_P relationship         (it's not a Parameter)
```

Three gradient sources contribute to `L`:

1. **`precip_recons_loss`** (direct, primary): MSE between predicted and GT precip fields. This is what teaches L the right structure.
2. **Indirect through z_W** (via encoder): the encoder's q_mu_y is also pushed by the precip loss because z_W appears in `pr_pred = W_P · L · z_W`. So the encoder learns to produce a z_W that's useful for both SLP reconstruction AND precip prediction.
3. **No gradient flows to W_P** because it's registered as a buffer, not a parameter.

---

## 6. Evaluation (plots only — no permutation-driven metrics in scripts)

A repeated pitfall in causal discovery is **silent bad-permutation metrics**: align learned modes to GT via spatial cosine, compute SHD on the aligned matrices, and report numbers — when the alignment itself is unreliable, the metrics are garbage but look fine. We avoid this by routing all permutation logic *only through the plotting code*, gated by a cosine-quality check.

### `plot_precip_L_matrices` ([climatem/plotting/plot_savar_output.py:1262](climatem/plotting/plot_savar_output.py#L1262))

Takes raw `L_learned` and `L_gt` (not pre-aligned). Internally:

1. Compute spatial-cosine similarity matrix between learned climate-mode patterns and GT climate-mode patterns.
2. Hungarian assignment finds the best one-to-one matching across all model climate latents (so a spare "background" latent can be left unmatched).
3. **Quality gate**: if any matched cosine `|cos| < 0.3`, alignment is rejected — plot uses the *unpermuted* matrix and the metrics block is skipped entirely.
4. If alignment passes:
   - Plot side-by-side `L_gt | L_aligned | L_aligned − L_gt`
   - Compute and **log** SHD / precision / recall / row-wise correlation
   - Also produce binary-edge plot `precip_L_thresholded.png`

The `main_picabu.py` script does *not* compute these metrics itself — it just saves the raw npy artefacts and calls the plotter. This is deliberate: the plotter is the single owner of permutation + metric computation, so a bad alignment can't sneak into a JSON dump.

### `plot_precip_reconstruction` ([climatem/plotting/plot_savar_output.py:1335](climatem/plotting/plot_savar_output.py#L1335))

Pulls one validation batch, runs encode → PrecipHead, plots:

- **Per-pixel variance** of GT vs predicted vs (pred − GT)
- **Per-pixel correlation** between GT and predicted (over the batch) + `|corr|` map
- **Per-snapshot view** of 4 samples (GT pr | pred pr | residual)

Why variance + correlation rather than batch-mean: z_W is stationary AR with zero mean over enough samples, so both GT and pred temporal means are ≈ 0. Variance/correlation reflect structural agreement; mean would just be sampling noise.

---

## 7. Config knobs

The savar config (`configs/single_param_file_savar.json`) controls precipitation via three blocks:

```jsonc
{
  "model_params": {
    "n_precip_latents": 4,        // size of z_P; must match precip_mode_weights.shape[0]
    …
  },
  "optim_params": {
    "precip_recons_coeff": 100.0, // weight on MSE(pr_pred, gt_precip) in total loss
    …
  },
  "savar_params": {
    "enable_precip": true,        // master switch — without this nothing precip-related runs
    …
  }
}
```

To disable: `enable_precip: false` and everything precip-related becomes a no-op (data isn't generated, head isn't constructed, plots skip).

Hard-coded defaults in `precipitation.py` (promote to config if you need to ablate):
- `DEFAULT_N_PRECIP_MODES = 4`
- `DEFAULT_KERNEL_SIGMA = 0.30`
- `DEFAULT_STRENGTH_SLP = 0.40`
- `DEFAULT_LINK_THRESHOLD = 0.05`
- `DEFAULT_LATENT_NOISE_STD = 0.05`
- `DEFAULT_OBS_NOISE_SCALE = 0.10`

---

## 8. File inventory

New files:
- `climatem/synthetic_data/precipitation.py` — data generation
- `docs/MULTIVAR_PRECIP_GUIDE.md` — this file

Modified files (search for `precip` in each):
- `climatem/config.py` — `savarParams.enable_precip`, `modelParams.n_precip_latents`, `optimParams.precip_recons_coeff`
- `climatem/synthetic_data/generate_savar_datasets.py` — calls `generate_precipitation` after SAVAR
- `climatem/data_loader/savar_dataset.py` — loads pr.npy, W_P, gt L; emits `gt_precip` in batches; `_precip` suffix on cache key
- `climatem/data_loader/causal_datamodule.py` — plumbs gt_precip + W_P through datamodule
- `climatem/model/tsdcd_latent.py` — `PrecipHead` class; integration in `LatentTSDCD.__init__` and `.forward`
- `climatem/model/train_model.py` — `get_nll` returns precip_recons_loss; weighted into total loss
- `climatem/plotting/plot_savar_output.py` — `plot_precip_L_matrices`, `plot_precip_reconstruction` methods on `SavarPlotter`
- `scripts/main_picabu.py` — saves raw L matrices; calls plotter methods (no metrics here)
- `configs/single_param_file_savar.json` — three knobs enabled

---

## 9. What's not done / known gaps

- **Per-batch lag-0 only**: precip uses `q_mu_y[:, 0, :n_climate]` (target time only). The data-gen also uses lag 0. Both consistent. A future lag-1 mode would require both ends to change.
- **W_P frozen**: by design. If you ever want to learn it (e.g. real precip data with unknown spatial templates), make `w_p_flat` an `nn.Parameter` and remove the buffer registration.
- **No mask on z_P parents**: PrecipHead's L is fully dense (n_precip × n_slp). Sparsity is encouraged via the small init (std 0.1) but not constrained. If you want a sparse z_W → z_P graph, add an L1 penalty on L or a Gumbel-sigmoid mask analogous to the transition mask.
- **Quality gate at cos = 0.3**: chosen heuristically. If decoder modes are very weak (low ortho convergence), even genuinely correct alignments may fail this; tune if it triggers too often.

---

## 10. Quick sanity checks

After a run, the logs should contain:
- `[PRECIP] start: n_precip=4, kernel_sigma=0.300, …` (data gen)
- `[PRECIP] link_coeffs shape=(4, 4), nonzero=X / 16` (GT L)
- `[PRECIP] saved 4 artefacts to /path/to/data_dir_precip` (data written)
- `[PRECIP] gt_precip_train shape: (N, 20, 20)` (data loader picked it up)
- `[PrecipHead] enabled: n_slp_latents=…, n_precip_latents=4, w_p shape=(4, 20, 20)` (model wired)
- `[DEBUG iter 1000] precip_recons=… L.norm=… L.grad.norm=…` (loss is non-zero, gradient flowing)
- `[PrecipHead L plot] alignment OK: …` or `alignment rejected: …`
- `Saved precip_L_matrices.png`, `Saved precip_L_thresholded.png`, `Saved precip_reconstruction.png`

If any are missing, the failure point is in the corresponding stage.
