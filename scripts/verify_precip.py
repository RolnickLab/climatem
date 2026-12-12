"""Sanity-check plots for multi-variable SAVAR precipitation (Phase 1).

Run after a SAVAR generation with ``enable_precip=True``. Produces one combined
figure that lets you eyeball whether the precipitation pipeline is producing
sensible data:

- W_P spatial templates (one panel per precip mode)
- Link coefficient matrix (rows = precip modes, cols = parents)
- z_P trajectories vs z_W trajectories (parent vs child)
- pr field at a few representative timesteps
- pr value histogram (per channel + global)
- Correlation of each z_P with its strongest parent (sanity for the kernel)

Usage::

    python scripts/verify_precip.py <savar_dataset_dir> [--out plot.png]

If --out is omitted, saves to ``<savar_dataset_dir>/precip_verification.png``.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load(path: Path):
    if not path.exists():
        sys.exit(f"missing: {path}")
    return np.load(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("savar_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    d = args.savar_dir
    pr = _load(d / "pr.npy")  # (spatial, T)
    w_p = _load(d / "precip_mode_weights.npy")  # (n_precip, lat, lon)
    z_p = _load(d / "precip_z_latent_trajectory.npy")  # (n_precip, T)
    link = _load(d / "precip_link_coeffs.npy")  # (n_precip, n_parents)
    slp = _load(d / "savar.npy")  # (spatial, T)
    mode_weights = _load(d / "mode_weights.npy")  # (n_slp, lat, lon)

    n_precip, lat, lon = w_p.shape
    n_slp = mode_weights.shape[0]
    T = pr.shape[1]

    # Project SLP back to z_W (same trick the precip module uses internally)
    z_w = mode_weights.reshape(n_slp, -1) @ slp  # (n_slp, T)

    fig = plt.figure(figsize=(16, 4 * (n_precip + 1)))
    gs = fig.add_gridspec(n_precip + 3, max(4, n_precip), hspace=0.45, wspace=0.35)

    # Row 0: W_P templates
    vmax_w = float(np.max(np.abs(w_p)))
    for p in range(n_precip):
        ax = fig.add_subplot(gs[0, p])
        ax.imshow(w_p[p], cmap="RdBu_r", vmin=-vmax_w, vmax=vmax_w)
        ax.set_title(f"W_P mode {p}")
        ax.set_xticks([])
        ax.set_yticks([])

    # Row 1: link coefficient matrix (z_W -> z_P only — forcings act transitively via z_W)
    ax = fig.add_subplot(gs[1, :])
    im = ax.imshow(link, aspect="auto", cmap="viridis")
    ax.set_xlabel("parent SLP mode index")
    ax.set_ylabel("precip mode")
    ax.set_title(
        f"link coefficients z_W -> z_P (n_precip={n_precip}, n_slp={link.shape[1]}; "
        f"nonzero={int(np.count_nonzero(link))}/{link.size})"
    )
    plt.colorbar(im, ax=ax, fraction=0.02)

    # Row 2: z_P trajectories vs z_W (last 2000 steps to keep it readable)
    last_n = min(2000, T)
    sl = slice(T - last_n, T)
    ax = fig.add_subplot(gs[2, :])
    years = np.arange(last_n)
    for k in range(n_slp):
        ax.plot(years, z_w[k, sl], alpha=0.4, linewidth=0.8, label=f"z_W[{k}]")
    for p in range(n_precip):
        ax.plot(years, z_p[p, sl], linewidth=1.4, label=f"z_P[{p}]")
    ax.set_title(f"Latent trajectories (last {last_n} steps): z_W (thin) vs z_P (thick)")
    ax.set_xlabel("timestep")
    ax.set_ylabel("amplitude")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    ax.grid(alpha=0.3)

    # Row 3: pr field at 3 representative timesteps + histograms
    pr_field_2d = pr.T.reshape(T, lat, lon)
    vmax_pr = float(np.max(np.abs(pr_field_2d)))
    for j, frac in enumerate((0.1, 0.5, 0.9)):
        t = int(T * frac)
        ax = fig.add_subplot(gs[3, j])
        ax.imshow(pr_field_2d[t], cmap="RdBu_r", vmin=-vmax_pr, vmax=vmax_pr)
        ax.set_title(f"pr field @ t={t}")
        ax.set_xticks([])
        ax.set_yticks([])

    # Last slot in row 3: histogram + parent-correlation summary
    ax = fig.add_subplot(gs[3, max(3, n_precip - 1)])
    ax.hist(pr.ravel(), bins=80, alpha=0.7, color="tab:blue")
    ax.set_xlabel("pr value")
    ax.set_ylabel("count")
    ax.set_title(f"pr histogram (mean={pr.mean():.3f}, std={pr.std():.3f})")

    # Parent correlation: for each precip mode, find strongest z_W parent and report corr at lag 0.
    print("=== precip-parent correlations (lag=0, z_W only) ===")
    for p in range(n_precip):
        slp_weights = link[p, :n_slp]
        if slp_weights.sum() == 0:
            print(f"  z_P[{p}]: no SLP parents (all kernel-pruned)")
            continue
        strongest = int(np.argmax(slp_weights))
        corr = np.corrcoef(z_p[p], z_w[strongest])[0, 1]
        print(
            f"  z_P[{p}] strongest z_W parent = z_W[{strongest}] "
            f"(weight={slp_weights[strongest]:.3f}); corr(z_P[p], z_W[parent]) = {corr:+.3f}"
        )

    out_path = args.out or (d / "precip_verification.png")
    fig.suptitle(f"Precipitation Phase 1 verification — {d.name}", fontsize=12)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\nsaved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
