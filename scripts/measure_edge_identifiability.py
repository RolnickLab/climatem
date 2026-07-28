"""
Measure WHICH ground-truth SLP->Temp edges a trained run actually recovers.

Motivation
----------
The SAVAR benchmark deliberately keeps a LOOSE magnitude range on ``L_TW`` instead of
pruning everything weak away. That is only defensible if we then MEASURE where the
identifiability floor sits, rather than reporting one blended recall number that mixes
easily-found strong edges with edges no method could detect. This script produces:

1. **Recall by provenance** — ``local`` (spatially adjacent, advective) vs
   ``teleconnection`` (long-range, ENSO-like). A method that only finds neighbours is
   qualitatively different from one that finds remote causation; a single number hides
   that distinction entirely.
2. **Recovery vs true |coefficient|** — the empirical identifiability floor: the
   magnitude below which edges stop being recovered. This is a benchmark RESULT, not a
   knob; it tells us which GT edges are fair to score against.

Usage
-----
    python scripts/measure_edge_identifiability.py \
        --run-dir  /path/to/results/<run_name> \
        --data-dir /path/to/SAVAR_DATA_TEST/<dataset_name> \
        [--threshold 0.5] [--out edge_identifiability.png]

Reads only saved artefacts (``plots/w_decoder.npy``, ``plots/graphs.npy`` and the
generator's ``temp_link_coeffs.npy``) — no model rebuild, no GPU.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment


def _align(learned_modes: np.ndarray, gt_modes: np.ndarray):
    """
    Hungarian-match learned spatial modes to GT modes by |cosine| similarity.

    ``learned_modes`` (n_learned, n_pix), ``gt_modes`` (n_gt, n_pix). Returns
    ``(gt_to_learned, cosines)`` where ``gt_to_learned[g]`` is the learned index matched
    to GT mode ``g``. Uses |cos| because the decoder is non-negative while GT modes may
    carry either polarity; we are matching SUPPORT, not sign.
    """
    ln = learned_modes / (np.linalg.norm(learned_modes, axis=1, keepdims=True) + 1e-12)
    gn = gt_modes / (np.linalg.norm(gt_modes, axis=1, keepdims=True) + 1e-12)
    sim = np.abs(gn @ ln.T)  # (n_gt, n_learned)
    rows, cols = linear_sum_assignment(-sim)
    gt_to_learned = np.full(gt_modes.shape[0], -1, dtype=int)
    cosines = np.zeros(gt_modes.shape[0])
    for r, c in zip(rows, cols):
        gt_to_learned[r] = c
        cosines[r] = sim[r, c]
    return gt_to_learned, cosines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True, help="Results dir containing plots/ and params.json")
    ap.add_argument("--data-dir", type=Path, required=True, help="SAVAR dataset dir with temp_link_coeffs.npy")
    ap.add_argument("--threshold", type=float, default=0.5, help="Learned-adjacency binarisation threshold")
    ap.add_argument("--gt-threshold", type=float, default=0.01, help="|coef| above which a GT entry is an edge")
    ap.add_argument("--out", type=Path, default=None, help="Output figure path (default: run-dir/plots/)")
    args = ap.parse_args()

    plots = args.run_dir / "plots"
    w_dec = np.load(plots / "w_decoder.npy")  # (d, d_x, d_z_max) padded
    graphs = np.load(plots / "graphs.npy")  # learned adjacency, (..., n_total, n_total)
    params = json.loads((args.run_dir / "params.json").read_text())

    links = np.load(args.data_dir / "temp_link_coeffs.npy", allow_pickle=True).item()
    L_TW = np.asarray(links["L_TW"], dtype=float)
    prov = links.get("L_TW_provenance")
    if prov is None:
        raise SystemExit(
            "temp_link_coeffs.npy has no 'L_TW_provenance'. This dataset predates the "
            "teleconnection-aware generator — regenerate the SAVAR data before measuring."
        )
    prov = np.asarray(prov, dtype=object)
    n_temp, n_slp = L_TW.shape

    gt_slp = np.load(args.data_dir / "mode_weights.npy").reshape(n_slp, -1)
    gt_temp = np.load(args.data_dir / "temp_mode_weights.npy").reshape(n_temp, -1)

    # Learned spatial modes: variable 0 = SLP, variable 1 = Temp.
    slp_learned = w_dec[0].T[:n_slp] if w_dec[0].shape[1] >= n_slp else w_dec[0].T
    temp_learned = w_dec[1].T[:n_temp] if w_dec[1].shape[1] >= n_temp else w_dec[1].T
    slp_map, slp_cos = _align(slp_learned, gt_slp)
    temp_map, temp_cos = _align(temp_learned, gt_temp)

    # Learned adjacency: rows = target, cols = source. Temp block starts after the SLP
    # block on the flat ragged latent axis.
    adj = np.abs(np.asarray(graphs, dtype=float))
    if adj.ndim == 3:
        adj = adj.max(axis=0)  # collapse lags: an edge found at ANY lag counts
    d_z_slp = int(params.get("exp_params", {}).get("d_z", n_slp))
    off_temp = d_z_slp

    rows = []
    for t in range(n_temp):
        for s in range(n_slp):
            coef = abs(L_TW[t, s])
            is_gt = coef > args.gt_threshold
            lt, ls = temp_map[t], slp_map[s]
            found = False
            if lt >= 0 and ls >= 0:
                r, c = off_temp + lt, ls
                if r < adj.shape[0] and c < adj.shape[1]:
                    found = adj[r, c] > args.threshold
            rows.append(
                {"t": t, "s": s, "coef": coef, "prov": prov[t, s] or "none", "is_gt": is_gt, "found": bool(found)}
            )

    gt_rows = [r for r in rows if r["is_gt"]]
    print(f"\nmode alignment quality: SLP min|cos|={slp_cos.min():.2f}  Temp min|cos|={temp_cos.min():.2f}")
    if min(slp_cos.min(), temp_cos.min()) < 0.3:
        print("  !! WEAK alignment — per-edge attributions below are unreliable.")

    print(f"\n=== SLP->Temp recall by provenance (learned>{args.threshold}) ===")
    for cls in ("local", "teleconnection"):
        sub = [r for r in gt_rows if r["prov"] == cls]
        if sub:
            hit = sum(r["found"] for r in sub)
            mags = [r["coef"] for r in sub]
            print(
                f"  {cls:16s} {hit:2d}/{len(sub):2d} = {hit/len(sub):5.0%}   "
                f"|coef| {min(mags):.3f}-{max(mags):.3f}"
            )
    hit_all = sum(r["found"] for r in gt_rows)
    fp = sum(1 for r in rows if not r["is_gt"] and r["found"])
    print(f"  {'ALL':16s} {hit_all:2d}/{len(gt_rows):2d} = {hit_all/max(len(gt_rows),1):5.0%}   false positives: {fp}")

    # --- Identifiability floor: recovery as a function of true |coefficient| ---
    print("\n=== recovery vs true |coefficient| (identifiability floor) ===")
    mags = np.array([r["coef"] for r in gt_rows])
    hits = np.array([r["found"] for r in gt_rows], dtype=bool)
    edges = np.quantile(mags, np.linspace(0, 1, 5)) if len(mags) >= 4 else np.array([mags.min(), mags.max()])
    edges = np.unique(edges)
    floor = None
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (mags >= lo) & (mags <= hi)
        if m.sum():
            rate = hits[m].mean()
            print(f"  |coef| {lo:.3f}-{hi:.3f}: {hits[m].sum():2d}/{m.sum():2d} = {rate:5.0%}")
            if rate >= 0.8 and floor is None:
                floor = lo
    if floor is not None:
        print(f"  --> edges are reliably (>=80%) recovered above |coef| ~ {floor:.3f}")
    else:
        print("  --> no magnitude bin reached 80% recovery; floor is above the GT range")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for cls, mk in (("local", "o"), ("teleconnection", "^")):
        sub = [r for r in gt_rows if r["prov"] == cls]
        if sub:
            ax[0].scatter(
                [r["coef"] for r in sub], [1 if r["found"] else 0 for r in sub], marker=mk, s=60, alpha=0.7, label=cls
            )
    ax[0].set_xlabel("true |coefficient|")
    ax[0].set_ylabel("recovered")
    ax[0].set_yticks([0, 1])
    ax[0].set_yticklabels(["missed", "found"])
    ax[0].set_title("Edge recovery vs strength")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    centres = 0.5 * (edges[:-1] + edges[1:])
    rates = [hits[(mags >= lo) & (mags <= hi)].mean() if ((mags >= lo) & (mags <= hi)).sum() else np.nan
             for lo, hi in zip(edges[:-1], edges[1:])]
    ax[1].plot(centres, rates, "o-")
    ax[1].axhline(0.8, ls="--", c="grey", label="80% reliability")
    ax[1].set_xlabel("true |coefficient|")
    ax[1].set_ylabel("recovery rate")
    ax[1].set_ylim(-0.05, 1.05)
    ax[1].set_title("Identifiability floor")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    out = args.out or (plots / "edge_identifiability.png")
    fig.savefig(out, dpi=130)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
