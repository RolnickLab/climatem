"""Audit a generated SAVAR dataset: does it actually contain what its ground truth claims?

Run this on every dataset before trusting any result computed from it. It answers four questions,
each of which has silently broken something in this project before:

1. Does ``links_coeffs.csv`` describe the data?  Recover the mode-space VAR coefficients from the
   generated grid and compare them to the saved ground truth, link by link.
2. Is the lag convention consistent end to end?  Same check — a lag flip shows up as coefficients
   landing at the wrong lag while the plots still look plausible.
3. Do the true links stand clear of the noise floor?  The largest coefficient at a *non*-link
   position must be smaller than the weakest true link, or graph scoring is meaningless.
4. **Is the forcing actually in the data?**  For forced datasets, correlate every pixel against
   the CO2 and aerosol trajectories. The saved trajectories existing is NOT evidence that the
   forcing reached the dynamics.

Plus, for forced datasets: are the aerosol spatial templates orthogonal, are the aerosol latents
staggered in time, and how collinear are the forcing agents (which is what rung-2 separability
depends on).

Usage
-----
    python scripts/audit_savar_dataset.py <dataset_dir> [<dataset_dir> ...]

Exits non-zero if any hard check fails, so it can gate a generation pipeline.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

# A recovered coefficient may differ from ground truth by this much before we complain. The
# unforced reference dataset measured 0.05 max / 0.018 mean, so 0.10 is loose but not vacuous.
COEF_TOL = 0.10
# Below this, a pixel/mode is deemed not to track the forcing at all.
FORCING_CORR_MIN = 0.30


def fit_var(z, tau, exog=None):
    """Least-squares VAR fit. Returns Phi with shape (tau, target, source); index 0 is lag 1."""
    n_t, k = z.shape
    src = z if exog is None else np.concatenate([z, exog], axis=1)
    m = src.shape[1]
    n = n_t - tau
    # Column block l holds lag (l+1) — the ordering the saved CSV uses.
    x = np.concatenate([src[tau - 1 - k:tau - 1 - k + n] for k in range(tau)], axis=1)
    x = np.concatenate([x, np.ones((n, 1))], axis=1)
    beta, *_ = np.linalg.lstsq(x, z[tau:], rcond=None)
    return beta[:-1].reshape(tau, m, k).transpose(0, 2, 1)


def self_test():
    """A VAR with known coefficients must come back out of fit_var, at the right lags."""
    rng = np.random.default_rng(0)
    k = 3
    true = np.zeros((2, k, k))
    true[0] = np.array([[0.5, 0.2, 0.0], [0.0, 0.4, 0.0], [0.1, 0.0, 0.3]])
    true[1, 2, 1] = 0.25
    z = np.zeros((20000, k))
    for t in range(2, len(z)):
        z[t] = true[0] @ z[t - 1] + true[1] @ z[t - 2] + rng.normal(size=k) * 0.3
    err = np.abs(fit_var(z, 2) - true).max()
    print(f"[self-test] VAR(2) recovery max |error| = {err:.4f}  {'OK' if err < 0.02 else 'FAILED'}")
    if err >= 0.02:
        raise SystemExit("fit_var self-test failed — do not trust anything below")


def load_gt(d):
    gt = {}
    with open(d / "links_coeffs.csv") as fh:
        for row in csv.DictReader(fh):
            gt[(int(row["Component"]), int(row["Link"]), -int(row["Lag"]))] = float(row["Coefficient"])
    return gt


def mode_latents(d, n_climate):
    """Invert the generator's own mixing: it uses z = W @ S, so recover exactly that."""
    s = np.load(d / "savar.npy")
    s = s.reshape(s.shape[0], -1)
    if s.shape[0] < s.shape[1]:  # stored (pixels, time)
        s = s.T
    w = np.load(d / "mode_weights.npy").reshape(n_climate, -1)
    return (w @ s.T).T, w, s


def audit(d):
    print("\n" + "=" * 78)
    print(f"DATASET  {d.name}")
    print("=" * 78)
    params = json.loads((d / "parameters.json").read_text())
    n_climate = params["n_climate_modes"]
    tau = max(abs(lag) for (_, _, lag) in load_gt(d)) if load_gt(d) else 5
    gt = load_gt(d)
    z, _, s = mode_latents(d, n_climate)
    forced = bool(params.get("is_forced")) and (d / "co2_latent_trajectory.npy").exists()
    print(f"  modes={n_climate}  tau_max={tau}  grid={s.shape}  forced={forced}")
    failures = []

    # ---- 1-3: does the saved graph describe the data? ------------------------------------
    phi = fit_var(z, tau)
    # When forcing is on, savar.py calls normalize_transition_with_forcing(), which divides every
    # incoming coefficient of a target by the sum of ALL its incoming |coefficients| (climate AND
    # forcing). links_coeffs.csv stores the values from BEFORE that rescaling, so for a forced
    # dataset the effective coefficient in the data is coef / total. Compare against both.
    total = {j: sum(abs(c) for (t, _, _), c in gt.items() if t == j) for j in range(n_climate)}
    rows, errs_raw, errs_norm = [], [], []
    for (tgt, srci, lag), coef in sorted(gt.items()):
        if srci >= n_climate:
            continue  # forcing links handled separately
        rec = phi[lag - 1, tgt, srci]
        nrm = coef / total[tgt] if total[tgt] > 0 else coef
        errs_raw.append(abs(rec - coef))
        errs_norm.append(abs(rec - nrm))
        rows.append((f"z{tgt} <- z{srci}", lag, coef, nrm, rec))
    print(f"\n  climate links: {len(rows)}")
    print(f"  {'link':>12} {'lag':>4} {'GT raw':>8} {'GT norm':>8} {'recovered':>10}")
    for name, lag, coef, nrm, rec in rows:
        print(f"  {name:>12} {lag:>4} {coef:>8.3f} {nrm:>8.3f} {rec:>10.3f}")
    errs_raw = np.array(errs_raw) if errs_raw else np.array([0.0])
    errs_norm = np.array(errs_norm) if errs_norm else np.array([0.0])
    use_norm = errs_norm.mean() < errs_raw.mean()
    errs = errs_norm if use_norm else errs_raw
    which = "NORMALISED" if use_norm else "RAW"
    print(f"\n  vs raw GT:        max |err| {errs_raw.max():.4f}  mean {errs_raw.mean():.4f}")
    print(f"  vs normalised GT: max |err| {errs_norm.max():.4f}  mean {errs_norm.mean():.4f}")
    print(f"  -> data matches the {which} coefficients   (tolerance {COEF_TOL})")
    if errs.max() > COEF_TOL:
        failures.append(f"climate coefficients match neither raw nor normalised GT (max err {errs.max():.3f})")
    elif use_norm:
        print("  NOTE: links_coeffs.csv stores PRE-normalisation values; divide by the per-target")
        print("        total before using them as ground truth for coefficient magnitudes.")

    mask = np.ones_like(phi, dtype=bool)
    for tgt, srci, lag in gt:
        if srci < n_climate:
            mask[lag - 1, tgt, srci] = False
    spurious = np.abs(phi[mask]).max()
    weakest = min(abs(c) for (_, s_, _), c in gt.items() if s_ < n_climate)
    print(f"  largest coefficient where GT says NO link = {spurious:.4f}   weakest true link = {weakest:.4f}")
    if spurious >= weakest:
        failures.append("noise floor reaches the weakest true link — graph scoring is not meaningful")

    # ---- 4: is the forcing actually in the data? -----------------------------------------
    if forced:
        co2 = np.load(d / "co2_latent_trajectory.npy").ravel()
        co2 = co2[len(co2) - len(z):]
        print(f"\n  FORCING CHECK (CO2 trajectory spans {co2.min():.3f} -> {co2.max():.3f})")
        pix = np.array([np.corrcoef(s[:, p], co2)[0, 1] for p in range(s.shape[1])])
        strong = int((np.abs(pix) > FORCING_CORR_MIN).sum())
        print(f"    corr(pixel, CO2): max |r| = {np.nanmax(np.abs(pix)):.3f}, "
              f"{strong}/{s.shape[1]} pixels above {FORCING_CORR_MIN}")
        mode_r = [np.corrcoef(z[:, j], co2)[0, 1] for j in range(n_climate)]
        print(f"    corr(mode, CO2):  {np.round(mode_r, 3)}")
        if strong == 0:
            failures.append(
                "CO2 forcing is ABSENT from savar.npy despite links_coeffs.csv containing CO2->mode links"
            )
        det_p = d / "savar_deterministic.npy"
        if det_p.exists():
            det = np.load(det_p)
            det = det.reshape(det.shape[0], -1)
            if det.shape[0] < det.shape[1]:
                det = det.T
            if len(det) == len(s):
                dr = np.array([np.corrcoef(det[:, p], co2)[0, 1] for p in range(det.shape[1])])
                print(f"    corr(DETERMINISTIC pixel, CO2): max |r| = {np.nanmax(np.abs(dr)):.3f}")
                if np.nanmax(np.abs(dr)) > 0.9 and strong == 0:
                    failures.append(
                        "INTERNAL CONTRADICTION: forcing is in savar_deterministic.npy but not in savar.npy"
                    )

        # aerosol structure — what rung-2 separability rests on
        tpl_p = d / "aerosol_spatial_templates.npy"
        if tpl_p.exists():
            tpl = np.load(tpl_p).reshape(np.load(tpl_p).shape[0], -1)
            nrm = tpl / (np.linalg.norm(tpl, axis=1, keepdims=True) + 1e-30)
            cos = nrm @ nrm.T
            off = np.abs(cos[~np.eye(len(cos), dtype=bool)])
            print(f"\n    aerosol templates: max off-diagonal |cosine| = {off.max():.4f} "
                  f"(0 = orthogonal)")
            if off.max() > 0.2:
                failures.append(f"aerosol spatial templates are not orthogonal (max cos {off.max():.2f})")
        aer_p = d / "aerosol_latent_trajectory.npy"
        if aer_p.exists():
            aer = np.load(aer_p)
            aer = aer if aer.shape[0] < aer.shape[1] else aer.T
            peaks = [int(np.argmax(a)) for a in aer]
            stag = "(staggered)" if len(set(peaks)) > 1 else "(NOT staggered)"
            print(f"    aerosol latent peak times: {peaks}  {stag}")
            design = np.vstack([co2, aer[:, aer.shape[1] - len(co2):]]).T
            design = (design - design.mean(0)) / (design.std(0) + 1e-30)
            sv = np.linalg.svd(design, compute_uv=False)
            cond = sv.max() / sv.min()
            print(f"    forcing design condition number = {cond:.1f}  "
                  f"({'separable' if cond < 30 else 'COLLINEAR — agents hard to tell apart'})")

    print("\n  " + ("PASS" if not failures else "FAIL"))
    for f in failures:
        print(f"    ! {f}")
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", type=Path)
    args = ap.parse_args()
    self_test()
    bad = 0
    for d in args.datasets:
        if not (d / "links_coeffs.csv").exists():
            print(f"skip {d} (no links_coeffs.csv)")
            continue
        if audit(d):
            bad += 1
    print(f"\n{'=' * 78}\n{bad} of {len(args.datasets)} dataset(s) failed at least one check")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
