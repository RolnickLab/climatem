"""Score a long particle-filter rollout as CLIMATE, not as a forecast.

`scripts/rollout_bf.py` writes one file per rolled-out timestep and nothing scores them. This
script does the scoring.

The whole point is that we never compare step 500 of the rollout to step 500 of the truth. A
long-horizon emulator is judged on whether 1200 emulated steps have the same *statistics* as
1200 real ones: the same spread, the same timescales, the same spatial structure, the same
distribution. Point-by-point agreement is neither expected nor wanted.

Every number is reported against a YARDSTICK: the same statistic computed on two halves of the
ground-truth record. That tells us how much each number wanders from sampling alone, so we know
which mismatches are real. Without it a 10% variance gap is uninterpretable.

Usage
-----
    python scripts/evaluate_rollout.py --run <results/TIMESTAMP__...>  [--dataset <SAVAR_DATA/...>]

`--run` defaults to the newest run directory that contains a rollout. `--dataset` is auto-
detected from the run's params.json where that is unambiguous, and the choice is always printed
so a wrong guess is visible rather than silent.

Note on rainfall: the rollout carries only the decoder variables (SLP, Temp). Precipitation is a
separate head driven by the SLP latents and is not in the saved trajectories, so it is not scored
here.

Note on what is and is not independent evidence: under `score: "log_bayesian"` the particle
filter weights each particle by its latent log-probability PLUS how well its SPATIAL spectrum
matches the training data (bayesian_filter.py, `new_weights = logscore_samples_fromzs +
scores_spatial_spectra`). So the spatial statistics below are partly what the rollout was steered
toward. The TIMESCALE statistics are not steered by anything — the filter matches a per-step
spatial pattern and says nothing about evolution through time, and `spectral_coeff` /
`temporal_spectral_coeff` are 0 in training. That makes timescales the sharpest independent test.

Note on real data: this script is wired to SAVAR (`savar.npy` / `temp.npy`, flat square grid).
The metrics themselves are grid-agnostic and the CMIP6/ERA5 path is single-variable, so
generalising means reading variable names from `data_params.out_var_ids` and loading truth
through the datamodule instead of raw .npy. Two caveats for real data: pixels are averaged
unweighted, which is fine on the near-equal-area icosahedral grid but wrong on a raw lat-lon one;
and SAVAR as currently configured is UNFORCED and non-seasonal, so nothing here tests the forced
response to a scenario, which is the thing real emulation is actually for.
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # headless: this must precede the pyplot import
import matplotlib.pyplot as plt  # noqa: E402

VAR_NAMES = ("SLP", "Temp")
TRUTH_FILES = ("savar.npy", "temp.npy")


# ----------------------------------------------------------------------------------------------
# statistics — each with a self-test, because silent axis/lag mistakes have bitten this repo
# repeatedly and every conclusion below rests on these three routines being right.
# ----------------------------------------------------------------------------------------------
def acf(series, max_lag):
    """Autocorrelation of a (time, ...) array at lags 1..max_lag, averaged over trailing axes."""
    a = series - series.mean(axis=0, keepdims=True)
    denom = (a * a).sum(axis=0)
    out = np.zeros(max_lag)
    for lag in range(1, max_lag + 1):
        num = (a[lag:] * a[:-lag]).sum(axis=0)
        out[lag - 1] = np.mean(num / (denom + 1e-30))
    return out


def efolding_time(ac):
    """Lag at which the autocorrelation drops below 1/e, linearly interpolated.

    `ac` holds lags 1..n; lag 0 is 1.0 by definition and is prepended so that fields which
    decorrelate in under one step still get a meaningful sub-1 number instead of all collapsing
    onto the same placeholder. SLP here has lag-1 autocorrelation ~0.35, i.e. already below 1/e,
    so without this the statistic could not tell any two configurations apart.
    """
    thresh = 1.0 / np.e
    full = np.concatenate([[1.0], ac])  # index == lag
    below = np.where(full < thresh)[0]
    if len(below) == 0:
        return float(len(ac))  # never decorrelates within the window
    i = below[0]
    lo, hi = full[i - 1], full[i]
    return float((i - 1) + (lo - thresh) / (lo - hi + 1e-30))


def power_spectrum(series, n_keep=None):
    """Mean temporal power spectrum over the trailing axes of a (time, ...) array."""
    a = series - series.mean(axis=0, keepdims=True)
    f = np.fft.rfft(a, axis=0)
    p = (np.abs(f) ** 2).reshape(f.shape[0], -1).mean(axis=1)
    return p[1:n_keep] if n_keep else p[1:]


def spatial_spectrum(fields):
    """Mean spatial amplitude spectrum of a (samples, d_x) array.

    Deliberately identical to what the particle filter itself scores particles on
    (`logscore_the_samples_for_spatial_spectra_bayesian`): a 1-D rFFT along the FLATTENED spatial
    axis, magnitude, averaged over samples. Keeping the definition the same is what makes the
    number here comparable to the filter's own weighting and to whatever gets reported on real
    CMIP6 runs, where this is the project's established yardstick.

    Because the filter STEERS particles toward this statistic, agreement here is not independent
    evidence — see the note printed alongside it.
    """
    return np.abs(np.fft.rfft(fields, axis=-1)).mean(axis=0)


def _self_test():
    """An AR(1) with a known coefficient must come back out of every routine above."""
    rng = np.random.default_rng(0)
    rho, n = 0.8, 200000
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + rng.normal()
    a = acf(x[:, None], 5)
    expected = rho ** np.arange(1, 6)
    assert np.allclose(a, expected, atol=0.02), f"acf self-test FAILED: {a} vs {expected}"
    # e-folding time of an AR(1) is -1/ln(rho)
    tau_expected = -1.0 / np.log(rho)
    tau_measured = efolding_time(acf(x[:, None], 60))
    assert abs(tau_measured - tau_expected) < 0.6, f"efold self-test FAILED: {tau_measured} vs {tau_expected}"
    print(
        f"[self-test] AR(1) rho=0.8: acf(1..5)={np.round(a, 3)}  "
        f"e-folding {tau_measured:.2f} (exact {tau_expected:.2f})  OK"
    )


# ----------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------
def find_rollout_dir(run):
    """Newest rollout subdirectory holding trajectory files."""
    cands = [
        d
        for d in sorted((run / "rollouts").glob("*"))
        if d.is_dir() and list(d.glob("trajectory_iteration_*.npy"))
    ]
    if not cands:
        raise SystemExit(
            f"No rollout found under {run / 'rollouts'}.\n"
            f"Run it first:  python scripts/rollout_bf.py --config-path <same config as training>"
        )
    return cands[-1]


def load_rollout(rdir):
    """Stack trajectory_iteration_{t}.npy into (T, particles, chains, d, d_x)."""
    files = sorted(
        rdir.glob("trajectory_iteration_*.npy"),
        key=lambda p: int(re.findall(r"_(\d+)\.npy", p.name)[0]),
    )
    steps = [int(re.findall(r"_(\d+)\.npy", f.name)[0]) for f in files]
    if steps != list(range(len(steps))):
        missing = sorted(set(range(max(steps) + 1)) - set(steps))
        tail = "..." if len(missing) > 10 else ""
        print(f"  ! rollout is incomplete: {len(steps)} files, missing steps {missing[:10]}{tail}")
    return np.stack([np.load(f) for f in files], axis=0).astype(np.float64), files[0].parent


def load_truth(ds):
    """Ground-truth fields, normalised exactly as the datamodule does: one global z-score per variable."""
    out = []
    for name in TRUTH_FILES:
        a = np.load(ds / name)
        a = a.reshape(a.shape[0], -1)
        if a.shape[0] < a.shape[1]:
            a = a.T
        out.append((a - a.mean()) / a.std())
    return out


def autodetect_dataset(run, data_root):
    """Pick the dataset this run trained on, and SAY which one and why.

    Candidates are filtered on the generation parameters both files record, then broken by which
    savar.npy was last read before the run started — the training job opens it at startup. The
    choice and the runners-up are printed so a wrong guess is visible instead of silent.
    """
    sp = json.load(open(run / "params.json")).get("savar_params", {})
    if not sp:
        raise SystemExit(f"{run/'params.json'} has no savar_params block (run predates that fix) — pass --dataset.")
    run_start = None
    m = re.match(r"(\d{8}-\d{6})__", run.name)
    if m:
        import datetime

        run_start = datetime.datetime.strptime(m.group(1), "%Y%m%d-%H%M%S").timestamp()

    keys = ("noise_val", "is_forced", "linearity", "seasonality", "f_1", "f_2", "f_time_1", "f_time_2", "ramp_type")
    cands = []
    for d in sorted(data_root.glob("*/")):
        pj = d / "parameters.json"
        if not pj.exists() or not (d / "savar.npy").exists():
            continue
        p = json.load(open(pj))
        if p.get("T") != sp.get("time_len") or p.get("N") != sp.get("n_per_col", 2) ** 2:
            continue
        if any(k in p and k in sp and p[k] != sp[k] for k in keys):
            continue
        cands.append((d, (d / "savar.npy").stat().st_atime))
    if not cands:
        raise SystemExit(f"No dataset in {data_root} matches this run's savar_params — pass --dataset explicitly.")
    if run_start is not None:
        # the training job reads savar.npy at startup, so the right dataset was touched at ~run_start
        cands.sort(key=lambda c: abs(c[1] - run_start))
    pick = cands[0][0]
    print(f"  dataset (auto): {pick.name}")
    for d, at in cands[1:4]:
        print(f"     also matched: {d.name}  (savar.npy last read {at - (run_start or at):+.0f}s from run start)")
    if len(cands) > 1:
        print("     -> if that is the wrong one, pass --dataset")
    return pick


# ----------------------------------------------------------------------------------------------
# the four questions
# ----------------------------------------------------------------------------------------------
def report(run, ds, out_png):
    _self_test()
    rdir = find_rollout_dir(run)
    print(f"\nrollout : {rdir.relative_to(run)}")
    traj, _ = load_rollout(rdir)
    T, P, B, d, d_x = traj.shape
    print(f"  {T} steps x {P} particles x {B} starting points x {d} variables x {d_x} pixels")
    truth = load_truth(ds)
    print(f"  truth   : {truth[0].shape[0]} steps")

    fig, axes = plt.subplots(d, 4, figsize=(22, 4.6 * d), squeeze=False)
    lines = []

    for v in range(d):
        name = VAR_NAMES[v] if v < len(VAR_NAMES) else f"var{v}"
        R = traj[:, :, :, v, :]  # (T, P, B, d_x)
        Y = truth[v]  # (T_truth, d_x)
        # paths: particle+chain pairs are continuous trajectories when sample_trajectories=True,
        # which is what makes any timescale statistic below meaningful at all.
        paths = R.reshape(T, P * B, d_x)
        half = len(Y) // 2
        Y1, Y2 = Y[:half], Y[half:]

        lines.append(f"\n{'='*94}\n{name}\n{'='*94}")

        # -- 1. does it stay alive -----------------------------------------------------------
        var_t = R.reshape(T, -1, d_x).var(axis=(1, 2))  # spread across ensemble at each step
        v_truth = Y.var()
        seg = max(1, T // 10)
        early, late = var_t[:seg].mean(), var_t[-seg:].mean()
        drift = late / (early + 1e-30)
        verdict = "stable" if 0.7 < drift < 1.4 else ("COLLAPSING" if drift < 0.7 else "GROWING")
        lines.append(f"1. stability      first10%={early:.4f}  last10%={late:.4f}  ratio={drift:5.2f}  -> {verdict}")

        # -- 2. is the spread right ----------------------------------------------------------
        v_roll = R.var()
        yard = Y1.var() / Y2.var()
        lines.append(
            f"2. spread         rollout/truth variance = {v_roll / v_truth:5.2f}"
            f"      (yardstick: truth half A / half B = {yard:.2f})"
        )
        pp = R.reshape(-1, d_x).var(0) / (Y.var(0) + 1e-30)
        lines.append(
            f"                  per-pixel ratio  p10={np.percentile(pp, 10):.2f} "
            f"median={np.median(pp):.2f} p90={np.percentile(pp, 90):.2f}"
        )

        # -- 3. are the timescales right -----------------------------------------------------
        max_lag = min(100, T // 4)
        stride = max(1, P * B // 16)
        ac_r = np.mean([acf(paths[:, i, :], max_lag) for i in range(0, P * B, stride)], axis=0)
        ac_t = acf(Y, max_lag)
        ac_1, ac_2 = acf(Y1, max_lag), acf(Y2, max_lag)
        lines.append(
            f"3. timescales     e-folding  rollout={efolding_time(ac_r):5.2f} steps"
            f"   truth={efolding_time(ac_t):5.2f}   "
            f"(yardstick halves: {efolding_time(ac_1):.2f} / {efolding_time(ac_2):.2f})"
        )
        lines.append(f"                  lag-1 autocorr  rollout={ac_r[0]:+.3f}  truth={ac_t[0]:+.3f}")

        # -- 4. is the spatial structure right ------------------------------------------------
        def covcorr(A, Bm):
            iu = np.triu_indices(d_x, 1)
            ca, cb = np.cov(A.T)[iu], np.cov(Bm.T)[iu]
            return np.corrcoef(ca, cb)[0, 1]

        flat = R.reshape(-1, d_x)
        sub = flat[:: max(1, len(flat) // 4000)]
        c_model = covcorr(sub, Y)
        c_yard = covcorr(Y1, Y2)
        lines.append(
            f"4. spatial cov    rollout vs truth = {c_model:+.3f}      "
            f"(yardstick: truth halves = {c_yard:+.3f})"
        )

        # leading patterns: how much of the variance sits in the same directions
        _, sv_t, vt_t = np.linalg.svd(Y - Y.mean(0), full_matrices=False)
        _, sv_r, vt_r = np.linalg.svd(sub - sub.mean(0), full_matrices=False)
        k = 4
        ev_t = (sv_t[:k] ** 2) / (sv_t**2).sum()
        ev_r = (sv_r[:k] ** 2) / (sv_r**2).sum()
        overlap = np.abs(vt_r[:k] @ vt_t[:k].T)
        lines.append(f"   leading-pattern variance share  truth={np.round(ev_t, 3)}  rollout={np.round(ev_r, 3)}")
        lines.append(f"   best match of each truth pattern in the rollout: {np.round(overlap.max(0),3)}")

        # -- 4b. spatial spectrum, the SAME statistic the particle filter weights on -----------
        ss_r, ss_t = spatial_spectrum(sub), spatial_spectrum(Y)
        ss_1, ss_2 = spatial_spectrum(Y1), spatial_spectrum(Y2)
        rel = np.abs(ss_r - ss_t).sum() / (ss_t.sum() + 1e-30)
        rel_y = np.abs(ss_1 - ss_2).sum() / (ss_t.sum() + 1e-30)
        lines.append(
            f"   spatial spectrum  mean |error| = {rel:6.1%} of truth      "
            f"(yardstick: truth halves = {rel_y:.1%})"
        )
        lines.append("                     ^ the particle filter WEIGHTS on this, so it is not an independent check")

        # -- 5. distribution -------------------------------------------------------------------
        qs = (1, 5, 25, 50, 75, 95, 99)
        qr, qt = np.percentile(flat, qs), np.percentile(Y, qs)
        lines.append("5. distribution   pct :  " + "  ".join(f"{q:>3}%" for q in qs))
        lines.append("                  roll:  " + "  ".join(f"{x:+.2f}" for x in qr))
        lines.append("                  true:  " + "  ".join(f"{x:+.2f}" for x in qt))

        # ---- panels ----
        ax = axes[v][0]
        ax.plot(var_t, lw=0.8, label="rollout ensemble variance")
        ax.axhline(v_truth, color="k", ls="--", lw=1, label="truth variance")
        ax.set_title(f"{name} — does it stay alive?")
        ax.set_xlabel("rollout step")
        ax.legend(fontsize=8)

        ax = axes[v][1]
        ax.plot(range(1, max_lag + 1), ac_t, "k-", label="truth")
        ax.fill_between(
            range(1, max_lag + 1),
            np.minimum(ac_1, ac_2),
            np.maximum(ac_1, ac_2),
            color="k",
            alpha=0.15,
            label="truth halves",
        )
        ax.plot(range(1, max_lag + 1), ac_r, "C0-", label="rollout")
        ax.axhline(1 / np.e, color="grey", ls=":", lw=1)
        ax.set_title(f"{name} — timescales")
        ax.set_xlabel("lag (steps)")
        ax.set_ylabel("autocorrelation")
        ax.legend(fontsize=8)

        ax = axes[v][2]
        n_keep = min(400, T // 2)
        pr = power_spectrum(paths[:, :: max(1, P * B // 32), :], n_keep)
        pt = power_spectrum(Y, n_keep)
        ax.loglog(pt / pt.sum(), "k-", lw=1, label="truth")
        ax.loglog(pr / pr.sum(), "C0-", lw=1, label="rollout")
        ax.set_title(f"{name} — power spectrum (normalised)")
        ax.set_xlabel("frequency index")
        ax.legend(fontsize=8)

        ax = axes[v][3]
        ax.plot(qt, qr, "o-", color="C0")
        lim = [min(qt.min(), qr.min()), max(qt.max(), qr.max())]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_title(f"{name} — distribution (Q-Q)")
        ax.set_xlabel("truth quantile")
        ax.set_ylabel("rollout quantile")

    txt = "\n".join(lines)
    print(txt)
    fig.suptitle(f"Long-rollout climate check — {run.name[:60]}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_png, dpi=110)
    (out_png.parent / "rollout_evaluation.txt").write_text(txt + "\n")
    print(f"\nwrote {out_png}")
    print(f"wrote {out_png.parent / 'rollout_evaluation.txt'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=None, help="run directory (default: newest one with a rollout)")
    ap.add_argument("--dataset", type=Path, default=None, help="SAVAR dataset directory (default: auto-detect)")
    ap.add_argument(
        "--results-root",
        type=Path,
        default=Path("/hkfs/work/workspace_haic/scratch/qa4548-climatem/results"),
    )
    ap.add_argument(
        "--data-root",
        type=Path,
        default=Path("/hkfs/work/workspace_haic/scratch/qa4548-climatem/SAVAR_DATA_TEST"),
    )
    a = ap.parse_args()

    run = a.run
    if run is None:
        withroll = [d for d in sorted(a.results_root.glob("*/")) if (d / "rollouts").is_dir()]
        if not withroll:
            raise SystemExit(f"No run under {a.results_root} has a rollouts/ directory yet.")
        run = withroll[-1]
    print(f"run     : {run.name}")
    ds = a.dataset or autodetect_dataset(run, a.data_root)
    report(run, ds, run / "rollout_evaluation.png")


if __name__ == "__main__":
    main()
