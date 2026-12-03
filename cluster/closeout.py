#!/usr/bin/env python
"""
Closeout tools for the review round.  Everything here reads files the pipeline
already writes; nothing trains.

  pending     array indices of manifest runs with no result JSON yet, printed
              as qsub -J ranges, so only new work is submitted
  direction   least-constrained direction of the X-only posterior in
              (log h, log c, log b), from the saved draws: (0,1,1) means the
              data pin down hc/b, (0,2,1) means hc/b^2
  coverage    90% coverage of every flow over its full held-out split, written
              into each run's JSON as `coverage90` and printed
  traintime   training and inference time per configuration from the JSONs,
              and the total CPU time of the programme

Usage (on Derecho, after `source ./config.sh`):
    python closeout.py pending
    python closeout.py direction
    python closeout.py coverage            # add --dry-run to only print
    python closeout.py traintime
"""
import argparse, json, os, sys
import numpy as np
from manifest import runs
from rescore import prior_bounds

SUMMARY = ("mean", "moments", "ces", "hybrid", "chunked")


def _require_dir(path, name):
    if not os.path.isdir(path):
        sys.exit(f"{name} does not exist: {path}\nDid you forget:  source ./config.sh")


def _done(run_dir, r):
    return os.path.exists(f"{run_dir}/{r['tag']}.json")


def best_tag(run_dir, **sel):
    cands = []
    for r in runs():
        if all(r.get(k) == v for k, v in sel.items()) and _done(run_dir, r):
            cands.append((json.load(open(f"{run_dir}/{r['tag']}.json"))["val_nll"], r["tag"]))
    return sorted(cands)[0][1] if cands else None


def _in_support(S, lo, hi):
    return np.all((S >= lo) & (S <= hi), axis=2)


# ---------------------------------------------------------------- pending
def cmd_pending(a):
    R = runs()
    idx = [r["idx"] for r in R if not _done(a.run_dir, r)]
    print(f"{len(idx)} of {len(R)} runs have no result JSON")
    if not idx:
        return
    ranges, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i != prev + 1:
            ranges.append((start, prev)); start = i
        prev = i
    ranges.append((start, prev))
    for s, e in ranges:
        print(f"  qsub -J {s}-{e} jobs/train_full.pbs")
    print("(an array element whose JSON already exists returns at once, so a wide"
          " range is safe, only slower to schedule)")


# ---------------------------------------------------------------- direction
def _direction(S, ok, cols=(1, 2, 3)):
    """Per-row LARGEST-variance eigenvector of the log-parameter covariance, the
    direction the data leave free, sign-aligned and averaged over rows; and the
    same from the pooled covariance.  If hc/b is identified, moving c and b
    together leaves it unchanged, so the free direction is (0,1,1); if hc/b^2 is
    identified, the free direction is (0,2,1)."""
    n = S.shape[0]
    vecs, pooled = [], np.zeros((3, 3))
    for i in range(n):
        s = S[i][ok[i]][:, cols]
        if len(s) < 50:
            continue
        L = np.log(s)
        C = np.cov(L.T)
        w, V = np.linalg.eigh(C)
        v = V[:, -1]            # largest eigenvalue: the free direction
        if v[1] < 0:            # orient so the log c component is positive
            v = -v
        vecs.append(v); pooled += C
    vecs = np.array(vecs)
    mean = vecs.mean(0); mean /= np.linalg.norm(mean)
    w, V = np.linalg.eigh(pooled / len(vecs))
    vp = V[:, -1]; vp = vp if vp[1] >= 0 else -vp
    return mean, vp, vecs


def _prior_logcov(root, n=400_000, seed=0):
    """Covariance of (log h, log c, log b) under the truncated prior, by sampling."""
    import data_io
    spec = data_io.load_manifest(root)["prior"]
    rng = np.random.default_rng(seed)
    cols = []
    for nm in ("h", "c", "b"):
        q = spec[nm]
        mu = q.get("mu", q.get("mean")); sd = q.get("sd", q.get("std"))
        z = rng.normal(mu, sd, 6 * n); z = z[(z >= q["lo"]) & (z <= q["hi"])][:n]
        cols.append(np.log(z))
    return np.cov(np.stack(cols))


def _relative(S, ok, Sp, cols=(1, 2, 3)):
    """Posterior-to-prior variance ratios along named directions, and the
    generalized eigenvectors of the pooled posterior covariance relative to
    the prior covariance.  A ratio near 1 means the data left that direction at
    its prior width; the smallest ratio is the best-identified combination."""
    dirs = {"log(hc/b)   (1,1,-1)": np.array([1, 1, -1.]),
            "log(hc/b^2) (1,1,-2)": np.array([1, 1, -2.]),
            "log h       (1,0,0)":  np.array([1, 0, 0.]),
            "log c       (0,1,0)":  np.array([0, 1, 0.]),
            "log b       (0,0,1)":  np.array([0, 0, 1.]),
            "log(c b)    (0,1,1)":  np.array([0, 1, 1.]),
            "log(c b^2)  (0,1,2)":  np.array([0, 1, 2.])}
    pooled = np.zeros((3, 3)); per = {k: [] for k in dirs}; n_used = 0
    for i in range(S.shape[0]):
        s = S[i][ok[i]][:, cols]
        if len(s) < 50:
            continue
        C = np.cov(np.log(s).T); pooled += C; n_used += 1
        for k, v in dirs.items():
            per[k].append((v @ C @ v) / (v @ Sp @ v))
    pooled /= max(n_used, 1)
    # generalized eigenproblem  C v = lambda Sp v  via whitening
    L = np.linalg.cholesky(Sp); Li = np.linalg.inv(L)
    w, V = np.linalg.eigh(Li @ pooled @ Li.T)
    vecs = Li.T @ V                      # back to log-parameter coordinates
    vecs /= np.linalg.norm(vecs, axis=0)
    return {k: (np.median(v), np.percentile(v, 25), np.percentile(v, 75)) for k, v in per.items()}, w, vecs, n_used


def cmd_direction(a):
    lo, hi = prior_bounds(f"{a.data_dir}/l96_100mtu")
    Sp = _prior_logcov(f"{a.data_dir}/l96_100mtu")
    print("prior sd of (log h, log c, log b):", np.round(np.sqrt(np.diag(Sp)), 3))
    refs = {"hc/b  (0,1,1)": np.array([0, 1, 1]) / np.sqrt(2),
            "hc/b^2 (0,2,1)": np.array([0, 2, 1]) / np.sqrt(5),
            "h alone (1,0,0)": np.array([1, 0, 0.])}
    for label, sel in [("X trajectory, 2 MTU", dict(dataset="l96_100mtu", variables="X", features="temporal", T=200, dt=1, noise=0.0)),
                       ("X trajectory, 100 MTU", dict(dataset="l96_100mtu", variables="X", features="temporal", T=10000, dt=20, noise=0.0)),
                       ("(X,Ybar) statistics, 100 MTU", dict(dataset="l96_100mtu", variables="XY", features="ces", T=10000, dt=20, noise=0.0)),
                       ("(X,Ybar) trajectory, 2 MTU", dict(dataset="l96_100mtu", variables="XU", features="temporal", T=200, dt=1, noise=0.0))]:
        tag = best_tag(a.run_dir, **sel)
        if tag is None:
            print(f"{label}: no completed run"); continue
        d = np.load(f"{a.run_dir}/{tag}_samples.npz")
        S = d["samples"].astype(np.float64)
        ok = _in_support(S, lo, hi)
        mean, pooled, vecs = _direction(S, ok)
        print(f"\n=== {label}   ({tag}) ===")
        print(f"  least-constrained (largest-variance) direction in (log h, log c, log b)")
        print(f"    mean over {len(vecs)} rows : {np.round(mean, 3)}   c:b ratio {mean[1]/mean[2]:.2f}")
        print(f"    pooled covariance        : {np.round(pooled, 3)}   c:b ratio {pooled[1]/pooled[2]:.2f}")
        for nm, ref in refs.items():
            print(f"    cos to {nm:<16}: {abs(mean @ ref):.3f}")
        # spread of the per-row c:b ratio, so the reader can see how stable it is
        rat = vecs[:, 1] / np.where(np.abs(vecs[:, 2]) < 1e-6, np.nan, vecs[:, 2])
        print(f"    per-row c:b ratio, median {np.nanmedian(rat):.2f}, "
              f"IQR {np.nanpercentile(rat, 25):.2f} to {np.nanpercentile(rat, 75):.2f}")
        ratios, w, gv, n_used = _relative(S, ok, Sp)
        print(f"  relative to the prior ({n_used} rows): posterior/prior variance ratio along")
        for k, (m, q1, q3) in ratios.items():
            print(f"    {k:<24} median {m:.3f}   IQR {q1:.3f} to {q3:.3f}")
        print(f"  generalized eigen-directions (log h, log c, log b), ratio:")
        for j in range(3):
            v = gv[:, j]; v = v if v[1] >= 0 else -v
            print(f"    ratio {w[j]:.3f}  direction {np.round(v, 3)}")
    print("\nReading: in raw log coordinates the free direction is dominated by the"
          " parameters with the widest priors.  Use the prior-relative block: the"
          " combination with the SMALLEST posterior/prior variance ratio is the one"
          " the data identify, and the generalized eigen-direction with ratio near 1"
          " is the one they leave free.")


# ---------------------------------------------------------------- coverage
def cmd_coverage(a):
    bounds, rows = {}, []
    for r in runs():
        js, sm = f"{a.run_dir}/{r['tag']}.json", f"{a.run_dir}/{r['tag']}_samples.npz"
        if not (os.path.exists(js) and os.path.exists(sm)):
            continue
        rec = json.load(open(js))
        if "coverage90" in rec and not a.force:
            rows.append((r, rec["coverage90"])); continue
        if r["dataset"] not in bounds:
            bounds[r["dataset"]] = prior_bounds(f"{a.data_dir}/{r['dataset']}")
        lo, hi = bounds[r["dataset"]]
        d = np.load(sm)
        S = d["samples"].astype(np.float64); truths = d["truths"].astype(np.float64)
        ok = _in_support(S, lo, hi)
        # Rows with fewer than min_keep draws inside the box fall back to the
        # unrestricted draws, as rescore.py does, rather than dropping out as
        # NaN; they are counted and reported.
        thin = ok.sum(1) < a.min_keep
        ok[thin] = True
        Sm = np.where(ok[:, :, None], S, np.nan)
        q05 = np.nanpercentile(Sm, 5, axis=1); q95 = np.nanpercentile(Sm, 95, axis=1)
        inside = ((truths >= q05) & (truths <= q95)).mean(0)
        cov = [float(v) for v in inside]
        if thin.any():
            rec["coverage90_n_unrestricted_rows"] = int(thin.sum())
        rows.append((r, cov))
        if thin.any():
            print(f"  note: {r['tag']}: {int(thin.sum())} of {len(S)} rows had fewer than "
                  f"{a.min_keep} in-support draws and used all draws", flush=True)
        if not a.dry_run:
            rec["coverage90"] = cov
            json.dump(rec, open(js, "w"), indent=2)
    # print grouped by configuration, mean over seeds
    groups = {}
    for r, cov in rows:
        k = (r["dataset"], r["variables"], r["features"], r["T"], r["dt"], r["noise"], r.get("noise_on_samples", False))
        groups.setdefault(k, []).append(cov)
    print(f"{'configuration':<58}{'coverage of the 90% interval, mean over seeds'}")
    for k in sorted(groups):
        c = np.mean(groups[k], 0)
        lab = f"{k[0]} {k[1]}/{k[2]} T={k[3]} dt={k[4]}" + (f" noise={k[5]:g}" if k[5] else "") + (" ns" if k[6] else "")
        print(f"  {lab:<56}{np.array2string(c, precision=3)}")
    if a.dry_run:
        print("\n(dry run: nothing written)")
    else:
        print("\ncoverage90 written into each run's JSON")


# ---------------------------------------------------------------- traintime
def cmd_traintime(a):
    groups, total = {}, 0.0
    for r in runs():
        js = f"{a.run_dir}/{r['tag']}.json"
        if not os.path.exists(js):
            continue
        rec = json.load(open(js))
        k = (r["dataset"], r["variables"], r["features"], r["T"], r["dt"], r["noise"], r.get("noise_on_samples", False))
        groups.setdefault(k, []).append((rec.get("train_time_min", np.nan),
                                         rec.get("inference_time_per_obs_s", np.nan)))
        total += rec.get("train_time_min", 0.0)
    print(f"{'configuration':<58}{'train min (mean over seeds)':>28}{'infer s/obs':>14}")
    for k in sorted(groups):
        t = np.array(groups[k])
        lab = f"{k[0]} {k[1]}/{k[2]} T={k[3]} dt={k[4]}" + (f" noise={k[5]:g}" if k[5] else "") + (" ns" if k[6] else "")
        print(f"  {lab:<56}{np.nanmean(t[:, 0]):>28.1f}{np.nanmean(t[:, 1]):>14.4f}")
    print(f"\ntotal training time over all completed runs: {total/60:.1f} hours "
          f"(4 CPU threads each, so about {4*total/60:.0f} core-hours)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["pending", "direction", "coverage", "traintime"])
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR", "./runs"))
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "."))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="coverage: recompute even if present")
    p.add_argument("--min-keep", type=int, default=50,
                   help="coverage: rows with fewer in-support draws use all draws")
    a = p.parse_args()
    _require_dir(a.run_dir, "RUN_DIR")
    if a.what != "pending":
        _require_dir(a.data_dir, "DATA_DIR")
    {"pending": cmd_pending, "direction": cmd_direction,
     "coverage": cmd_coverage, "traintime": cmd_traintime}[a.what](a)


if __name__ == "__main__":
    main()
