#!/usr/bin/env python
"""
Recompute every metric from the saved posterior draws, restricted to the support
of the prior.

A normalizing flow has unbounded support -- a Gaussian base composed with affine
transforms -- while both priors here are truncated.  Draws outside the prior's
limits have zero prior probability and cannot be posterior samples, but a few of
them destroy a posterior mean: in this run set, L63 moments at T=50 reported
R^2 of -5e8, -2e11 and -1.5e13, and the L96 U/temporal_last configuration
reported -16.8 with a spread of 24.7.  Milder versions of the same effect inflate
the seed spread throughout Lorenz-63, where within-mode R^2 divides by a small
within-mode variance and so amplifies any tail contamination.

This is not smoothing.  It holds the estimator to the prior it was trained under,
and it is the same correction already applied in the Lorenz-63 and Lorenz-96
analyses in the manuscript revision -- it simply was not carried into the cluster
pipeline, which scored raw posterior means.

Nothing is retrained: the draws are on disk.  Original results are preserved as
<tag>.json.raw so the effect of the correction can itself be reported.
"""
import argparse, json, os, shutil
import numpy as np

import data_io
from manifest import runs


def _require_dir(path, name):
    if not os.path.isdir(path):
        raise SystemExit(f"{name} does not exist: {path}\n"
                         f"Did you forget:  source ./config.sh")
    return path


def prior_bounds(root):
    """(lo, hi) in the order the parameters are stored."""
    man = data_io.load_manifest(root)
    spec = man["prior"]
    if isinstance(spec, dict) and "F" in spec:                 # L96
        names = ["F", "h", "c", "b"]
        return (np.array([spec[n]["lo"] for n in names]),
                np.array([spec[n]["hi"] for n in names]))
    return np.array(spec["lo"]), np.array(spec["hi"])          # L63 mixture


_THETA, _MODES = {}, {}


def theta_cache(data_dir, dataset):
    """theta.npy and the manifest are reloaded once per dataset, not per run."""
    if dataset not in _THETA:
        _THETA[dataset] = data_io.theta_targets(f"{data_dir}/{dataset}")
    return _THETA[dataset]


def mode_cache(data_dir, dataset, theta, man):
    if dataset not in _MODES:
        _MODES[dataset] = data_io.assign_modes(theta, man.get("prior", {}))
    return _MODES[dataset]


def r2(true, pred):
    ss_res = ((true - pred) ** 2).sum(0)
    ss_tot = ((true - true.mean(0)) ** 2).sum(0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-30)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR", "./runs"))
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "."))
    p.add_argument("--min-keep", type=int, default=50,
                   help="if fewer draws survive, keep the run unrestricted "
                        "and flag it rather than reporting a mean of nothing")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    _require_dir(a.run_dir, "RUN_DIR")
    _require_dir(a.data_dir, "DATA_DIR")

    import time
    bounds, changed, skipped, degenerate = {}, [], 0, []
    R = runs()
    t0 = time.time()
    for n_done, r in enumerate(R, 1):
        if n_done % 20 == 0:
            el = time.time() - t0
            print(f"  {n_done}/{len(R)}  {el/60:.1f} min  "
                  f"eta {el/n_done*(len(R)-n_done)/60:.1f} min", flush=True)
        tag = r["tag"]
        js, sm = f"{a.run_dir}/{tag}.json", f"{a.run_dir}/{tag}_samples.npz"
        if not (os.path.exists(js) and os.path.exists(sm)):
            skipped += 1
            continue
        rec = json.load(open(js))
        if rec.get("support_restricted"):
            continue

        if r["dataset"] not in bounds:
            bounds[r["dataset"]] = prior_bounds(f"{a.data_dir}/{r['dataset']}")
        lo, hi = bounds[r["dataset"]]

        d = np.load(sm)
        S = d["samples"].astype(np.float64)          # (n_obs, n_draws, n_param)
        truths = d["truths"].astype(np.float64)
        ok = np.all((S >= lo) & (S <= hi), axis=2)   # (n_obs, n_draws)
        frac = 1.0 - ok.mean()

        # Vectorised: the obvious per-observation loop is 7650 iterations of
        # boolean indexing per run, and 1.5 million across the set.  np.sum with
        # `where` masks in place and avoids materialising a second copy of the
        # draws, which matters at 155 MB per file.
        cnt = ok.sum(1)
        means = np.sum(S, axis=1, where=ok[:, :, None]) / np.maximum(cnt, 1)[:, None]
        thin_mask = cnt < a.min_keep
        thin = int(thin_mask.sum())
        if thin:
            means[thin_mask] = S[thin_mask].mean(1)
            degenerate.append((tag, thin, len(S)))

        new_r2 = r2(truths, means)
        theta, tindex, man = theta_cache(a.data_dir, r["dataset"])
        labels = mode_cache(a.data_dir, r["dataset"], theta, man)
        idx = d["theta_index"] if "theta_index" in d.files else None
        if idx is not None:
            new_w, _ = data_io.r2_within_mode(truths, means, labels[idx])
        else:
            new_w = new_r2

        old = np.array(rec["r2"])
        changed.append((tag, float(np.abs(old - new_r2).max()), frac))
        if a.dry_run:
            continue

        if not os.path.exists(js + ".raw"):
            shutil.copy(js, js + ".raw")
        rec.update(r2=[float(v) for v in new_r2],
                   r2_within_mode=[float(v) for v in new_w],
                   r2_raw_unrestricted=[float(v) for v in old],
                   frac_draws_outside_prior=float(frac),
                   n_obs_too_thin=thin,
                   support_restricted=True)
        json.dump(rec, open(js, "w"), indent=2)

    changed.sort(key=lambda t: -t[1])
    print(f"{len(changed)} runs rescored, {skipped} without saved draws\n")
    print(f"{'run':<52}{'max |dR2|':>11}{'outside':>9}")
    for tag, dmax, frac in changed[:20]:
        print(f"  {tag:<50}{dmax:>11.3f}{frac:>8.1%}")
    if len(changed) > 20:
        print(f"  ... {len(changed)-20} more, all smaller")
    if degenerate:
        print(f"\n{len(degenerate)} runs had observations with too few surviving "
              f"draws; those were left unrestricted:")
        for tag, thin, n in degenerate[:10]:
            print(f"  {tag}: {thin}/{n} observations")
    if a.dry_run:
        print("\n(dry run: nothing written)")
    else:
        print(f"\noriginals preserved as <tag>.json.raw")
        print("now rerun:  ./submit_all.sh report")


if __name__ == "__main__":
    main()
