#!/usr/bin/env python
"""
Recompute the training standardisation statistics for runs that finished before
train_one.py started saving them.

The statistics are a deterministic function of the dataset, the configuration and
the parameter-disjoint split -- none of which depend on training -- so they can be
recovered exactly without retraining.  Only the configurations actually needed
for the Calibrate-Emulate-Sample comparison are worth backfilling, since each
costs one pass over the conditioning; --features selects them.
"""
import argparse, json, os, time
import numpy as np

import data_io
from manifest import runs



def _require_dir(path, name):
    """Fail loudly on a missing directory rather than quietly finding nothing.

    These scripts default RUN_DIR and DATA_DIR to relative paths, so running one
    without sourcing config.sh points them at a directory that does not exist.
    Every lookup then misses and the script reports, truthfully but uselessly,
    that there is nothing to do -- which is indistinguishable from success.
    """
    import os as _os
    import sys as _sys
    if not _os.path.isdir(path):
        _sys.exit(f"{name} does not exist: {path}\n"
                  f"Did you forget:  source ./config.sh")
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR", "./runs"))
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "."))
    p.add_argument("--features", nargs="+", default=["ces"],
                   help="only backfill these feature types (default: ces)")
    p.add_argument("--pairings", action="store_true",
                   help="backfill exactly the configurations ces_pair.py compares "
                        "against, whatever their feature type")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    _require_dir(a.run_dir, "RUN_DIR")
    _require_dir(a.data_dir, "DATA_DIR")

    # One data pass serves every seed of a configuration, so group first.
    needed = None
    if a.pairings:
        from ces_pair import COMPARISONS
        needed = {(ds, v, f, T, dt) for (ds, _, _), lst in COMPARISONS.items()
                  for (_, v, f, T, dt) in lst}
    todo = {}
    for r in runs():
        key = (r["dataset"], r["variables"], r["features"], r["T"], r["dt"])
        if needed is not None:
            if key not in needed or r["noise"]:
                continue
        elif r["features"] not in a.features:
            continue
        if not os.path.exists(f"{a.run_dir}/{r['tag']}.json"):
            continue
        if os.path.exists(f"{a.run_dir}/{r['tag']}_standardisation.npz"):
            continue
        key = (r["dataset"], r["variables"], r["features"], r["T"], r["dt"])
        todo.setdefault(key, []).append(r["tag"])

    print(f"{len(todo)} configurations to backfill, "
          f"{sum(len(v) for v in todo.values())} runs")
    for k, tags in sorted(todo.items()):
        print(f"  {k}  -> {len(tags)} seed(s)")
    if a.dry_run or not todo:
        return

    for (dset, var, feat, T, dt), tags in sorted(todo.items()):
        root = f"{a.data_dir}/{dset}"
        theta, tindex, _ = data_io.theta_targets(root)
        tr_ids, _, _ = data_io.split_by_theta(len(theta))
        is_tr = np.isin(tindex, list(tr_ids))
        t0 = time.time()
        cond = data_io.load_conditioning(root, "L63" if dset.startswith("l63")
                                         else "L96", var, T, dt, feat)
        mu = cond[is_tr].mean(axis=(0, 1), keepdims=True)
        sd = cond[is_tr].std(axis=(0, 1), keepdims=True) + 1e-8
        for tag in tags:
            np.savez(f"{a.run_dir}/{tag}_standardisation.npz", mu=mu, sd=sd)
        print(f"  {dset}/{var}/{feat} T={T} dt={dt}: {len(tags)} written "
              f"({time.time()-t0:.0f}s)", flush=True)
    print("done")


if __name__ == "__main__":
    main()
