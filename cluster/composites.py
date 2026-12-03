#!/usr/bin/env python
"""
Score the Lorenz-96 composite parameters hc/b and c*b from the saved draws.

The slow equation feels the fast variables only through hc/b, so an observer
of X alone can at best identify that combination, and a flow that scores
poorly on c and b individually may still be recovering the composite.  The
submitted manuscript reported both composites for that reason; this restores
them for the regenerated runs.

The posterior mean of a composite is the mean of the composite over draws,
not the composite of the parameter means, and only draws inside the prior box
are used, as in rescore.py.  Results are written into each run's json under
"r2_composites"; report.py prints them.

Usage:
    python composites.py --run-dir $RUN_DIR --data-dir $DATA_DIR
"""
import argparse, json, os, sys
import numpy as np

import data_io
from manifest import runs
from rescore import prior_bounds, r2

COMPOSITES = {"hc/b": lambda S: S[..., 1] * S[..., 2] / S[..., 3],
              "cb":   lambda S: S[..., 2] * S[..., 3]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR", "./runs"))
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "."))
    p.add_argument("--force", action="store_true", help="recompute where present")
    a = p.parse_args()
    for d, nm in ((a.data_dir, "DATA_DIR"), (a.run_dir, "RUN_DIR")):
        if not os.path.isdir(d):
            sys.exit(f"{nm} does not exist: {d}\nDid you forget:  source ./config.sh")

    bounds, done, skipped = {}, 0, 0
    for r in runs():
        js, sm = f"{a.run_dir}/{r['tag']}.json", f"{a.run_dir}/{r['tag']}_samples.npz"
        if not (os.path.exists(js) and os.path.exists(sm)):
            skipped += 1; continue
        rec = json.load(open(js))
        if "r2_composites" in rec and not a.force:
            continue
        d = np.load(sm)
        S = d["samples"].astype(np.float64)              # (n_obs, n_draws, p)
        if S.shape[2] != 4:
            continue                                     # Lorenz-63 has no composite
        truths = d["truths"].astype(np.float64)
        if r["dataset"] not in bounds:
            bounds[r["dataset"]] = prior_bounds(f"{a.data_dir}/{r['dataset']}")
        lo, hi = bounds[r["dataset"]]
        ok = np.all((S >= lo) & (S <= hi), axis=2)
        cnt = np.maximum(ok.sum(1), 1)[:, None]
        out = {}
        for name, f in COMPOSITES.items():
            C = f(S)                                     # (n_obs, n_draws)
            mean = np.sum(C, axis=1, where=ok)[:, None] / cnt
            true = f(truths)[:, None]
            out[name] = float(r2(true, mean)[0])
        rec["r2_composites"] = out
        json.dump(rec, open(js, "w"), indent=2)
        done += 1
        print(f"  {r['tag']:<50} hc/b {out['hc/b']:6.3f}   cb {out['cb']:6.3f}", flush=True)
    print(f"\n{done} runs scored for composites, {skipped} without saved draws")
    print("next:  ./submit_all.sh report")


if __name__ == "__main__":
    main()
