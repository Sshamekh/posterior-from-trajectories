#!/usr/bin/env python
"""
Read the run set: seed spread, encoder comparison, and the checks that matter.

Every configuration is run at three seeds, so nothing here is quoted from a
single run.  Two numbers are given for each configuration:

  mean +- sd    what a randomly chosen training run gives
  best-of-k     the run with the lowest VALIDATION NLL among the seeds

The second is not cherry-picking: selection is on held-out likelihood, never on
the test metric, which is the standard way to choose among restarts.  It matters
because the optimisation is bimodal rather than merely noisy -- on the canonical
Lorenz-63 at 10 MTU, within-mode R^2_sigma across seeds was 0.87, 0.90, -0.01,
-0.03.  The sigma-informative solution exists and is found about half the time,
so reporting the mean alone understates what the representation can do while
reporting the best alone overstates how reliably it is reached.  Both belong in
the paper.
"""
import argparse, collections, json, os
import numpy as np
from manifest import runs

PNAMES = {3: ["rho", "sigma", "beta"], 4: ["F", "h", "c", "b"]}
SEQ = ("temporal", "temporal_last", "hybrid", "chunked")
SUMM = ("mean", "moments", "ces")


def load(run_dir):
    out = {}
    for r in runs():
        f = f"{run_dir}/{r['tag']}.json"
        if os.path.exists(f):
            out[r["idx"]] = json.load(open(f))
    return out


def config_key(r):
    return (r["dataset"], r["variables"], r["features"], r["T"], r["dt"], r["noise"])


def group(got):
    g = collections.defaultdict(list)
    for r in got.values():
        g[config_key(r)].append(r)
    return g


def fmt(v):
    return " ".join(f"{x:6.3f}" for x in v)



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
    p.add_argument("--metric", default="r2_within_mode",
                   choices=["r2_within_mode", "r2"])
    p.add_argument("--min-seeds", type=int, default=2)
    p.add_argument("--out", default=None,
                   help="also write the report here (default: $RUN_DIR/report.txt)")
    p.add_argument("--json-out", default=None,
                   help="machine-readable summary (default: $RUN_DIR/report.json)")
    a = p.parse_args()
    _require_dir(a.run_dir, "RUN_DIR")

    out_path = a.out or f"{a.run_dir}/report.txt"
    json_path = a.json_out or f"{a.run_dir}/report.json"

    # Everything printed also lands in a file, so the report can be shared
    # verbatim rather than retyped or truncated by a terminal scrollback.
    import sys as _sys
    class _Tee:
        def __init__(self, *streams): self.streams = streams
        def write(self, s):
            for st in self.streams:
                st.write(s)
        def flush(self):
            for st in self.streams:
                st.flush()
    fh = open(out_path, "w")
    _orig = _sys.stdout
    _sys.stdout = _Tee(_orig, fh)

    got = load(a.run_dir)
    g = group(got)
    total = len(runs())
    print(f"{len(got)}/{total} runs present, {len(g)} configurations\n")

    rows = {}
    for k, rs in sorted(g.items()):
        v = np.stack([np.array(r[a.metric]) for r in rs])
        best = rs[int(np.argmin([r["val_nll"] for r in rs]))]
        rows[k] = dict(mean=v.mean(0), sd=v.std(0),
                       best=np.array(best[a.metric]), n=len(rs))
        if all("r2_composites" in r for r in rs):
            cv = np.stack([[r["r2_composites"]["hc/b"], r["r2_composites"]["cb"]]
                           for r in rs])
            rows[k].update(comp_mean=cv.mean(0), comp_sd=cv.std(0),
                           comp_best=np.array([best["r2_composites"]["hc/b"],
                                               best["r2_composites"]["cb"]]))

    ds_prev = None
    for k in sorted(rows):
        dset, var, feat, T, dt, nz = k
        r = rows[k]
        if r["n"] < a.min_seeds:
            continue
        if dset != ds_prev:
            print(f"\n===== {dset} =====")
            ds_prev = dset
        names = PNAMES[len(r["mean"])]
        lab = f"{var}/{feat} T={T} dt={dt}" + (f" noise={nz:g}" if nz else "")
        print(f"  {lab:<40} n={r['n']}")
        print(f"      mean  {fmt(r['mean'])}   ({' '.join(f'{n:>6}' for n in names)})")
        print(f"      sd    {fmt(r['sd'])}")
        print(f"      best  {fmt(r['best'])}   <- lowest validation NLL")
        if "comp_mean" in r:
            print(f"      composites (hc/b, cb)  mean {fmt(r['comp_mean'])}"
                  f"  sd {fmt(r['comp_sd'])}  best {fmt(r['comp_best'])}")

    # ---- encoder comparison, paired by configuration ----
    print("\n\n===== pooled vs last-state encoder =====")
    print("  (positive = pooling better; both means, same configuration)")
    for k in sorted(rows):
        if k[2] != "temporal":
            continue
        k2 = (k[0], k[1], "temporal_last", k[3], k[4], k[5])
        if k2 not in rows:
            continue
        d = rows[k]["mean"] - rows[k2]["mean"]
        pooled_sd = rows[k]["sd"] / max(np.sqrt(rows[k]["n"]), 1)
        last_sd = rows[k2]["sd"] / max(np.sqrt(rows[k2]["n"]), 1)
        se = np.sqrt(pooled_sd ** 2 + last_sd ** 2) + 1e-12
        flag = ["REAL " if abs(x) > 2 * s else "  .  " for x, s in zip(d, se)]
        print(f"  {k[0].split('_')[1]:<9} {k[1]:<3} T={k[3]:<6} dt={k[4]:<3}"
              f"  diff {fmt(d)}   {' '.join(flag)}")

    # ---- the inequality that must hold ----
    print("\n\n===== capacity check: trajectory vs its own summaries =====")
    print("  A trajectory contains the summaries computed from it, so a deficit")
    print("  here is an estimator failure and cannot be a statement about data.")
    bad = 0
    for k in sorted(rows):
        if k[2] not in SEQ:
            continue
        for sf in SUMM:
            k2 = (k[0], k[1], sf, k[3], k[4], k[5])
            if k2 not in rows:
                continue
            d = rows[k]["best"] - rows[k2]["best"]
            if (d < -0.05).any():
                bad += 1
                print(f"  DEFICIT {k[1]}/{k[2]} vs {sf}  T={k[3]} dt={k[4]}"
                      f"   diff {fmt(d)}")
    print(f"  {'no deficits' if not bad else str(bad) + ' deficits above 0.05'}")

    # ---- where the seed spread makes a single run uninterpretable ----
    print("\n\n===== configurations with large seed spread =====")
    print("  Anything here is not quotable at the precision a single run implies.")
    any_wide = False
    for k in sorted(rows):
        if rows[k]["n"] < 2:
            continue
        m = rows[k]["sd"].max()
        if m > 0.10:
            any_wide = True
            print(f"  sd {m:5.3f}  {k[0].split('_')[1]:<9} {k[1]:<3} {k[2]:<14}"
                  f" T={k[3]:<6} dt={k[4]}")
    if not any_wide:
        print("  none above 0.10")

    # ---- machine-readable dump, for downstream analysis ----
    dump = []
    for k, r in sorted(rows.items()):
        dump.append({"dataset": k[0], "variables": k[1], "features": k[2],
                     "T": k[3], "dt": k[4], "noise": k[5], "n_seeds": r["n"],
                     "mean": [float(x) for x in r["mean"]],
                     "sd": [float(x) for x in r["sd"]],
                     "best": [float(x) for x in r["best"]],
                     "metric": a.metric,
                     **({"composites": {"names": ["hc/b", "cb"],
                                        "mean": [float(x) for x in r["comp_mean"]],
                                        "sd": [float(x) for x in r["comp_sd"]],
                                        "best": [float(x) for x in r["comp_best"]]}}
                        if "comp_mean" in r else {})})
    json.dump(dump, open(json_path, "w"), indent=2)

    _sys.stdout = _orig
    fh.close()
    print(f"\nwritten to {out_path}")
    print(f"           {json_path}   ({len(dump)} configurations)")


if __name__ == "__main__":
    main()
