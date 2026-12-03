#!/usr/bin/env python
"""
Acceptance criteria for the validation twenty.

Run before committing the full array.  Each check corresponds to a way the
pipeline could be wrong in a manner that would not be obvious from the numbers
themselves, so a pass here is what makes the remaining runs worth the queue time.
"""
import argparse, glob, json, os
import numpy as np
from manifest import runs, validate_indices

# Reference values from the previous pipeline at L63 moments T=1000.  BOTH
# conventions are recorded, because comparing one against the other is exactly
# the mistake this check exists to catch: the earlier version of this file
# compared our pooled output against the archived WITHIN-MODE numbers and would
# have failed on sigma (0.946 against 0.649) for no reason.  The prior is
# resampled at 1024 theta rather than 256, so both are bands, not equalities.
REGRESSION = {
    "pooled": {"target": [1.000, 0.928, 0.996], "tol": 0.10},
    "within": {"target": [0.986, 0.649, 0.969], "tol": 0.15},
}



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
    a = p.parse_args()
    _require_dir(a.run_dir, "RUN_DIR")
    R, vi = runs(), validate_indices()
    got = {}
    for i in vi:
        f = f"{a.run_dir}/{R[i]['tag']}.json"
        if os.path.exists(f):
            got[R[i]["tag"]] = json.load(open(f))

    print(f"completed {len(got)}/{len(vi)} validation runs\n")
    fails = []

    def check(name, ok, detail=""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
        if not ok:
            fails.append(name)

    # 1. everything finished
    check("all twenty completed", len(got) == len(vi),
          f"{len(vi)-len(got)} missing")

    # 2. regression against the known result
    tag = next((t for t in got if "moments_T1000" in t and "paper" in t), None)
    if tag:
        for key, field in [("pooled", "r2"), ("within", "r2_within_mode")]:
            ref = REGRESSION[key]
            if field not in got[tag]:
                check(f"regression ({key})", False, "field missing -- rerun needed")
                continue
            d = np.abs(np.array(got[tag][field]) - np.array(ref["target"])).max()
            check(f"regression vs previous pipeline ({key})", d < ref["tol"],
                  f"max |diff| = {d:.3f} (tol {ref['tol']})")
    else:
        check("regression vs previous pipeline", False, "run missing")

    # 3. capacity: temporal must not fall below summary at matched (T, dt).
    # The raw trajectory contains its own summaries, so a deficit can only be
    # encoder failure.
    for a_tag, b_tag, label in [
            ("L63_paper_-_temporal_T10000_dt20_s42",
             "L63_paper_-_hybrid_T10000_dt20_s42", "L63 hybrid >= temporal @100 MTU")]:
        if a_tag in got and b_tag in got:
            ta, tb = np.array(got[a_tag]["r2"]), np.array(got[b_tag]["r2"])
            check(label, (tb + 0.02 >= ta).all(),
                  f"temporal {np.array2string(ta, precision=3)} "
                  f"hybrid {np.array2string(tb, precision=3)}")

    # 4. no divergence beyond a single retry, no non-finite draws
    bad_retry = [t for t, r in got.items() if r.get("n_retries", 0) > 1]
    check("no run needed more than one retry", not bad_retry, str(bad_retry))
    nonfinite = []
    for t in got:
        f = f"{a.run_dir}/{t}_samples.npz"
        if os.path.exists(f) and not np.isfinite(np.load(f)["samples"]).all():
            nonfinite.append(t)
    check("no non-finite posterior draws", not nonfinite, str(nonfinite))

    # 5. ordering: noise degrades, coarse dt degrades
    for clean, noisy, label in [
            ("L63_paper_-_temporal_T200_dt1_s42",
             "L63_paper_-_temporal_T200_dt1_s42_n0.05", "L63 noise degrades"),
            ("L96_100mtu_X_temporal_T200_dt1_s42",
             "L96_100mtu_X_temporal_T200_dt1_s42_n0.05", "L96 noise degrades")]:
        if clean in got and noisy in got:
            check(label, np.mean(got[noisy]["r2"]) <= np.mean(got[clean]["r2"]) + 0.02,
                  f"{np.mean(got[clean]['r2']):.3f} -> {np.mean(got[noisy]['r2']):.3f}")
    c, f_ = ("L63_paper_-_temporal_T200_dt1_s42", "L63_paper_-_temporal_T200_dt50_s42")
    if c in got and f_ in got:
        check("L63 dt=50 collapses vs dt=1",
              np.mean(got[f_]["r2"]) < np.mean(got[c]["r2"]),
              f"{np.mean(got[c]['r2']):.3f} -> {np.mean(got[f_]['r2']):.3f}")

    print(f"\n{'ALL CHECKS PASSED -- safe to submit the full array'if not fails else 'FAILED: ' + ', '.join(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
