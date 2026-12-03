#!/usr/bin/env python
"""
Pair every CES posterior with the flow posteriors it should be compared against.

ces_run.py produces one posterior per observation; flow_posterior.py produces
one flow posterior per (observation, flow configuration).  What configurations
are worth pairing is not a property of either script but of the argument the
paper is making, so it lives here as data.

Three kinds of pairing, and each answers a different question:

  matched     the flow conditioned on the SAME summary vector CES used.  Isolates
              the inference algorithm with the representation held fixed: any
              difference is emulator-plus-MCMC against a learned conditional
              density, and nothing else.
  trajectory  the flow conditioned on the trajectory over the SAME window.  Adds
              the representation back in, so the difference from the matched row
              is what the raw record carries beyond its own summaries.
  short       the flow conditioned on a much SHORTER window of the same stored
              trajectory.  This is the fixed-cost claim in its per-observation
              form: CES is given the whole record, the flow is given a fiftieth
              of it, and the question is whether the posteriors are comparable.

The short pairing is the only one that can embarrass us, and it is the one the
paper leads with, so it is run everywhere it is available rather than only where
it is expected to succeed.

Usage:
    python ces_pair.py --run-dir $RUN_DIR --data-dir $DATA_DIR
    python ces_pair.py --run-dir $RUN_DIR --data-dir $DATA_DIR --dry-run
"""
import argparse, glob, os, subprocess, sys

# (dataset, CES window, CES dt) -> [(kind, variables, features, T, dt), ...]
COMPARISONS = {
    ("l96_100mtu", 200, 1): [
        ("matched",    "XY", "ces",      200, 1),
        ("trajectory", "XU", "temporal", 200, 1),
        ("trajectory", "X",  "temporal", 200, 1),   # partial observability
    ],
    ("l96_100mtu", 2000, 20): [
        ("matched",    "XY", "ces",      2000, 20),
        ("trajectory", "XU", "temporal", 2000, 20),
        ("short",      "XU", "temporal", 200,  1),    # 2 MTU against CES's 20
        ("short",      "X",  "temporal", 200,  1),
    ],
    ("l96_100mtu", 10000, 20): [
        ("matched",    "XY", "ces",      10000, 20),
        ("trajectory", "XU", "temporal", 10000, 20),
        ("short",      "XU", "temporal", 200,   1),   # 2 MTU against CES's 100
        ("short",      "X",  "temporal", 200,   1),
    ],
    ("l63_canonical_100mtu", 1000, 1): [
        ("matched",    "-", "ces",      1000, 1),
        ("trajectory", "-", "temporal", 1000, 20),
    ],
    ("l63_canonical2_100mtu", 1000, 1): [
        ("matched",    "-", "ces",      1000, 1),
        ("trajectory", "-", "temporal", 1000, 20),
        ("short",      "-", "temporal", 200,  1),     # 2 MTU against CES's 10
        # the rest of the (T, dt) sweep, per observation
        ("short",      "-", "temporal", 50,   1),     # 0.5 MTU
        ("short",      "-", "temporal", 200,  5),
        ("short",      "-", "temporal", 200,  20),
        ("short",      "-", "temporal", 200,  50),    # four samples
        ("trajectory", "-", "temporal", 10000, 20),   # 100 MTU
        ("trajectory", "-", "hybrid",   1000, 20),    # the seed-stable conditioning
        ("matched",    "-", "moments",  200,  1),     # fine-sampled statistics, 2 MTU
    ],
    ("l63_paper_100mtu", 1000, 20): [
        ("matched",    "-", "ces",      1000, 20),
        ("trajectory", "-", "temporal", 1000, 20),
        ("short",      "-", "temporal", 200,  1),     # 2 MTU against CES's 10
    ],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR", "./runs"))
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "."))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--kinds", default="matched,trajectory,short")
    p.add_argument("--force", action="store_true",
                   help="redo pairings whose output already exists")
    a = p.parse_args()
    for d, nm in ((a.data_dir, "DATA_DIR"), (a.run_dir, "RUN_DIR")):
        if not os.path.isdir(d):
            sys.exit(f"{nm} does not exist: {d}\nDid you forget:  source ./config.sh")
    kinds = set(a.kinds.split(","))

    import numpy as np
    files = [f for f in sorted(glob.glob(f"{a.run_dir}/ces_*_theta*.npz"))
             if "_flow_" not in f]
    if not files:
        sys.exit(f"no CES posteriors in {a.run_dir}; run ./submit_all.sh ces first")

    todo, skipped = [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        key = (str(d["dataset"]), int(d["window"]), int(d["dt"]))
        if key not in COMPARISONS:
            skipped.append((os.path.basename(f), f"no comparison defined for {key}"))
            continue
        for kind, variables, features, T, dt in COMPARISONS[key]:
            if kind not in kinds:
                continue
            todo.append((f, kind, variables, features, T, dt))

    print(f"{len(files)} CES posteriors -> {len(todo)} pairings")
    for nm, why in skipped:
        print(f"  SKIP {nm}: {why}")

    # Preflight: every flow this will use must have its training statistics on
    # disk, or the pairing fails after loading the window.  Runs trained before
    # train_one.py saved them need backfill_standardisation.py; finding that out
    # once here beats finding it out ninety-six times below.
    from flow_posterior import pick_run
    missing = set()
    for f, _, variables, features, T, dt in todo:
        ds = str(np.load(f, allow_pickle=True)["dataset"])
        tag, _, _ = pick_run(a.run_dir, ds, variables, features, T, dt)
        if not os.path.exists(f"{a.run_dir}/{tag}_standardisation.npz"):
            missing.add(tag)
    if missing:
        print(f"\n{len(missing)} flow runs lack their standardisation file:")
        for t in sorted(missing):
            print(f"  {t}")
        sys.exit("run first:  python backfill_standardisation.py --pairings "
                 "--run-dir $RUN_DIR --data-dir $DATA_DIR")

    if not a.force:
        before = len(todo)
        todo = [t for t in todo if not os.path.exists(
            f"{t[0][:-4]}_flow_{t[2]}_{t[3]}_T{t[4]}_dt{t[5]}.npz")]
        if before - len(todo):
            print(f"  {before - len(todo)} pairings already done, skipped "
                  f"(--force to redo)")

    fails = []
    for i, (f, kind, variables, features, T, dt) in enumerate(todo, 1):
        cmd = [sys.executable, "flow_posterior.py", "--ces-samples", f,
               "--variables", variables, "--features", features,
               "--T", str(T), "--dt", str(dt),
               "--run-dir", a.run_dir, "--data-dir", a.data_dir]
        print(f"\n[{i}/{len(todo)}] {kind:<11} {variables}/{features} T={T} dt={dt}"
              f"  <- {os.path.basename(f)}", flush=True)
        if a.dry_run:
            print("      " + " ".join(cmd)); continue
        r = subprocess.run(cmd)
        if r.returncode:
            fails.append((os.path.basename(f), kind, variables, features, T, dt))

    if fails:
        print(f"\n{len(fails)} pairings failed:")
        for x in fails:
            print(f"  {x}")
        print("A missing flow run is the usual cause; the rest still completed.")
    if not a.dry_run:
        print("\nnext:  python ces_report.py --run-dir $RUN_DIR")
        print("       python plot_ces.py   --run-dir $RUN_DIR --design")


if __name__ == "__main__":
    main()
