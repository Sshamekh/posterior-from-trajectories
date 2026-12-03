#!/usr/bin/env python
"""
Long Lorenz-96 integrations for the revision (EQ12730).

Replaces the existing l96_gaussian_dataset_dt1_T250.npz, which has three
problems that this generator fixes:

  1. SPINUP.  The existing data discards only 0.1 MTU from an arbitrary
     U(-5,5) initial condition, and the trajectories are demonstrably transient
     for their first 0.64 MTU -- the whole of the T <= 50 windows.  Here the
     spinup is 10 MTU, matching the Lorenz-63 generator.
  2. WINDOW LENGTH.  The existing window is 2.5 MTU.  Calibrate-Emulate-Sample
     integrates Lorenz-96 over 100 MTU, so the existing data is a factor of 40
     short of the comparison the referee asks for.  Here the window is 100 MTU.
  3. PRIOR CLIPPING.  The existing design applies np.clip after sampling, which
     stacks mass exactly on the range limits: 10.5% of the 256 theta sit at
     h = 0.5 and 5.5% at the b limits.  Here the prior is sampled by rejection,
     so it is genuinely truncated and carries no degenerate points.

Design changes worth stating explicitly in the paper:

  THETA COUNT.  The existing design spends its budget as 256 theta x 200
  replicates.  For amortized posterior inference the quantity that has to be
  learned is how p(theta | y) varies ACROSS theta, and 256 points in a 4-D
  parameter space is about four per dimension.  Replicates at fixed theta teach
  the network about p(y | theta) at one point and nothing about that variation,
  and coverage and R^2 are computed across (theta, y) pairs rather than across
  repeats of one theta.  The default here is therefore 1024 x 50 -- the same
  total cost and storage, four times the parameter-space coverage.  Pass
  --n-theta 256 --n-rep 200 to reproduce the old allocation.

  SIGMA_INT.  Fewer replicates means a noisier internal-variability estimate
  (20% on a log-variance at 50 replicates against 10% at 200).  This is better
  addressed the way CES itself does it, from a small number of long runs rather
  than from replicates; see generate_l96_sigma_int.py.

Integration.  Fixed-step RK4, vectorised over trajectories.  The step is set by
stability, not accuracy: RK4 diverges at dt >= 0.002 at the stiff corner of the
prior (c=15, b=12), dt = 0.001 reproduces the invariant moments to 0.55%, and
dt = 0.0005 is used here for margin.  Batching is what makes this affordable --
the per-trajectory solve_ivp loop in l96_data_generation.py would need roughly
700 core-hours for the same output, against about 9 here.

Storage.  Samples are written every STORE_EVERY integration steps, i.e. every
0.005 MTU.  In the sampling-interval convention of the manuscript, where
Delta t = 1 means 0.01 MTU, this file is stored at Delta t = 0.5, so
manuscript Delta t = k is obtained by taking every 2k-th stored sample.  THE
CONVENTION IS RECORDED IN THE MANIFEST AND MUST BE READ FROM THERE -- the
stored step is deliberately finer than the manuscript's unit, and conflating
the two is exactly the error that produced the "O(10) time units" ambiguity in
Section 3.1.

The interval is 0.005 MTU because the individual fast variables decorrelate in
0.016 MTU at the fast corner of the prior (against 0.128 for the site-averaged
Ybar and 0.202 for X).  Storing at the manuscript's own 0.01 MTU would leave
consecutive samples of a single Y variable correlated at only 0.54; 0.005 MTU
gives 0.73.  Coarser resolutions are recovered by subsampling, so nothing needs
regenerating to study them.

Usage:
    python generate_l96_long.py --dry-run
    python generate_l96_long.py --workers 10
"""

import argparse
import json
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import multiprocessing as mp
import numpy as np

K, J = 8, 8                    # slow variables, fast per slow
DT = 0.0005                    # RK4 step, stability-limited
SPINUP_MTU = 10.0              # matches data_l63_v1.py
WINDOW_MTU = 100.0             # matches the CES Lorenz-96 experiment
STORE_EVERY = 10               # -> 0.005 MTU, i.e. manuscript Delta t = 0.5
MTU_PER_STEP = 0.01            # the manuscript's Delta t = 1
SEED = 20260818

# Truncated (not clipped) independent Gaussians.  Means and scales reproduce the
# intended prior of the existing dataset; the ranges are its observed support.
PRIOR = {
    "F": dict(mu=13.0, sd=1.5, lo=10.0, hi=16.0),
    "h": dict(mu=1.0,  sd=0.5, lo=0.5,  hi=2.0),
    "c": dict(mu=10.0, sd=2.0, lo=5.0,  hi=15.0),
    "b": dict(mu=10.0, sd=1.0, lo=8.0,  hi=12.0),
}
PARAM_NAMES = ["F", "h", "c", "b"]


def sample_prior(n, rng):
    """Rejection-sampled truncated Gaussians: no mass piled on the limits."""
    out = np.empty((n, 4))
    for i, name in enumerate(PARAM_NAMES):
        p = PRIOR[name]
        got = np.empty(0)
        while len(got) < n:
            z = rng.normal(p["mu"], p["sd"], size=4 * n)
            got = np.concatenate([got, z[(z >= p["lo"]) & (z <= p["hi"])]])
        out[:, i] = got[:n]
    return out


def rhs(X, Y, F, h, c, b):
    """Two-scale Lorenz-96, matching lorenz96_two_scale in l96_data_generation.py."""
    hcb = h * c / b
    dX = (-np.roll(X, 1, 1) * (np.roll(X, 2, 1) - np.roll(X, -1, 1)) - X + F
          - hcb * Y.sum(2))
    dY = (-c[:, :, None] * b[:, :, None] * np.roll(Y, -1, 2)
          * (np.roll(Y, -2, 2) - np.roll(Y, 1, 2))
          - c[:, :, None] * Y + hcb[:, :, None] * X[:, :, None])
    return dX, dY


def advance(X, Y, F, h, c, b, n):
    for _ in range(n):
        k1x, k1y = rhs(X, Y, F, h, c, b)
        k2x, k2y = rhs(X + .5 * DT * k1x, Y + .5 * DT * k1y, F, h, c, b)
        k3x, k3y = rhs(X + .5 * DT * k2x, Y + .5 * DT * k2y, F, h, c, b)
        k4x, k4y = rhs(X + DT * k3x, Y + DT * k3y, F, h, c, b)
        X = X + DT / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        Y = Y + DT / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
    return X, Y


_CFG = {}


def _init(cfg):
    _CFG.update(cfg)


def _shard(task):
    """Integrate and write one shard.  Skips work if both files already exist."""
    idx, theta_block = task
    out = _CFG["out"]
    fx = f"{out}/X_shard{idx:04d}.npy"
    fy = f"{out}/Y_shard{idx:04d}.npy"
    if os.path.exists(fx) and os.path.exists(fy):
        return idx, 0.0, True

    n_rep = _CFG["n_rep"]
    n_store = _CFG["n_store"]
    t0 = time.time()

    # One trajectory per (theta, replicate); parameters repeat along the batch.
    P = np.repeat(theta_block, n_rep, axis=0)
    F = P[:, 0:1]; h = P[:, 1:2]; c = P[:, 2:3]; b = P[:, 3:4]
    n_traj = len(P)

    rng = np.random.default_rng(SEED + 1000 + idx)
    X = rng.uniform(-5, 5, (n_traj, K))
    Y = rng.uniform(-5, 5, (n_traj, K, J))

    X, Y = advance(X, Y, F, h, c, b, int(SPINUP_MTU / DT))

    Xs = np.empty((n_traj, n_store, K), dtype=np.float32)
    Ys = np.empty((n_traj, n_store, K * J), dtype=np.float32)
    for t in range(n_store):
        Xs[:, t, :] = X
        Ys[:, t, :] = Y.reshape(n_traj, K * J)
        X, Y = advance(X, Y, F, h, c, b, STORE_EVERY)

    if not np.isfinite(Xs).all() or not np.isfinite(Ys).all():
        raise RuntimeError(f"shard {idx}: non-finite output; reduce DT")

    np.save(fx + ".tmp.npy", Xs); os.replace(fx + ".tmp.npy", fx)
    np.save(fy + ".tmp.npy", Ys); os.replace(fy + ".tmp.npy", fy)
    return idx, time.time() - t0, False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(os.environ.get("DATA_DIR", "."), "l96_100mtu"))
    p.add_argument("--n-theta", type=int, default=1024)
    p.add_argument("--n-rep", type=int, default=50)
    p.add_argument("--theta-per-shard", type=int, default=4)
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 4))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    n_store = int(WINDOW_MTU / DT / STORE_EVERY)
    n_traj = args.n_theta * args.n_rep
    n_shards = args.n_theta // args.theta_per_shard
    per_traj = n_store * (K + K * J) * 4
    total = per_traj * n_traj
    steps = int((SPINUP_MTU + WINDOW_MTU) / DT)

    print(f"output          : {args.out}")
    print(f"theta           : {args.n_theta} (truncated Gaussian, rejection-sampled)")
    print(f"replicates       : {args.n_rep}   -> {n_traj} trajectories")
    print(f"integration      : dt={DT}, {SPINUP_MTU} MTU spinup + {WINDOW_MTU} MTU window "
          f"= {steps} RK4 steps")
    print(f"stored           : every {STORE_EVERY} steps = {STORE_EVERY*DT} MTU "
          f"= manuscript Delta t {STORE_EVERY*DT/MTU_PER_STEP:g}  -> {n_store} samples/traj")
    print(f"per trajectory   : {per_traj/1e6:.2f} MB (X {K}, Y {K*J}, float32)")
    print(f"TOTAL            : {total/1e9:.1f} GB in {n_shards} shards of "
          f"{per_traj*args.theta_per_shard*args.n_rep/1e9:.2f} GB")
    if os.path.isdir(os.path.dirname(args.out)) or os.path.isdir(args.out):
        st = os.statvfs(os.path.dirname(args.out) if not os.path.isdir(args.out) else args.out)
        print(f"free on target   : {st.f_bavail*st.f_frsize/1e9:.0f} GB")
    print(f"manuscript grid  : Delta t k -> every {2}k-th stored sample; "
          f"T steps -> first {int(1/(STORE_EVERY*DT/MTU_PER_STEP))}T samples")

    if args.dry_run:
        print("\n(dry run: nothing written)")
        return

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    theta = sample_prior(args.n_theta, rng)
    np.save(f"{args.out}/theta.npy", theta)
    np.save(f"{args.out}/theta_index.npy",
            np.repeat(np.arange(args.n_theta), args.n_rep).astype(np.int32))

    with open(f"{args.out}/manifest.json", "w") as f:
        json.dump({
            "K": K, "J": J, "dt_integration_mtu": DT,
            "spinup_mtu": SPINUP_MTU, "window_mtu": WINDOW_MTU,
            "store_every_integration_steps": STORE_EVERY,
            "stored_step_mtu": STORE_EVERY * DT,
            "manuscript_dt1_mtu": MTU_PER_STEP,
            "stored_step_in_manuscript_dt_units": STORE_EVERY * DT / MTU_PER_STEP,
            "n_samples_per_trajectory": n_store,
            "n_theta": args.n_theta, "n_rep": args.n_rep,
            "theta_order": PARAM_NAMES, "prior": PRIOR,
            "prior_sampling": "rejection-truncated Gaussian (not clipped)",
            "integrator": "fixed-step RK4, batched over trajectories",
            "seed": SEED,
            "note": ("Stored step is 0.005 MTU. The manuscript's Delta t = 1 is "
                     "0.01 MTU, so manuscript Delta t = k means every 2k-th stored "
                     "sample. Do not conflate the two."),
        }, f, indent=2)

    tasks = [(i, theta[i*args.theta_per_shard:(i+1)*args.theta_per_shard])
             for i in range(n_shards)]
    print(f"\nrunning {n_shards} shards on {args.workers} workers ...")
    t0 = time.time(); done = 0; skipped = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init,
                  initargs=({"out": args.out, "n_rep": args.n_rep,
                             "n_store": n_store},)) as pool:
        for idx, el, skip in pool.imap_unordered(_shard, tasks):
            done += 1; skipped += int(skip)
            if done % 10 == 0 or done == n_shards:
                w = time.time() - t0
                print(f"  {done}/{n_shards} shards ({skipped} already present)  "
                      f"{w/60:.1f} min elapsed  eta {w/max(done-skipped,1)*(n_shards-done)/60:.0f} min")
    print(f"\ndone in {(time.time()-t0)/60:.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
