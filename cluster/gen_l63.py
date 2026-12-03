#!/usr/bin/env python
"""
Lorenz-63 data generation for the revision, batched and cluster-ready.

Replaces the per-trajectory solve_ivp loop in data_l63_v1.py with a fixed-step
RK4 integrator vectorised over trajectories.  The published generator needs
roughly 0.9 s per 2 MTU trajectory; batching brings the whole ensemble down to
minutes, which is what makes the 100 MTU extension affordable.

Two parameter regimes, selected with --regime:

  paper      The regime actually simulated for the submitted manuscript:
             rho = theta1 + theta2 in [45.0, 68.8], sigma in [7.4, 18.2],
             beta in [1.95, 4.09], from a two-component mixture.  Every result
             completed so far lives here, and its sampling-interval result is
             sharper than the canonical regime would give: the decorrelation
             time is 19 steps, so the observed survival to dt = 20 and collapse
             by dt = 50 is one and three decorrelation times respectively.

  canonical  Centred on the textbook (rho, sigma, beta) = (28, 10, 8/3), which
             is the regime Calibrate-Emulate-Sample uses for Lorenz-63.  Needed
             only for the CES comparison, where matching their footing is the
             point.  This is placeholder option (b) offered under Major 4 of the
             response letter.

Both are integrated to 100 MTU so that the Major 4 window extension is available
in either regime, with a 10 MTU spinup as in the published generator.

Usage:
    python gen_l63.py --regime paper     --out $DATA_DIR/l63_paper_100mtu
    python gen_l63.py --regime canonical --out $DATA_DIR/l63_canonical_100mtu
"""
import argparse, json, os, time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import multiprocessing as mp
import numpy as np

DT = 0.002                 # RK4 step; L63 is far less stiff than L96
SPINUP_MTU = 10.0
WINDOW_MTU = 100.0
STORE_EVERY = 5            # -> 0.01 MTU, the manuscript's Delta t = 1
MTU_PER_STEP = 0.01
SEED = 20260819

# The published prior is a two-component mixture over a five-dimensional latent
# vector, with rho = theta1 + theta2.  Reproduced here in physical space, which
# is equivalent for our purposes and far easier to state in the paper.
REGIMES = {
    "paper": dict(
        weights=[0.2, 0.8],
        means=[[48.0, 10.0, 8/3], [64.0, 15.0, 3.5]],
        sds=[[2.12, 1.0, 0.3], [2.12, 1.0, 0.3]],
        lo=[44.0, 7.0, 1.9], hi=[69.0, 18.5, 4.2],
    ),
    "canonical": dict(
        weights=[1.0],
        means=[[28.0, 10.0, 8/3]],
        sds=[[3.0, 1.5, 0.35]],
        lo=[20.0, 5.0, 1.8], hi=[36.0, 15.0, 3.6],
    ),
    # The box above is NOT all chaotic: 12% of its prior samples converge to a
    # fixed point (lyapunov_check.py), because the Hopf value
    # rho_H = sigma (sigma+beta+3) / (sigma-beta-1) rises steeply at low sigma
    # and high beta and exceeds the whole rho range near sigma=7, beta=3.4.
    # This regime keeps the canonical centre, tightens the box to where the
    # non-chaotic fraction is 0.1%, and the generator then rejects the
    # remainder numerically (largest Lyapunov exponent below CHAOS_MIN_LAMBDA).
    "canonical_chaotic": dict(
        weights=[1.0],
        means=[[28.0, 10.0, 8/3]],
        sds=[[3.0, 1.5, 0.35]],
        lo=[26.0, 8.0, 2.0], hi=[36.0, 14.0, 3.0],
    ),
}
CHAOS_MIN_LAMBDA = 0.05        # per MTU; canonical lambda_1 is about 0.9
REGIME_SEED_OFFSET = {"paper": 0, "canonical": 1, "canonical_chaotic": 2}
PARAM_NAMES = ["rho", "sigma", "beta"]


def sample_chaotic_prior(n, spec, rng):
    """Truncated-Gaussian prior restricted to chaotic parameter values.

    Candidates are drawn from the box prior and kept only if the largest
    Lyapunov exponent, computed numerically over 60 MTU after a 20 MTU spinup,
    exceeds CHAOS_MIN_LAMBDA.  The analytic Hopf criterion is not used as the
    filter because it disagrees with the numerical exponent in about ten per
    cent of cases near the threshold (attractor and stable fixed points
    coexist just below it).  The accepted set is recorded with its exponents
    so the restriction is auditable.  At the tightened box the rejection rate
    is about 0.1%, so the flow's implicit prior and the box prior handed to
    the CES sampler differ negligibly; the difference is stated in the record.
    """
    import lyapunov_check as L
    L.MEASURE_MTU = 60.0
    kept, lams = [], []
    while sum(len(k) for k in kept) < n:
        cand = sample_prior(n, spec, rng)
        lam, _ = L.lyapunov(cand, rng, verbose=False)
        ok = lam >= CHAOS_MIN_LAMBDA
        print(f"  chaos filter: {int((~ok).sum())} of {n} candidates rejected "
              f"(lambda_1 < {CHAOS_MIN_LAMBDA})", flush=True)
        kept.append(cand[ok]); lams.append(lam[ok])
    return np.concatenate(kept)[:n], np.concatenate(lams)[:n]


def sample_prior(n, spec, rng):
    """Rejection-sampled truncated mixture: no mass piled on the limits.

    The published Lorenz-96 generator used np.clip, which stacks rejected mass
    exactly on the boundary (10.5% of its design sat at a single h value).  That
    is avoided here for both systems.
    """
    lo, hi = np.array(spec["lo"]), np.array(spec["hi"])
    w = np.array(spec["weights"], dtype=float); w /= w.sum()
    out = np.empty((0, 3))
    while len(out) < n:
        k = rng.choice(len(w), size=4 * n, p=w)
        z = rng.normal(np.array(spec["means"])[k], np.array(spec["sds"])[k])
        out = np.concatenate([out, z[np.all((z >= lo) & (z <= hi), axis=1)]])
    return out[:n]


def rhs(s, rho, sig, bet):
    x, y, z = s[:, 0], s[:, 1], s[:, 2]
    return np.stack([sig * (y - x), x * (rho - z) - y, x * y - bet * z], axis=1)


def advance(s, rho, sig, bet, n):
    for _ in range(n):
        k1 = rhs(s, rho, sig, bet)
        k2 = rhs(s + .5 * DT * k1, rho, sig, bet)
        k3 = rhs(s + .5 * DT * k2, rho, sig, bet)
        k4 = rhs(s + DT * k3, rho, sig, bet)
        s = s + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s


_C = {}
def _init(c): _C.update(c)


def _shard(task):
    ix, theta_block = task
    f = f"{_C['out']}/traj_shard{ix:04d}.npy"
    if os.path.exists(f):
        return ix, True
    n_rep, n_store = _C["n_rep"], _C["n_store"]
    P = np.repeat(theta_block, n_rep, axis=0)
    rho, sig, bet = P[:, 0], P[:, 1], P[:, 2]
    rng = np.random.default_rng(SEED + 7000 + ix)
    s = rng.uniform(-15, 15, (len(P), 3))          # matches data_l63_v1.py
    s = advance(s, rho, sig, bet, int(SPINUP_MTU / DT))
    out = np.empty((len(P), n_store, 3), dtype=np.float32)
    for t in range(n_store):
        out[:, t, :] = s
        s = advance(s, rho, sig, bet, STORE_EVERY)
    if not np.isfinite(out).all():
        raise RuntimeError(f"shard {ix}: non-finite output")
    np.save(f + ".tmp.npy", out); os.replace(f + ".tmp.npy", f)
    return ix, False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--regime", choices=list(REGIMES), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-theta", type=int, default=1024)
    p.add_argument("--n-rep", type=int, default=50)
    p.add_argument("--theta-per-shard", type=int, default=16)
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 4))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    spec = REGIMES[a.regime]
    n_store = int(WINDOW_MTU / DT / STORE_EVERY)
    n_traj = a.n_theta * a.n_rep
    n_shards = a.n_theta // a.theta_per_shard
    total = n_traj * n_store * 3 * 4

    print(f"regime      : {a.regime}")
    print(f"theta       : {a.n_theta} x {a.n_rep} reps = {n_traj} trajectories")
    print(f"integration : dt={DT}, {SPINUP_MTU}+{WINDOW_MTU} MTU "
          f"= {int((SPINUP_MTU+WINDOW_MTU)/DT)} RK4 steps")
    print(f"stored      : every {STORE_EVERY} steps = {STORE_EVERY*DT} MTU "
          f"= manuscript Delta t {STORE_EVERY*DT/MTU_PER_STEP:g} -> {n_store} samples")
    print(f"TOTAL       : {total/1e9:.1f} GB in {n_shards} shards")
    if a.dry_run:
        return

    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(SEED + REGIME_SEED_OFFSET[a.regime])
    if a.regime == "canonical_chaotic":
        theta, lam = sample_chaotic_prior(a.n_theta, spec, rng)
        np.save(f"{a.out}/lambda1.npy", lam)
    else:
        theta = sample_prior(a.n_theta, spec, rng)
    np.save(f"{a.out}/theta.npy", theta)
    np.save(f"{a.out}/theta_index.npy",
            np.repeat(np.arange(a.n_theta), a.n_rep).astype(np.int32))
    json.dump({"system": "L63", "regime": a.regime, "prior": spec,
               "chaos_filter": ({"min_lambda1_per_mtu": CHAOS_MIN_LAMBDA,
                                 "lambda1_file": "lambda1.npy"}
                                if a.regime == "canonical_chaotic" else None),
               "prior_sampling": "rejection-truncated mixture (not clipped)",
               "param_order": PARAM_NAMES,
               "dt_integration_mtu": DT, "spinup_mtu": SPINUP_MTU,
               "window_mtu": WINDOW_MTU, "store_every_integration_steps": STORE_EVERY,
               "stored_step_mtu": STORE_EVERY * DT,
               "manuscript_dt1_mtu": MTU_PER_STEP,
               "stored_step_in_manuscript_dt_units": STORE_EVERY * DT / MTU_PER_STEP,
               "n_samples_per_trajectory": n_store,
               "n_theta": a.n_theta, "n_rep": a.n_rep, "seed": SEED,
               "note": ("Stored step equals the manuscript's Delta t = 1 (0.01 MTU). "
                        "Manuscript Delta t = k is every k-th stored sample.")},
              open(f"{a.out}/manifest.json", "w"), indent=2)

    tasks = [(i, theta[i*a.theta_per_shard:(i+1)*a.theta_per_shard]) for i in range(n_shards)]
    t0 = time.time(); done = 0
    ctx = mp.get_context("spawn")          # never fork: see cluster/README.md
    with ctx.Pool(a.workers, initializer=_init,
                  initargs=({"out": a.out, "n_rep": a.n_rep, "n_store": n_store},)) as pool:
        for ix, skipped in pool.imap_unordered(_shard, tasks):
            done += 1
            if done % 8 == 0 or done == n_shards:
                el = time.time() - t0
                print(f"  {done}/{n_shards} shards  {el/60:.1f} min  "
                      f"eta {el/done*(n_shards-done)/60:.1f} min", flush=True)
    print(f"done in {(time.time()-t0)/60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
