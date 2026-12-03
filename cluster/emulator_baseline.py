#!/usr/bin/env python
"""
Baseline one on the cluster: a Gaussian-process emulator trained over the whole
prior, sampled by MCMC, scored across many held-out parameter values.

This is the amortized comparison of the summary's early Lorenz-63 tables
(emulator against the summary-conditioned flow), rebuilt on the sharded cluster
datasets so it can be run on the chaos-filtered canonical set.  It is NOT the
full Calibrate-Emulate-Sample protocol, which is ces_run.py; it answers the
amortized question, R^2 and calibration over the prior, which that protocol
cannot.

Design and error model, as in the earlier baseline:
    design      every TRAINING theta of the parameter-disjoint split
    target      the CES summary (raw first and second moments) averaged over
                that theta's replicates, so the nugget is Sigma_int / n_rep
    Sigma_int   pooled replicate covariance of the summary over training theta
    likelihood  N(y | m_GP, Sigma_int + diag var_GP), the full Sigma_int
                because each held-out observation is a single trajectory
    prior       the dataset's truncated prior, sampled to start the walkers
The GP, its latent predictive variance and the sampler are the verified
pieces of ces_run.py.

Usage:
    python emulator_baseline.py --dataset l63_canonical2_100mtu --windows 50 100 500 1000
"""
import argparse, json, os, sys, time
import multiprocessing as mp

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import data_io
import ces_run
from forward import PRIOR_OF

SEED = 42
N_WALKERS, N_BURN, N_PROD, N_THIN = 32, 300, 1000, 5


def crps(samples, truth):
    """Per-parameter CRPS from samples, the sorted-sample identity."""
    out = []
    for i in range(samples.shape[1]):
        x = np.sort(samples[:, i]); n = len(x)
        e_abs = np.mean(np.abs(x - truth[i]))
        # E|X - X'| = (2 / n^2) sum_i (2i - n - 1) x_(i)
        e_pair = 2.0 / n**2 * np.sum((2 * np.arange(1, n + 1) - n - 1) * x)
        out.append(e_abs - 0.5 * e_pair)
    return np.array(out)


_G = {}
def _init(gp, Gamma, prior_root):
    ces_run.N_WALKERS, ces_run.N_BURN, ces_run.N_PROD, ces_run.N_THIN = \
        N_WALKERS, N_BURN, N_PROD, N_THIN
    _G["post"] = ces_run.Posterior(gp, Gamma, PRIOR_OF(prior_root))
    _G["prior"] = PRIOR_OF(prior_root)


def _one(args):
    k, y, truth = args
    rng = np.random.default_rng(SEED + k)
    t0 = time.time()
    p0 = _G["prior"].sample(N_WALKERS, rng)
    smp, acc, _ = ces_run.sample_posterior(_G["post"], y, _G["prior"], p0, rng)
    lo, hi = np.percentile(smp, [5, 95], axis=0)
    return dict(mean=smp.mean(0), sd=smp.std(0),
                inside=((truth >= lo) & (truth <= hi)).astype(float),
                crps=crps(smp, truth), acc=acc, secs=time.time() - t0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--windows", type=int, nargs="+", default=[50, 100, 500, 1000],
                   help="T in manuscript steps")
    p.add_argument("--dt", type=int, default=1)
    p.add_argument("--n-sub", type=int, default=10,
                   help="held-out replicates scored per test theta")
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "."))
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR", "./runs"))
    a = p.parse_args()
    for d, nm in ((a.data_dir, "DATA_DIR"), (a.run_dir, "RUN_DIR")):
        if not os.path.isdir(d):
            sys.exit(f"{nm} does not exist: {d}\nDid you forget:  source ./config.sh")

    root = f"{a.data_dir}/{a.dataset}"
    theta, tindex, man = data_io.theta_targets(root)
    system = man.get("system", "L63")
    tr_ids, _, te_ids = data_io.split_by_theta(len(theta))
    tr_ids, te_ids = np.array(sorted(tr_ids)), np.array(sorted(te_ids))
    rng = np.random.default_rng(SEED)
    test_rows = np.sort(np.concatenate([
        rng.choice(np.where(tindex == i)[0], size=min(a.n_sub, (tindex == i).sum()),
                   replace=False) for i in te_ids]))
    labels = data_io.assign_modes(theta[tindex[test_rows]], man["prior"])
    print(f"{a.dataset}: design {len(tr_ids)} theta, test {len(te_ids)} theta x "
          f"{a.n_sub} = {len(test_rows)} posteriors per window", flush=True)

    results = []
    for T in a.windows:
        print(f"\n=== window T={T} ({T*0.01:g} MTU), dt={a.dt} ===", flush=True)
        S = data_io.load_conditioning(root, system, "-", T, a.dt, "ces")[:, 0, :].astype(float)
        # design: replicate means and pooled replicate covariance over training theta
        X = theta[tr_ids]
        Ybar = np.stack([S[tindex == i].mean(0) for i in tr_ids])
        covs = [np.cov(S[tindex == i], rowvar=False) for i in tr_ids]
        Gamma = np.mean(covs, 0)
        n_rep = int(np.median([(tindex == i).sum() for i in tr_ids]))
        t0 = time.time()
        gp = ces_run.fit_gp(X, Ybar, Gamma, n_rep)
        print(f"  GP fit on {len(X)} design points, nugget Gamma/{n_rep}: "
              f"{time.time()-t0:.0f}s", flush=True)

        jobs = [(k, S[r], theta[tindex[r]]) for k, r in enumerate(test_rows)]
        t0 = time.time()
        ctx = mp.get_context("spawn")
        with ctx.Pool(a.workers, initializer=_init, initargs=(gp, Gamma, root)) as pool:
            out = []
            for k, res in enumerate(pool.imap(_one, jobs, chunksize=4), 1):
                out.append(res)
                if k % 50 == 0 or k == len(jobs):
                    el = time.time() - t0
                    print(f"    {k}/{len(jobs)}  {el/60:.1f} min  "
                          f"eta {el/k*(len(jobs)-k)/60:.1f} min", flush=True)
        means = np.stack([o["mean"] for o in out]); truths = theta[tindex[test_rows]]
        r2, _ = data_io.r2_within_mode(truths, means, labels)
        rec = dict(dataset=a.dataset, T=T, mtu=T * 0.01, dt=a.dt,
                   n_design=int(len(X)), n_rep_design=n_rep, n_posteriors=len(out),
                   r2_within_mode=r2.tolist(),
                   coverage90=np.mean([o["inside"] for o in out], 0).tolist(),
                   crps=np.mean([o["crps"] for o in out], 0).tolist(),
                   post_sd=np.mean([o["sd"] for o in out], 0).tolist(),
                   acceptance=float(np.mean([o["acc"] for o in out])),
                   secs_per_obs=float(np.mean([o["secs"] for o in out])))
        results.append(rec)
        print(f"  R2 {np.round(r2,3)}  cov90 {np.round(rec['coverage90'],3)}  "
              f"CRPS {np.round(rec['crps'],3)}  {rec['secs_per_obs']:.1f} s/obs", flush=True)
        json.dump(results, open(f"{a.run_dir}/emulator_{a.dataset}.json", "w"), indent=2)

    names = ["rho", "sigma", "beta"] if theta.shape[1] == 3 else ["F", "h", "c", "b"]
    L = [f"emulator baseline, {a.dataset}, prior-drawn design, {len(test_rows)} posteriors per window",
         f"{'T':>6}{'MTU':>7}  " + "".join(f"{'R2 '+n:>10}" for n in names)
         + "".join(f"{'cov '+n:>11}" for n in names) + f"{'s/obs':>8}"]
    for r in results:
        L.append(f"{r['T']:>6}{r['mtu']:>7.2f}  " + "".join(f"{v:>10.3f}" for v in r['r2_within_mode'])
                 + "".join(f"{v:>11.3f}" for v in r['coverage90']) + f"{r['secs_per_obs']:>8.1f}")
    txt = "\n".join(L); print("\n" + txt)
    open(f"{a.run_dir}/emulator_{a.dataset}.txt", "w").write(txt + "\n")
    print(f"\n-> {a.run_dir}/emulator_{a.dataset}.txt   (flow R2 for the same windows: report.txt)")


if __name__ == "__main__":
    main()
