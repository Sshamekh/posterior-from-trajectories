#!/usr/bin/env python
"""
Is every parameter value in a Lorenz-63 prior actually chaotic?

Everything in this project assumes the trajectories are samples of a strange
attractor.  That is not automatic.  The fixed points of Lorenz-63 are stable
for rho below the Hopf value rho_H = sigma (sigma + beta + 3) / (sigma - beta - 1),
which is 24.74 at the canonical (sigma, beta) but rises steeply as sigma falls
or beta rises, and exceeds the whole canonical rho range near sigma = 7,
beta = 3.4.  A trajectory at such a theta spirals into a fixed point; its time
averages are then those of a point, not of an attractor, and every method's
posterior for that observation answers a different question than intended.

Two checks per theta:
  1. the analytic Hopf criterion rho > rho_H (fast, necessary but not
     sufficient: the attractor coexists with stable fixed points just below
     rho_H, and periodic windows exist above it);
  2. the largest Lyapunov exponent lambda_1 by the tangent-linear Benettin
     method, batched over theta with the same RK4 step as the generator.
     lambda_1 > 0 is chaos; ~0 is a periodic orbit; < 0 is a fixed point.

Usage:
    python lyapunov_check.py --regime canonical            # regenerate theta from the spec
    python lyapunov_check.py --dataset $DATA_DIR/l63_canonical_100mtu
    python lyapunov_check.py --regime canonical --truths ../ces_json/ces_L63_l63_canonical_100mtu_T1000.json
"""
import argparse, json, os, sys
import numpy as np

DT = 0.002
SPINUP_MTU, MEASURE_MTU, RENORM_MTU = 20.0, 100.0, 0.1
CHAOS_THRESHOLD = 0.02          # per MTU; canonical lambda_1 is about 0.9


def rho_hopf(sig, bet):
    d = sig - bet - 1.0
    return np.where(d > 0, sig * (sig + bet + 3.0) / np.where(d > 0, d, 1.0), np.inf)


def _rhs(s, v, rho, sig, bet):
    x, y, z = s[:, 0], s[:, 1], s[:, 2]
    ds = np.stack([sig * (y - x), x * (rho - z) - y, x * y - bet * z], 1)
    # tangent-linear: J(s) v
    dv = np.stack([sig * (v[:, 1] - v[:, 0]),
                   (rho - z) * v[:, 0] - v[:, 1] - x * v[:, 2],
                   y * v[:, 0] + x * v[:, 1] - bet * v[:, 2]], 1)
    return ds, dv


def _rk4(s, v, rho, sig, bet, n):
    for _ in range(n):
        k1s, k1v = _rhs(s, v, rho, sig, bet)
        k2s, k2v = _rhs(s + .5 * DT * k1s, v + .5 * DT * k1v, rho, sig, bet)
        k3s, k3v = _rhs(s + .5 * DT * k2s, v + .5 * DT * k2v, rho, sig, bet)
        k4s, k4v = _rhs(s + DT * k3s, v + DT * k3v, rho, sig, bet)
        s = s + DT / 6 * (k1s + 2 * k2s + 2 * k3s + k4s)
        v = v + DT / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return s, v


def lyapunov(theta, rng, verbose=True):
    """Largest Lyapunov exponent per row of theta, plus a fixed-point flag."""
    rho, sig, bet = theta[:, 0], theta[:, 1], theta[:, 2]
    s = rng.uniform(-15, 15, (len(theta), 3))
    v = rng.standard_normal((len(theta), 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    every = int(round(RENORM_MTU / DT))
    s, v = _rk4(s, v, rho, sig, bet, int(SPINUP_MTU / DT))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    n_blocks = int(MEASURE_MTU / RENORM_MTU)
    acc = np.zeros(len(theta)); xs = []
    for b in range(n_blocks):
        s, v = _rk4(s, v, rho, sig, bet, every)
        nrm = np.linalg.norm(v, axis=1)
        acc += np.log(nrm); v /= nrm[:, None]
        if b >= n_blocks - 200: xs.append(s[:, 0].copy())
        if verbose and (b + 1) % 250 == 0:
            print(f"    {(b+1)*RENORM_MTU:.0f}/{MEASURE_MTU:.0f} MTU", flush=True)
    lam = acc / MEASURE_MTU
    x_sd_tail = np.std(np.stack(xs, 1), axis=1)          # last 20 MTU
    return lam, x_sd_tail


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--regime", choices=["canonical", "paper"])
    p.add_argument("--dataset", help="dataset root with theta.npy and manifest.json")
    p.add_argument("--n-theta", type=int, default=1024)
    p.add_argument("--truths", nargs="*", default=[],
                   help="ces_run json files; their truths are checked too")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    if a.dataset:
        theta = np.load(f"{a.dataset}/theta.npy"); label = os.path.basename(a.dataset)
        spec = json.load(open(f"{a.dataset}/manifest.json"))["prior"]
    elif a.regime:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import gen_l63
        spec = gen_l63.REGIMES[a.regime]
        rng = np.random.default_rng(gen_l63.SEED if a.regime == "paper" else gen_l63.SEED + 1)
        theta = gen_l63.sample_prior(a.n_theta, spec, rng); label = a.regime
        print(f"regenerated {len(theta)} theta from the {a.regime} spec with the generator's seed")
    else:
        sys.exit("give --regime or --dataset")

    extra = []
    for f in a.truths:
        extra += [(os.path.basename(f), np.array(r["truth"])) for r in json.load(open(f))]

    print(f"\n=== {label}: {len(theta)} prior samples ===")
    print(f"box  rho [{spec['lo'][0]}, {spec['hi'][0]}]  sigma [{spec['lo'][1]}, {spec['hi'][1]}]"
          f"  beta [{spec['lo'][2]}, {spec['hi'][2]}]")
    rh = rho_hopf(theta[:, 1], theta[:, 2])
    below = theta[:, 0] < rh
    print(f"analytic: {below.sum()} of {len(theta)} ({100*below.mean():.1f}%) have rho below "
          f"the Hopf value rho_H(sigma, beta); fixed points are stable there")

    lam, tail = lyapunov(theta, np.random.default_rng(0))
    fixed = tail < 1e-3
    nonchaotic = lam < CHAOS_THRESHOLD
    print(f"numerical: lambda_1 in [{lam.min():.3f}, {lam.max():.3f}] per MTU, "
          f"median {np.median(lam):.3f}")
    print(f"  {nonchaotic.sum()} of {len(theta)} ({100*nonchaotic.mean():.1f}%) NOT chaotic "
          f"(lambda_1 < {CHAOS_THRESHOLD}); {fixed.sum()} converged to a fixed point")
    print(f"  agreement with the Hopf criterion: {np.mean(below == nonchaotic)*100:.1f}%")
    if nonchaotic.any():
        idx = np.argsort(lam)[:8]
        print("  worst eight (rho, sigma, beta, rho_H, lambda_1):")
        for i in idx:
            print(f"    ({theta[i,0]:6.2f}, {theta[i,1]:5.2f}, {theta[i,2]:4.2f})  "
                  f"rho_H={rh[i]:6.2f}  lambda_1={lam[i]:+.3f}")

    if extra:
        th = np.stack([t for _, t in extra]); rh2 = rho_hopf(th[:, 1], th[:, 2])
        lam2, tail2 = lyapunov(th, np.random.default_rng(1), verbose=False)
        print(f"\n=== {len(extra)} CES truths ===")
        for (src, t), r, l, s in zip(extra, rh2, lam2, tail2):
            flag = "CHAOTIC" if l >= CHAOS_THRESHOLD else ("FIXED POINT" if s < 1e-3 else "NOT CHAOTIC")
            print(f"  ({t[0]:6.2f}, {t[1]:5.2f}, {t[2]:4.2f})  rho_H={r:6.2f}  "
                  f"lambda_1={l:+.3f}  {flag:<12} {src}")

    out = a.out or f"lyapunov_{label}.npz"
    np.savez(out, theta=theta, lambda1=lam, rho_hopf=rh, x_sd_tail=tail)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
