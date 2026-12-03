#!/usr/bin/env python
"""
Calibrate-Emulate-Sample, run as CES actually specifies it.

The comparison reported earlier in this project trained a Gaussian process on a
design drawn from the PRIOR.  That is global emulation followed by sampling; it
is not CES, whose calibration stage concentrates the design where the posterior
mass is and is the reason the method needs so few forward evaluations.  From
Section 5.2 of Cleary et al. (JCP 424, 109716): "We use only the input-output
pairs obtained from the last iteration of EKS in this emulation phase ... This
choice focuses the training runs in regions of high posterior probability."

Protocol, per observation:
    1. take a truth theta from the held-out test split
    2. take ONE STORED TRAJECTORY at that theta and form its CES summary -> y
    3. Gamma_obs from repeated runs of the forward model at this window length
    4. EKS from the prior against the TRUE forward model
    5. GP on the last EKS iteration's particles
    6. MCMC over the emulator, initialised from the EKS ensemble
    7. flow_posterior.py gives our posterior for the SAME stored trajectory
    8. ces_report.py / plot_ces.py report contours and statistics -- NOT R^2

Two choices make the comparison fair rather than merely close.

The observation is a stored trajectory, not a freshly simulated one.  Both
methods are then conditioned on literally the same data: CES sees its summary,
the flow sees whatever conditioning it was trained on, computed from that same
row.  Simulating separately for each would leave a difference between the two
observations that no amount of care elsewhere could remove.

Reporting matters as much as the algorithm.  CES delivers a posterior for one
observation and is not amortized, so R^2 across many held-out theta is our metric
imposed on a method that was never designed to produce it.  This script writes
posterior samples; the reporting scripts turn them into the statistics and
contour plots that CES itself reports.

Usage:
    python ces_run.py --system L63 --dataset l63_canonical_100mtu --window 1000 --n-truth 8
    python ces_run.py --system L96 --dataset l96_100mtu --window 10000 --n-truth 8
"""
import argparse, json, os, sys, time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import emcee
import warnings
from sklearn.exceptions import ConvergenceWarning
from scipy.linalg import solve_triangular, cholesky
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

import data_io
from forward import simulate_summaries, PRIOR_OF

J_EKS, N_EKS_ITER = 100, 20
N_DESIGN_MAX = 500        # GP design size cap; see select_design
EKS_DT0 = 1.0                 # base step; the scheme rescales it every iteration
EKS_N_REP = 1                 # one forward evaluation per particle, as CES does
N_WALKERS, N_BURN, N_PROD, N_THIN = 32, 1000, 4000, 5
SEED = 42

# The observation map, per system: which shard families to read and which
# summary to form.  Both must match what forward.simulate_summaries computes,
# or EKS calibrates against a different quantity than the one observed.
OBS_OF = {"L63": ("-", "ces"), "L96": ("XY", "ces")}


def eks(y_obs, Gamma, prior, T_manuscript, system, rng, stride=1,
        verbose=True):
    """Ensemble Kalman SAMPLER against the true forward model.

    Not inversion.  The distinction decides whether the rest of the method works:
    ensemble Kalman inversion collapses the ensemble toward a point, so a design
    taken from its last iteration has no spread and a GP fitted to it cannot
    support an MCMC that has to explore the posterior.  The sampler adds the two
    terms that stop the collapse -- a drift toward the prior and injected noise
    scaled by the ensemble covariance -- and its stationary ensemble approximates
    the posterior rather than its mode.  That is why CES uses it, and it is why
    the design ends up where the posterior mass is.

    The scheme is the implicit one of Garbuno-Inigo et al. (2020) as used by CES:

        D_jk   = (1/J) < G_k - Gbar , Gamma^{-1} (G_j - y) >
        dt     = dt0 / (||D||_F + eps)
        E*     = E - dt D E
        E_next = (E* + dt C Gp^{-1} mp) (I + dt C Gp^{-1})^{-1}   [implicit]
        E_next += sqrt(2 dt) xi sqrt(C)

    with C the ensemble covariance and (mp, Gp) the prior's Gaussian moments.
    Particles are clipped to the prior support, which keeps the design inside the
    region the emulator will be asked about; CES achieves the same end with an
    unconstrained reparameterisation.

    Returns every iteration's design and targets.  Which of them the emulator is
    trained on is decided by the caller, because CES uses the last only.
    """
    mp, Gp = prior.gauss_moments()
    Gp_inv = np.linalg.inv(Gp)
    Gam_inv = np.linalg.inv(Gamma)
    p = len(prior.lo)
    theta = prior.sample(J_EKS, rng)

    design, targets = [], []
    for it in range(N_EKS_ITER):
        G = simulate_summaries(theta, T_manuscript, system, rng,
                               n_rep=EKS_N_REP, stride=stride)
        design.append(theta.copy()); targets.append(G.copy())

        Gc = G - G.mean(0)                        # (J, d) centred forward evals
        resid = (G - y_obs[None]) @ Gam_inv       # (J, d) whitened residuals
        D = resid @ Gc.T / J_EKS                  # (J, J), D[j, k]
        dt = EKS_DT0 / (np.linalg.norm(D) + 1e-8)

        dth = theta - theta.mean(0)
        C = dth.T @ dth / J_EKS                   # (p, p) ensemble covariance

        E_star = theta - dt * (D @ theta)
        A = np.eye(p) + dt * C @ Gp_inv
        rhs = E_star + dt * (C @ Gp_inv @ mp)[None, :]
        theta = np.linalg.solve(A, rhs.T).T

        # sqrt(2 dt C) xi.  C is rank-deficient early on, so jitter before the
        # factorisation rather than letting a marginally indefinite matrix fail.
        Cj = C + 1e-12 * np.trace(C) / p * np.eye(p)
        try:
            L = cholesky(Cj, lower=True)
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(Cj)
            L = V @ np.diag(np.sqrt(np.clip(w, 0, None)))
        theta = theta + np.sqrt(2 * dt) * rng.standard_normal((J_EKS, p)) @ L.T
        theta = np.clip(theta, prior.lo, prior.hi)

        if verbose:
            print(f"      EKS {it+1:2d}/{N_EKS_ITER}  dt={dt:8.3g}  mean="
                  f"{np.array2string(theta.mean(0), precision=3)}  spread="
                  f"{np.array2string(theta.std(0), precision=3)}", flush=True)
    return np.stack(design), np.stack(targets)      # (n_iter, J, p), (n_iter, J, d)


class FastGP:
    def __init__(self, gps, xm, xs, ym, ys):
        self.xm, self.xs, self.ym, self.ys = xm, xs, ym, ys
        self.Xtr = gps[0].X_train_
        self.amp = np.array([g.kernel_.k1.k1.constant_value for g in gps])
        ls = np.array([np.atleast_1d(g.kernel_.k1.k2.length_scale) for g in gps])
        self.ls = np.repeat(ls, self.Xtr.shape[1], 1) if ls.shape[1] == 1 else ls
        self.noise = np.array([g.kernel_.k2.noise_level for g in gps])
        self.alpha = np.stack([g.alpha_.ravel() for g in gps], 1)
        self.Xs = self.Xtr[None] / self.ls[:, None, :]
        eye = np.eye(len(self.Xtr))
        self.Linv = np.stack([solve_triangular(g.L_, eye, lower=True) for g in gps])
        # LATENT predictive variance: amp - k^T K^-1 k, WITHOUT the nugget.
        # The GP emulates the mean map theta -> Gbar(theta); its training
        # targets are single evaluations Gbar + eta with eta ~ N(0, Gamma), and
        # the nugget absorbs eta during fitting.  But the likelihood already
        # carries the observation's own Gamma explicitly, so adding the nugget
        # back into the predictive variance -- which sklearn's predict() does,
        # and which the earlier prior-design baseline harmlessly inherited
        # because its nugget was Gamma/200 -- would count Gamma twice here,
        # where the nugget is the FULL Gamma.  Near the design that inflates
        # the likelihood covariance to ~2*Gamma and every CES posterior width
        # by ~sqrt(2), a systematic handicap invisible in any single plot.
        self.pv = self.amp

    def predict(self, Xp):
        X = (Xp - self.xm) / self.xs
        d = (X[None] / self.ls[:, None, :])[:, :, None, :] - self.Xs[:, None, :, :]
        r = np.sqrt(np.einsum("omnd,omnd->omn", d, d)); s = np.sqrt(5.) * r
        Kx = self.amp[:, None, None] * (1 + s + s * s / 3) * np.exp(-s)
        m = np.einsum("omn,no->mo", Kx, self.alpha)
        v = np.matmul(self.Linv, Kx.transpose(0, 2, 1))
        var = np.clip((self.pv[:, None] - np.einsum("onm,onm->om", v, v)).T, 1e-12, None)
        return m * self.ys + self.ym, var * self.ys ** 2


def fit_gp(X, Y, Gamma, n_rep):
    """One GP per output feature.

    The nugget is Gamma/n_rep, the uncertainty of the training TARGET.  Under CES
    each design point is a single forward evaluation, so n_rep is 1 and the
    nugget is the full observational covariance.  Setting it to the value
    appropriate for a 200-replicate mean instead -- as the earlier prior-design
    baseline in this project correctly did, because its targets WERE such means
    -- would be smaller by that factor here and would make the emulator
    interpolate single-trajectory noise.

    The reported predictive variance is that of the LATENT mean map, nugget
    excluded; see FastGP for why anything else double-counts Gamma.
    """
    xm, xs = X.mean(0), X.std(0) + 1e-12
    ym, ys = Y.mean(0), Y.std(0) + 1e-12
    nug = np.diag(Gamma) / n_rep / ys ** 2
    gps, flat = [], []
    for o in range(Y.shape[1]):
        k = (ConstantKernel(1., (1e-4, 1e4))
             * Matern(np.ones(X.shape[1]), (1e-2, 1e3), nu=2.5)
             + WhiteKernel(max(nug[o], 1e-10), noise_level_bounds="fixed"))
        g = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=3,
                                     random_state=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            g.fit((X - xm) / xs, (Y[:, o] - ym[o]) / ys[o])
        # Amplitude driven to its floor means the GP found no signal in this
        # output over the design: all of its variation is nugget.  Worth counting
        # rather than silencing, because it is the signature of a design so tight
        # that the feature no longer discriminates -- which is a statement about
        # this observation's identifiability, not a fitting problem to tune away.
        if g.kernel_.k1.k1.constant_value <= 1.01e-4:
            flat.append(o)
        gps.append(g)
    if flat:
        print(f"      GP: features {flat} carry no signal over the design "
              f"(amplitude at floor)", flush=True)
    return FastGP(gps, xm, xs, ym, ys)


class Posterior:
    def __init__(self, gp, Gamma, prior):
        self.gp, self.G, self.prior = gp, Gamma, prior
        self.eye = np.eye(len(Gamma))

    def set_obs(self, y): self.y = y

    def __call__(self, X):
        X = np.atleast_2d(X); out = np.full(len(X), -np.inf)
        lp = self.prior.logpdf(X); ok = np.isfinite(lp)
        if not ok.any(): return out
        mu, var = self.gp.predict(X[ok])
        r = self.y[None] - mu
        C = self.G[None] + var[:, :, None] * self.eye[None]
        q = np.einsum("mo,mo->m", r, np.linalg.solve(C, r[:, :, None])[:, :, 0])
        _, ld = np.linalg.slogdet(C)
        out[ok] = -0.5 * (q + ld) + lp[ok]
        return out


def sample_posterior(post, y, prior, ensemble, rng):
    """MCMC over the emulator, initialised from the EKS ensemble.

    Not from the prior.  A GP trained on the last EKS iteration is informative
    only near that ensemble; everywhere else its predictive variance dominates
    the likelihood covariance and the surface is flat.  Walkers started from the
    prior would spend the burn-in wandering that flat region, and the chain would
    report the emulator's ignorance rather than the posterior.  CES starts its
    chain at the EKS mean for the same reason.
    """
    post.set_obs(y)
    idx = rng.choice(len(ensemble), N_WALKERS, replace=len(ensemble) < N_WALKERS)
    # Jitter, then clip strictly inside the box.  The jitter is not cosmetic:
    # drawing with replacement (ensemble smaller than the walker count) or EKS
    # clipping can put two walkers at the SAME point, and the snooker move then
    # divides by the norm of their difference -- 0/0, a NaN proposal, and emcee
    # aborts the whole chain.  1e-6 of the box is invisible at posterior scale.
    span = prior.hi - prior.lo
    p0 = ensemble[idx] + 1e-6 * span * rng.standard_normal(ensemble[idx].shape)
    p0 = np.clip(p0, prior.lo + 1e-9 * span, prior.hi - 1e-9 * span)
    s = emcee.EnsembleSampler(N_WALKERS, p0.shape[1], post, vectorize=True,
                              moves=[(emcee.moves.DEMove(), .8),
                                     (emcee.moves.DESnookerMove(), .2)])
    st = s.run_mcmc(p0, N_BURN, progress=False, skip_initial_state_check=True)
    s.reset(); s.run_mcmc(st, N_PROD, progress=False, skip_initial_state_check=True)
    try:
        tau = float(np.max(s.get_autocorr_time(quiet=True)))
    except Exception:
        tau = float("nan")
    return (s.get_chain(flat=True, thin=N_THIN),
            float(np.mean(s.acceptance_fraction)), tau)


def select_design(design, targets, mode, max_pts=N_DESIGN_MAX):
    """Which EKS evaluations the emulator trains on.

    CES itself trains on the LAST iteration only (its Section 5.2), and that is
    what mode="last" does.  It is not the default, because a conjugate check --
    linear forward map, Gaussian prior, posterior known in closed form -- shows
    the choice failing in our setting: the last ensemble spans only the
    posterior core, the emulator's latent variance reaches the size of Gamma
    within two to three posterior standard deviations of it, and the flattened
    likelihood there lets posterior mass leak toward the prior.  Measured on the
    conjugate problem, the chain's standard deviation comes out 3--4x the
    analytic value with the mean pulled toward the prior; training on the full
    EKS trajectory instead, stratified-subsampled to max_pts, reproduces the
    analytic posterior to 0.2 standard deviations in the mean and 2% in the
    width.  The full trajectory spans prior to posterior, so the emulator is
    informed everywhere the chain can reach, at zero additional forward cost.

    This deviation FAVOURS the baseline and is recorded in the output; "last"
    is kept as an ablation so the cost of CES's own choice can be reported
    rather than asserted.
    """
    if mode == "last":
        return design[-1], targets[-1]
    n_it, J, _ = design.shape
    per = np.linspace(0, J - 1, max(1, max_pts // n_it)).astype(int)
    return (design[:, per].reshape(-1, design.shape[2]),
            targets[:, per].reshape(-1, targets.shape[2]))


def observed_rows(root, tindex, te_ids, n_truth, rng):
    """One held-out theta and one of its stored trajectories, spread over the split.

    Held-out rather than arbitrary because the flow must not have seen it; spread
    across the test split rather than clustered because a single truth cannot
    show whether the two methods agree in general or only at one point in the
    prior.  Extending this count is the outstanding item on the faithfulness
    check recorded in the revision.
    """
    ids = np.array(sorted(te_ids))
    picks = ids[np.linspace(0, len(ids) - 1, n_truth).astype(int)]
    return [(int(ti), int(rng.choice(np.where(tindex == ti)[0]))) for ti in picks]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--system", choices=["L63", "L96"], required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--window", type=int, required=True, help="T in manuscript steps")
    p.add_argument("--dt", type=int, default=1, help="sampling step of the observation")
    p.add_argument("--n-truth", type=int, default=8)
    p.add_argument("--variant", default="ces",
                   help="label for an ablation; becomes a filename infix and a "
                        "report group, so e.g. --design last --variant lastdesign "
                        "cannot overwrite or merge into the main run")
    p.add_argument("--design", choices=["all", "last"], default="all",
                   help="EKS iterations the emulator trains on; see select_design "
                        "for why the default deviates from CES's own choice")
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "."))
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR", "./runs"))
    a = p.parse_args()
    for d, nm in ((a.data_dir, "DATA_DIR"), (a.run_dir, "RUN_DIR")):
        if not os.path.isdir(d):
            sys.exit(f"{nm} does not exist: {d}\nDid you forget:  source ./config.sh")

    root = f"{a.data_dir}/{a.dataset}"
    stem = f"{a.run_dir}/ces_{a.system}_{a.dataset}" + \
           ("" if a.variant == "ces" else f"_{a.variant}") + f"_T{a.window}"
    rng = np.random.default_rng(SEED)
    prior = PRIOR_OF(root)
    theta, tindex, man = data_io.theta_targets(root)
    _, _, te_ids = data_io.split_by_theta(len(theta))
    picks = observed_rows(root, tindex, te_ids, a.n_truth, rng)
    variables, features = OBS_OF[a.system]

    print(f"{a.system} {a.dataset}  T={a.window} dt={a.dt}  "
          f"{len(picks)} held-out observations", flush=True)
    print("estimating Gamma_obs from forward-model runs, as CES does", flush=True)
    Gamma, _ = simulate_summaries.gamma_obs(a.window, a.system, rng, prior,
                                            stride=a.dt)
    print(f"  sqrt(diag) = {np.array2string(np.sqrt(np.diag(Gamma)), precision=4)}",
          flush=True)

    results = []
    for ti, row in picks:
        # The observation is a STORED trajectory, so the flow can be conditioned
        # on the very same row through data_io rather than on a separate draw.
        y_obs = data_io.load_conditioning(root, a.system, variables, a.window,
                                          a.dt, features,
                                          rows=np.array([row]))[0, 0]
        print(f"\n=== theta {np.array2string(theta[ti], precision=3)}  "
              f"(index {ti}, row {row}) ===", flush=True)
        t0 = time.time()
        design, targets = eks(y_obs, Gamma, prior, a.window, a.system, rng,
                              stride=a.dt)
        t_eks = time.time() - t0

        Xd, Yd = select_design(design, targets, a.design)
        gp = fit_gp(Xd, Yd, Gamma, EKS_N_REP)
        post = Posterior(gp, Gamma, prior)
        smp, acc, tau = sample_posterior(post, y_obs, prior, design[-1], rng)

        rec = dict(theta_index=ti, row=row, truth=theta[ti].tolist(),
                   window=a.window, dt=a.dt, system=a.system, dataset=a.dataset,
                   variables=variables, features=features,
                   design=a.design, n_design=int(len(Xd)), variant=a.variant,
                   eks_time_s=t_eks, n_forward=J_EKS * N_EKS_ITER,
                   acceptance=acc, autocorr=tau,
                   post_mean=smp.mean(0).tolist(), post_sd=smp.std(0).tolist())
        results.append(rec)
        np.savez_compressed(
            f"{stem}_theta{ti}.npz",
            ces_samples=smp.astype(np.float32), variant=a.variant,
            design_mode=a.design,
            eks_design=design.astype(np.float32),
            eks_targets=targets.astype(np.float32),
            truth=theta[ti], y_obs=y_obs, Gamma=Gamma,
            theta_index=ti, row=row, window=a.window, dt=a.dt,
            dataset=a.dataset, system=a.system)
        print(f"  CES mean {np.array2string(smp.mean(0), precision=3)} "
              f"sd {np.array2string(smp.std(0), precision=3)}  "
              f"acc={acc:.2f} tau={tau:.0f}  (EKS {t_eks/60:.1f} min)", flush=True)
        json.dump(results, open(f"{stem}.json", "w"), indent=2)
    print(f"\n-> {stem}.json")
    print("next:  python flow_posterior.py --ces-samples <npz> --features temporal ...")


if __name__ == "__main__":
    main()
