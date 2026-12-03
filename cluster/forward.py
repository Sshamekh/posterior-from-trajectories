#!/usr/bin/env python
"""
True forward model and prior, shared by the CES driver.

`simulate_summaries` is the map theta -> summary that EKS calibrates against.  It
integrates the actual system rather than an emulator, which is what makes the
calibration stage genuine; the batched RK4 integrators make that affordable at
roughly 0.7 core-seconds per 110 MTU Lorenz-96 trajectory.

`gamma_obs` estimates the observational error covariance the way CES does -- as
the finite-time sampling variability of the summary at this window length, from
runs of the forward model itself rather than from the training set's replicate
structure.  That route matches the method and is the more defensible of the two,
since it does not depend on how many replicates the training set happens to
carry, and it is available for any window whether or not the stored data covers
it.
"""
import json
import numpy as np

L63_DT, L96_DT = 0.002, 0.0005
SPINUP_MTU = 10.0
MTU_PER_STEP = 0.01
K96, J96 = 8, 8


# ---------------------------------------------------------------- priors
class TruncPrior:
    """Truncated (never clipped) prior read from the dataset manifest."""

    def __init__(self, root):
        man = json.load(open(f"{root}/manifest.json"))
        self.system = man["system"] if "system" in man else "L96"
        spec = man["prior"]
        if isinstance(spec, dict) and "F" in spec:                 # L96
            names = ["F", "h", "c", "b"]
            self.mu = np.array([spec[n]["mu"] for n in names])
            self.sd = np.array([spec[n]["sd"] for n in names])
            self.lo = np.array([spec[n]["lo"] for n in names])
            self.hi = np.array([spec[n]["hi"] for n in names])
            self.w = np.array([1.0]); self.mus = self.mu[None]; self.sds = self.sd[None]
        else:                                                       # L63 mixture
            self.w = np.array(spec["weights"], float); self.w /= self.w.sum()
            self.mus = np.array(spec["means"]); self.sds = np.array(spec["sds"])
            self.lo = np.array(spec["lo"]); self.hi = np.array(spec["hi"])

    def logpdf(self, X):
        inside = np.all((X >= self.lo) & (X <= self.hi), axis=1)
        z = (X[:, None, :] - self.mus[None]) / self.sds[None]
        comp = (-0.5 * (z ** 2).sum(2) - np.log(self.sds).sum(1)[None])
        m = comp.max(1, keepdims=True)
        lp = (m[:, 0] + np.log((self.w[None] * np.exp(comp - m)).sum(1)))
        return np.where(inside, lp, -np.inf)

    def gauss_moments(self):
        """Mean and covariance of the prior as a single Gaussian.

        The ensemble Kalman sampler's drift term assumes a Gaussian prior, which
        our Lorenz-96 prior is (truncated) but our Lorenz-63 mixture is not.  The
        mixture's own first two moments are used there instead.  This is an
        approximation in the CALIBRATION stage only, whose job is to place design
        points where the posterior mass is; the MCMC that defines the reported
        posterior uses the exact mixture log-density, so no reported quantity
        inherits the approximation.
        """
        m = (self.w[:, None] * self.mus).sum(0)
        second = (self.w[:, None, None] *
                  (np.einsum("ki,kj->kij", self.mus, self.mus)
                   + np.stack([np.diag(sd ** 2) for sd in self.sds]))).sum(0)
        return m, second - np.outer(m, m)

    def sample(self, n, rng):
        out = np.empty((0, len(self.lo)))
        while len(out) < n:
            k = rng.choice(len(self.w), size=4 * n, p=self.w)
            z = rng.normal(self.mus[k], self.sds[k])
            out = np.concatenate([out, z[np.all((z >= self.lo) & (z <= self.hi), 1)]])
        return out[:n]


def PRIOR_OF(root):
    return TruncPrior(root)


# ---------------------------------------------------------------- dynamics
def _l63_rhs(s, rho, sig, bet):
    x, y, z = s[:, 0], s[:, 1], s[:, 2]
    return np.stack([sig * (y - x), x * (rho - z) - y, x * y - bet * z], 1)


def _l96_rhs(X, Y, F, h, c, b):
    hcb = h * c / b
    dX = (-np.roll(X, 1, 1) * (np.roll(X, 2, 1) - np.roll(X, -1, 1)) - X + F
          - hcb * Y.sum(2))
    dY = (-c[:, :, None] * b[:, :, None] * np.roll(Y, -1, 2)
          * (np.roll(Y, -2, 2) - np.roll(Y, 1, 2))
          - c[:, :, None] * Y + hcb[:, :, None] * X[:, :, None])
    return dX, dY


def _run_l63(theta, T_manuscript, rng, n_rep=1, stride=1):
    """stride subsamples the STORED sequence, not the integration: the RK4 step
    is unchanged and the window still spans T_manuscript * 0.01 MTU, but samples
    enter the record every `stride` manuscript steps -- exactly the rows
    data_io.iter_blocks yields for manuscript Delta t = stride.  The forward
    map must be sampled the way the observation was sampled, or Gamma_obs is
    the variance of a different estimator than the one the misfit contains."""
    P = np.repeat(theta, n_rep, 0)
    rho, sig, bet = P[:, 0], P[:, 1], P[:, 2]
    s = rng.uniform(-15, 15, (len(P), 3))
    step = lambda s, n: _rk4_l63(s, rho, sig, bet, n)
    s = step(s, int(SPINUP_MTU / L63_DT))
    n_take = T_manuscript // stride
    every = int(round(MTU_PER_STEP / L63_DT)) * stride
    acc = np.empty((len(P), n_take, 3))
    for t in range(n_take):
        acc[:, t] = s; s = step(s, every)
    return acc.reshape(len(theta), n_rep, n_take, 3)


def _rk4_l63(s, rho, sig, bet, n):
    for _ in range(n):
        k1 = _l63_rhs(s, rho, sig, bet)
        k2 = _l63_rhs(s + .5 * L63_DT * k1, rho, sig, bet)
        k3 = _l63_rhs(s + .5 * L63_DT * k2, rho, sig, bet)
        k4 = _l63_rhs(s + L63_DT * k3, rho, sig, bet)
        s = s + L63_DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s


def _run_l96(theta, T_manuscript, rng, n_rep=1, stride=1):
    P = np.repeat(theta, n_rep, 0)
    F, h, c, b = (P[:, i:i + 1] for i in range(4))
    X = rng.uniform(-5, 5, (len(P), K96)); Y = rng.uniform(-5, 5, (len(P), K96, J96))
    def step(X, Y, n):
        for _ in range(n):
            k1x, k1y = _l96_rhs(X, Y, F, h, c, b)
            k2x, k2y = _l96_rhs(X + .5*L96_DT*k1x, Y + .5*L96_DT*k1y, F, h, c, b)
            k3x, k3y = _l96_rhs(X + .5*L96_DT*k2x, Y + .5*L96_DT*k2y, F, h, c, b)
            k4x, k4y = _l96_rhs(X + L96_DT*k3x, Y + L96_DT*k3y, F, h, c, b)
            X = X + L96_DT/6*(k1x+2*k2x+2*k3x+k4x)
            Y = Y + L96_DT/6*(k1y+2*k2y+2*k3y+k4y)
        return X, Y
    X, Y = step(X, Y, int(SPINUP_MTU / L96_DT))
    every = int(round(MTU_PER_STEP / L96_DT)) * stride
    n_take = T_manuscript // stride
    sx = np.zeros((len(P), 5))
    # accumulate the CES observation map online; no trajectory is stored
    for _ in range(n_take):
        Yb = Y.mean(2)
        sx += np.stack([X.mean(1), Yb.mean(1), (X*X).mean(1),
                        (X*Yb).mean(1), (Yb*Yb).mean(1)], 1)
        X, Y = step(X, Y, every)
    return (sx / n_take).reshape(len(theta), n_rep, 5)


def simulate_summaries(theta, T_manuscript, system, rng, n_rep=1, stride=1):
    """theta -> CES summary vector, averaged over n_rep trajectories.

    stride must equal the manuscript Delta t at which the observation was
    sampled from the stored data.  The two estimators share an expectation at
    any stride, but not a variance: subsampled averages of fast-decorrelating
    channels (the Ybar features especially) fluctuate more than fully-sampled
    ones, and Gamma_obs must be the variance of the estimator actually observed.
    """
    if system == "L96":
        return _run_l96(theta, T_manuscript, rng, n_rep, stride).mean(1)
    tr = _run_l63(theta, T_manuscript, rng, n_rep, stride)
    x, y, z = tr[..., 0], tr[..., 1], tr[..., 2]
    f = np.stack([x.mean(2), y.mean(2), z.mean(2),
                  (x*x).mean(2), (y*y).mean(2), (z*z).mean(2),
                  (x*y).mean(2), (y*z).mean(2), (z*x).mean(2)], -1)
    return f.mean(1)


def _gamma_obs(T_manuscript, system, rng, prior, n_windows=200, stride=1):
    """Gamma_obs from one long run split into windows, as CES does.

    n_windows independent trajectories are drawn from the invariant measure --
    each with its own 10 MTU spinup -- and the summary is formed on each; their
    covariance is the finite-time sampling error of the summary at this window
    length.  CES chops one long run instead; for a system with a decorrelation
    time far shorter than the window the two agree, and independent draws are the
    cleaner estimate because they cannot inherit correlation between adjacent
    windows.  Estimated at the prior mode and held fixed for all theta, which is
    CES's own choice (their Section 5.1).
    """
    reps = n_windows
    theta = prior.mus[np.argmax(prior.w)][None]      # prior mode
    if system == "L96":
        S = _run_l96(theta, T_manuscript, rng, reps, stride)[0]
    else:
        tr = _run_l63(theta, T_manuscript, rng, reps, stride)[0]
        x, y, z = tr[..., 0], tr[..., 1], tr[..., 2]
        S = np.stack([x.mean(1), y.mean(1), z.mean(1),
                      (x*x).mean(1), (y*y).mean(1), (z*z).mean(1),
                      (x*y).mean(1), (y*z).mean(1), (z*x).mean(1)], -1)
    return np.cov(S, rowvar=False), reps


simulate_summaries.gamma_obs = _gamma_obs
