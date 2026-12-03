#!/usr/bin/env python
"""
Report the CES comparison in the terms CES itself reports.

R^2 across held-out parameter values is our metric, and it is the wrong one here.
CES delivers a posterior for ONE observation and is not amortized, so scoring it
by an average over many truths imposes a question the method was never built to
answer, and the answer would be dominated by how expensive it is to repeat rather
than by how good any single posterior is.  What CES reports, and what this script
reports, is per-observation: where the posterior sits relative to the truth, how
wide it is, and whether the truth falls inside its intervals.

Four quantities per parameter, per observation:

  bias / sd   posterior mean minus truth, in units of the posterior's own
              standard deviation.  Dimensionless, so it can be averaged across
              parameters on different scales, and it separates the two ways a
              posterior can be wrong: |bias/sd| large with small sd is
              overconfidence, small bias with large sd is honest ignorance.
  sd          posterior width in physical units -- the sharpness of the answer.
  inside 90   whether the truth falls in the central 90% credible interval.
              Averaged over observations this estimates coverage, which is the
              only check that a sharp posterior is not merely a confident one.
  log score   log posterior density at the truth, by Gaussian kernel estimate.
              Rewards sharpness and calibration together, so a method cannot win
              it by being either vague or overconfident.

Usage:
    python ces_report.py --run-dir $RUN_DIR
    python ces_report.py --run-dir $RUN_DIR --out $RUN_DIR/ces_report.txt
"""
import argparse, glob, os, sys
import numpy as np

NAMES = {3: ["rho", "sigma", "beta"], 4: ["F", "h", "c", "b"],
         6: ["F", "h", "c", "b", "hc/b", "cb"]}


def with_composites(x):
    """Append hc/b and c*b as columns, for samples (n, 4) or a truth (4,).

    The slow Lorenz-96 equation sees the fast variables only through hc/b, so
    the composite is the quantity an observer of X can hope to identify, and
    a posterior that is wide on c and b individually may still be tight on it.
    The composite of each draw is taken, never the composite of the means.
    """
    x = np.asarray(x, float)
    if x.shape[-1] != 4:
        return x
    h, c, b = x[..., 1], x[..., 2], x[..., 3]
    return np.concatenate([x, (h * c / b)[..., None], (c * b)[..., None]], axis=-1)


def log_score(samples, truth, n_ref=4000):
    """Log density at the truth, Gaussian KDE with Scott's bandwidth.

    Done per parameter rather than jointly: in three or four dimensions a KDE
    from a correlated MCMC chain is unreliable, and the marginal score is what
    can be compared parameter by parameter alongside the other three columns.
    """
    out = []
    for i in range(samples.shape[1]):
        s = samples[:, i]
        if len(s) > n_ref:
            s = s[np.linspace(0, len(s) - 1, n_ref).astype(int)]
        h = 1.06 * (s.std() + 1e-12) * len(s) ** (-0.2)
        z = (truth[i] - s) / h
        m = -0.5 * z ** 2
        out.append(float(np.log(np.exp(m - m.max()).mean()) + m.max()
                         - np.log(h * np.sqrt(2 * np.pi))))
    return np.array(out)


def stats(samples, truth):
    mean, sd = samples.mean(0), samples.std(0)
    lo, hi = np.percentile(samples, [5, 95], axis=0)
    return dict(bias_sd=(mean - truth) / np.maximum(sd, 1e-12),
                sd=sd, inside=((truth >= lo) & (truth <= hi)).astype(float),
                logscore=log_score(samples, truth))


def collect(run_dir):
    """Group paired files by the flow configuration they compare against."""
    groups = {}
    for f in sorted(glob.glob(f"{run_dir}/ces_*_flow_*.npz")):
        d = np.load(f, allow_pickle=True)
        variant = str(d["variant"]) if "variant" in d.files else "ces"
        key = (str(d["dataset"]), variant, str(d["flow_variables"]),
               str(d["flow_features"]), int(d["flow_T"]), int(d["flow_dt"]))
        groups.setdefault(key, []).append(
            (with_composites(d["truth"]), with_composites(d["ces_samples"]),
             with_composites(d["flow_samples"]), os.path.basename(f)))
    return groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR", "./runs"))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if not os.path.isdir(a.run_dir):
        sys.exit(f"RUN_DIR does not exist: {a.run_dir}\n"
                 f"Did you forget:  source ./config.sh")

    groups = collect(a.run_dir)
    if not groups:
        sys.exit(f"no paired files in {a.run_dir}.\n"
                 f"  ces_run.py writes ces_*.npz; flow_posterior.py pairs them.")

    L = []
    def w(s=""): L.append(s)

    w(f"{sum(len(v) for v in groups.values())} paired posteriors, "
      f"{len(groups)} flow configurations")
    w("Per-observation statistics; no R^2.  bias/sd is signed and dimensionless,")
    w("sd is in physical units, coverage is of the central 90% interval, and the")
    w("log score is the marginal log density at the truth (higher is better).")

    for key, items in sorted(groups.items()):
        dataset, variant, variables, features, T, dt = key
        names = NAMES[len(items[0][0])]
        w()
        lab = "CES" if variant == "ces" else f"CES[{variant}]"
        w(f"===== {dataset}   {lab}   flow: {variables}/{features} T={T} dt={dt} "
          f"   n={len(items)} observations =====")
        acc = {m: {k: [] for k in ("bias_sd", "sd", "inside", "logscore")}
               for m in ("CES", "flow")}
        for truth, ces, flow, _ in items:
            for m, s in (("CES", ces), ("flow", flow)):
                st = stats(np.asarray(s, float), np.asarray(truth, float))
                for k in st:
                    acc[m][k].append(st[k])

        hdr = "".join(f"{n:>11}" for n in names)
        for k, lab, agg in (("bias_sd", "|bias| / sd", lambda v: np.abs(v).mean(0)),
                            ("sd",      "posterior sd", lambda v: np.mean(v, 0)),
                            ("inside",  "coverage 90%", lambda v: np.mean(v, 0)),
                            ("logscore","log score",    lambda v: np.mean(v, 0))):
            w(f"  {lab:<14}{'':<6}{hdr}")
            for m in ("CES", "flow"):
                v = agg(np.stack(acc[m][k]))
                w(f"    {m:<12}{'':<6}" + "".join(f"{x:>11.3f}" for x in v))

        w("  per observation, |bias| / sd:")
        w(f"    {'truth':<28}" + "".join(f"{n+' C':>9}{n+' F':>9}" for n in names))
        for truth, ces, flow, _ in items:
            bc = np.abs(stats(np.asarray(ces, float), np.asarray(truth, float))["bias_sd"])
            bf = np.abs(stats(np.asarray(flow, float), np.asarray(truth, float))["bias_sd"])
            t = "(" + ", ".join(f"{x:.2f}" for x in truth[:4]) + ")"
            w(f"    {t:<28}" + "".join(f"{c:>9.2f}{f:>9.2f}" for c, f in zip(bc, bf)))

    txt = "\n".join(L)
    print(txt)
    out = a.out or f"{a.run_dir}/ces_report.txt"
    open(out, "w").write(txt + "\n")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
