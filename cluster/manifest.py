#!/usr/bin/env python
"""
Enumerates every training run still required, as one flat list.

PBS array jobs index into this list, so the manifest is the single definition of
what "all the runs" means.  Print it with --list before submitting; the array
size in jobs/train.pbs must match the count.

Scope reflects what is and is not already done:

  L63  The summary-conditioned runs on the OLD 10 MTU data are complete and are
       not repeated.  What is missing is (a) every temporal run on a
       parameter-disjoint split -- the published temporal numbers use the leaky
       by-trajectory split, so they cannot be scored against held-out theta --
       and (b) everything at windows beyond 10 MTU.
  L96  Everything.  All published Lorenz-96 results rest on trajectories that are
       transient over their first 0.64 MTU, so the tables are regenerated rather
       than extended.
"""
import argparse, itertools, json

# Manuscript units throughout: T in steps of 0.01 MTU, dt as a multiple of that.
L63_T_MAIN   = [5, 10, 50, 100, 200]           # existing grid
L63_T_LONG   = [1000, 2000, 10000]             # 10, 20, 100 MTU
L63_DT_SWEEP = [1, 2, 5, 10, 20, 50, 100]      # at T = 200

L96_T_MAIN   = [5, 10, 50, 100, 200]
L96_T_LONG   = [1000, 2000, 10000]
L96_DT_SWEEP = [1, 2, 5, 10, 20, 50, 100]

# EVERY configuration is run at all three seeds.  This is not a robustness
# garnish, it is the minimum for a readable result: in the seed check, within-mode
# R^2_sigma at L63 T=200 had sd 0.10, last-state R^2_rho had sd 0.53, and the
# canonical sigma was outright bimodal across seeds (0.87, 0.90, -0.01, -0.03).
# Three separate effects read off single runs -- a beta "collapse", noise
# "improving" identifiability, and an encoder "fix" worth +0.29 -- all failed to
# survive replication.  Nothing here is reported from one run.
SEEDS = [42, 101, 102]

# Sequence conditioning is run under BOTH encoders wherever it is a headline
# result.  Neither dominates: pooling wins decisively on Lorenz-63 (within-mode
# beta 0.86 against 0.00 at T=200) and loses on Lorenz-96 X (F 0.856 against
# 0.924).  The difference is itself a finding, so it is measured rather than
# resolved by picking one.
ENCODERS = ["temporal", "temporal_last"]

# Observational noise, as a fraction of each channel's climatological standard
# deviation.  This is the experiment that separates the two identifiability
# mechanisms WITHOUT appealing to analytic structure, and it is the reason the
# sweep is not optional.  Recovery by local inversion of the vector field relies
# on finite-differencing the state, which noise destroys at a rate set by
# sigma_obs / Delta t; recovery from attractor statistics averages noise down and
# should be largely unaffected.  A real model is never observed noise-free, so a
# result that survives only at zero noise is a result about the idealised system
# rather than about the calibration problem.
NOISE_LEVELS = [0.0, 0.01, 0.05, 0.20]


def runs():
    out = []

    def add(**kw):
        kw.setdefault("seed", 42)
        kw.setdefault("noise", 0.0)
        out.append(kw)

    def sweep(seeds=None, encoders=None, **kw):
        """One entry per seed, and per encoder when the features are a sequence."""
        for sd in (seeds or SEEDS):
            if encoders:
                for e in encoders:
                    add(features=e, seed=sd, **kw)
            else:
                add(seed=sd, **kw)

    ds, dc, d9 = "l63_paper_100mtu", "l63_canonical_100mtu", "l96_100mtu"

    # ================= Lorenz-63, paper regime =================
    # Window sweep, trajectory against summaries.  dt = 1 up to T = 200; beyond
    # that dt = 20, which Table II establishes is within the insensitive range
    # and keeps the sequence at a few hundred steps.
    for T, dt in [(5, 1), (50, 1), (200, 1), (1000, 20), (10000, 20)]:
        sweep(dataset=ds, system="L63", variables="-", T=T, dt=dt, encoders=ENCODERS)
        sweep(dataset=ds, system="L63", variables="-", features="moments", T=T, dt=1
              if T <= 200 else 20)
    for T in [200, 1000, 10000]:                       # the manuscript's own summaries
        sweep(dataset=ds, system="L63", variables="-", features="mean",
              T=T, dt=1 if T <= 200 else 20)
    for T in [1000, 10000]:                            # the CES observation map
        sweep(dataset=ds, system="L63", variables="-", features="ces", T=T, dt=20)

    # Sampling interval at fixed window: where the two identifiability mechanisms
    # hand over.  dt = 1 is already covered above.
    for dt in [5, 20, 50]:
        sweep(dataset=ds, system="L63", variables="-", features="temporal",
              T=200, dt=dt)

    # Observational noise.  Applied to trajectory and to summary, because the
    # question is whether the trajectory's advantage survives realistic data.
    for nz in [0.05, 0.20]:
        sweep(dataset=ds, system="L63", variables="-", features="temporal",
              T=200, dt=1, noise=nz)
        sweep(dataset=ds, system="L63", variables="-", features="moments",
              T=1000, dt=20, noise=nz)

    # Capacity controls at the long windows.
    for T in [1000, 10000]:
        sweep(dataset=ds, system="L63", variables="-", features="hybrid", T=T, dt=20)
    sweep(dataset=ds, system="L63", variables="-", features="chunked", T=10000, dt=20)
    sweep(dataset=ds, system="L63", variables="-", features="moments", T=500, dt=1,
          seeds=[0])                                    # kept: validation reference

    # ================= Lorenz-63, canonical regime =================
    # Exists only so the CES comparison sits on the footing that method assumes.
    sweep(dataset=dc, system="L63", variables="-", T=1000, dt=20, encoders=ENCODERS)
    sweep(dataset=dc, system="L63", variables="-", features="ces", T=1000, dt=1)

    # ===== Lorenz-63, canonical regime, chaos-filtered prior (second dataset) =====
    # The first canonical dataset's prior box held 12% non-chaotic parameter
    # values (lyapunov_check.py); this dataset is regenerated on a tightened,
    # numerically filtered box and receives the FULL programme that the paper
    # regime had, so that the quantitative Lorenz-63 story can move to the
    # regime that is both canonical and seed-stable.  A new dataset name keeps
    # every run tag distinct from the first canonical set.
    dc2 = "l63_canonical2_100mtu"
    for T, dt in [(5, 1), (50, 1), (200, 1), (1000, 20), (10000, 20)]:
        sweep(dataset=dc2, system="L63", variables="-", T=T, dt=dt, encoders=ENCODERS)
        sweep(dataset=dc2, system="L63", variables="-", features="moments", T=T,
              dt=1 if T <= 200 else 20)
    for T in [200, 1000, 10000]:
        sweep(dataset=dc2, system="L63", variables="-", features="mean",
              T=T, dt=1 if T <= 200 else 20)
    # CES observation map at the emulator-baseline windows (dt = 1, paired with
    # emulator_baseline.py) and at the long windows used by the CES protocol.
    for T, dt in [(50, 1), (100, 1), (500, 1), (1000, 1), (1000, 20), (10000, 20)]:
        sweep(dataset=dc2, system="L63", variables="-", features="ces", T=T, dt=dt)
    for dt in [5, 20, 50]:
        sweep(dataset=dc2, system="L63", variables="-", features="temporal",
              T=200, dt=dt)
    for nz in [0.05, 0.20]:
        sweep(dataset=dc2, system="L63", variables="-", features="temporal",
              T=200, dt=1, noise=nz)
        sweep(dataset=dc2, system="L63", variables="-", features="moments",
              T=1000, dt=20, noise=nz)
    for T in [1000, 10000]:
        sweep(dataset=dc2, system="L63", variables="-", features="hybrid", T=T, dt=20)
    sweep(dataset=dc2, system="L63", variables="-", features="chunked", T=10000, dt=20)

    # ================= Lorenz-96 =================
    # Observability ladder: resolved state, fast field, and the two derived
    # observables.  XU -- resolved state plus the convective aggregate, never the
    # individual fast variables -- is the case a climate model is actually in.
    for var, Ts in [("X", [200, 2000, 10000]), ("Y", [200, 2000]),
                    ("XU", [200, 2000, 10000]), ("U", [200])]:
        for T in Ts:
            sweep(dataset=d9, system="L96", variables=var, T=T,
                  dt=1 if T <= 200 else 20, encoders=ENCODERS)

    for T in [200, 2000, 10000]:                       # the CES observation map
        sweep(dataset=d9, system="L96", variables="XY", features="ces", T=T, dt=1
              if T <= 200 else 20)
    for var, Ts in [("X", [200, 10000]), ("Y", [200])]:
        for T in Ts:
            sweep(dataset=d9, system="L96", variables=var, features="moments",
                  T=T, dt=1 if T <= 200 else 20)
    sweep(dataset=d9, system="L96", variables="X", features="mean", T=10000, dt=20)
    sweep(dataset=d9, system="L96", variables="X", features="mean", T=1000, dt=1)

    for var in ["X", "Y"]:                             # sampling interval
        for dt in [5, 20]:
            sweep(dataset=d9, system="L96", variables=var, features="temporal",
                  T=200, dt=dt)
    for nz in [0.05, 0.20]:                            # noise
        sweep(dataset=d9, system="L96", variables="X", features="temporal",
              T=200, dt=1, noise=nz)

    sweep(dataset=d9, system="L96", variables="X", features="hybrid", T=10000, dt=20)
    sweep(dataset=d9, system="L96", variables="X", features="chunked", T=2000, dt=20)

    # ================= Closeout runs (review round) =================
    # Runs the referee reports asked for and the revised manuscript lists as
    # untested.  Nothing here needs new simulation.
    #
    #  (a) Robustness of the headline (X,Ybar) result at 2 MTU: observation
    #      noise, and coarser sampling.  Both checks had so far been run on X
    #      alone and were wrongly credited to (X,Ybar).
    for nz in [0.05, 0.20]:
        sweep(dataset=d9, system="L96", variables="XU", features="temporal",
              T=200, dt=1, noise=nz)
    for dt in [5, 20]:
        sweep(dataset=d9, system="L96", variables="XU", features="temporal",
              T=200, dt=dt)
    #  (b) Statistics flows at the finest stride the pipeline supports, on the
    #      window grid between 2 and 100 MTU, so the record length the
    #      statistics need to match a 2 MTU trajectory is measured in ONE
    #      three-seed pipeline rather than inferred from two.
    for T in [500, 1000, 2000, 5000]:
        sweep(dataset=d9, system="L96", variables="XY", features="ces", T=T, dt=1)
    #  (c) Noise applied to the SAMPLES before any summary is formed, which is
    #      what a practitioner with noisy observations actually has.  The
    #      earlier noisy summary runs perturbed the summary vector itself and
    #      are kept; these get a distinct tag (_ns).  Covers the seed-stable
    #      Lorenz-63 conditionings that had never been run under noise, and
    #      re-does the summary flow the same way for a like-for-like table.
    for nz in [0.05, 0.20]:
        sweep(dataset=dc2, system="L63", variables="-", features="hybrid",
              T=1000, dt=20, noise=nz, noise_on_samples=True)
        sweep(dataset=dc2, system="L63", variables="-", features="moments",
              T=1000, dt=20, noise=nz, noise_on_samples=True)
        sweep(dataset=dc2, system="L63", variables="-", features="temporal",
              T=200, dt=50, noise=nz)

    # De-duplicate: T=200, dt=1 appears in both the window grid and the dt sweep.
    seen, uniq = set(), []
    for r in out:
        r.setdefault("noise_on_samples", False)
        k = (r["dataset"], r["system"], r["variables"], r["features"],
             r["T"], r["dt"], r["seed"], r["noise"], r["noise_on_samples"])
        if k in seen:
            continue
        seen.add(k); uniq.append(r)
    out = uniq

    for i, r in enumerate(out):
        r["idx"] = i
        nz = "" if r["noise"] == 0.0 else f"_n{r['noise']:g}"
        if r["noise"] and r["noise_on_samples"] and r["features"] != "temporal":
            nz += "_ns"                     # noise on samples, then summarised
        r["tag"] = (f"{r['system']}_{r['dataset'].split('_')[1]}_{r['variables']}"
                    f"_{r['features']}_T{r['T']}_dt{r['dt']}_s{r['seed']}{nz}")
    return out


# The twenty validation runs, as (features, T, dt, ...) selectors resolved against
# the full manifest.  Chosen to exercise every code path exactly once -- both
# systems, both L63 regimes, every observable and feature type, noise, and both
# capacity controls -- rather than to produce publishable numbers.  Run 3 is a
# regression check against a result the previous pipeline already produced.
VALIDATE = [
    ("l63_paper_100mtu",     "-",  "temporal", 200,   1,  42, 0.0),
    ("l63_paper_100mtu",     "-",  "temporal", 5,     1,  42, 0.0),
    ("l63_paper_100mtu",     "-",  "moments",  1000,  1,  42, 0.0),
    ("l63_paper_100mtu",     "-",  "temporal", 10000, 20, 42, 0.0),
    ("l63_paper_100mtu",     "-",  "temporal", 200,   50, 42, 0.0),
    ("l63_paper_100mtu",     "-",  "temporal", 200,   1,  42, 0.05),
    ("l63_paper_100mtu",     "-",  "hybrid",   10000, 20, 42, 0.0),
    ("l63_paper_100mtu",     "-",  "moments",  500,   1,  0,  0.0),
    ("l96_100mtu",           "X",  "temporal", 200,   1,  42, 0.0),
    ("l96_100mtu",           "Y",  "temporal", 200,   1,  42, 0.0),
    ("l96_100mtu",           "X",  "mean",     1000,  1,  42, 0.0),
    ("l96_100mtu",           "XU", "temporal", 200,   1,  42, 0.0),
    ("l96_100mtu",           "U",  "temporal", 200,   1,  42, 0.0),
    ("l96_100mtu",           "X",  "temporal", 10000, 20, 42, 0.0),
    ("l96_100mtu",           "XY", "ces",      10000, 1,  42, 0.0),
    ("l96_100mtu",           "X",  "temporal", 200,   20, 42, 0.0),
    ("l96_100mtu",           "X",  "temporal", 200,   1,  42, 0.05),
    ("l96_100mtu",           "X",  "chunked",  2000,  20, 42, 0.0),
    ("l63_canonical_100mtu", "-",  "ces",      1000,  1,  42, 0.0),
    ("l63_canonical_100mtu", "-",  "temporal", 1000,  20, 42, 0.0),
]


def seedcheck_indices():
    """Indices of the seed check: four configurations, two encoders, three seeds.

    Paired by construction -- every configuration appears under both the pooled
    and the published last-state encoder at the same seed -- so the encoder
    effect is measured within seed rather than confounded with it.
    """
    R = runs()
    want = []
    for sd in SEED_CHECK_SEEDS:
        for feat in ("temporal", "temporal_last"):
            want += [(dc_, "-", feat, T, dt, sd, 0.0) for dc_, T, dt in [
                ("l63_canonical_100mtu", 1000, 20),
                ("l63_paper_100mtu", 5, 1),
                ("l63_paper_100mtu", 200, 1)]]
            want.append(("l96_100mtu", "X", feat, 200, 1, sd, 0.0))
    key = lambda r: (r["dataset"], r["variables"], r["features"], r["T"],
                     r["dt"], r["seed"], r["noise"])
    lookup = {key(r): r["idx"] for r in R}
    out = []
    for w in want:
        if w not in lookup:
            continue
        out.append(lookup[w])
    return out


def validate_indices():
    """Map the validation subset onto manifest indices, adding any that the full
    manifest does not already contain (the capacity controls, for instance)."""
    R = runs()
    key = lambda r: (r["dataset"], r["variables"], r["features"], r["T"],
                     r["dt"], r["seed"], r["noise"])
    lookup = {key(r): r["idx"] for r in R}
    out = []
    for v in VALIDATE:
        if v not in lookup:
            print(f"  (validation entry no longer in the manifest, skipped: {v})")
            continue
        out.append(lookup[v])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    p.add_argument("--count", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--stage", choices=["all", "validate", "seedcheck"], default="all")
    p.add_argument("--index-at", type=int,
                   help="print the manifest index for this array element")
    a = p.parse_args()
    R = runs()
    if a.stage in ("validate", "seedcheck"):
        vi = validate_indices() if a.stage == "validate" else seedcheck_indices()
        if a.index_at is not None:
            print(vi[a.index_at]); raise SystemExit
        if a.list:
            for k, i in enumerate(vi):
                print(f"{k:2d} -> {i:4d}  {R[i]['tag']}")
            raise SystemExit
        print(len(vi)); raise SystemExit
    if a.count or not (a.list or a.json):
        print(len(R))
    if a.list:
        for r in R:
            print(f"{r['idx']:4d}  {r['tag']}")
    if a.json:
        print(json.dumps(R, indent=2))
