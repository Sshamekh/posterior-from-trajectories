#!/usr/bin/env python
"""
Figures for the revised manuscript that are not CES overlays.

Everything here is drawn from files the pipeline already writes, so nothing is
retrained or re-sampled:

  recovery   posterior mean against truth on the held-out split, Lorenz-96 at
             2 MTU, X-only against (X,Ybar), for F, h, c, b, hc/b and cb.
             Reads <tag>_samples.npz of the best seed by validation NLL.
             -> l96_recovery_X_vs_XYbar_2mtu.pdf

  pairplot   flow-only posterior corner plots for one held-out truth, in the
             layout of plot_ces.py but without the CES layer.  Reads the paired
             files flow_posterior.py wrote next to each CES posterior.
             -> l96_posterior_pairplot.pdf   (X-only vs (X,Ybar), 2 MTU)
             -> l63_posterior_pairplot.pdf   (raw moments 10 MTU, trajectory
                                              2 MTU, hybrid 10 MTU)

  seeds      per-seed within-mode R^2 of sigma and beta against window length
             on canonical Lorenz-63, for the raw-trajectory, hybrid and
             block-reduced flows.  Reads every <tag>.json.
             -> l63_seed_bimodality.pdf

Usage (on Derecho):
    source ./config.sh
    python paper_figs.py --all
    python paper_figs.py recovery pairplot          # any subset
    python paper_figs.py --all --outdir $RUN_DIR/paper_figs
"""
import argparse, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from manifest import runs
from rescore import prior_bounds
from plot_ces import panel, marginal

L96 = "l96_100mtu"
L63 = "l63_canonical2_100mtu"
MTU_PER_STEP = 0.01
NAMES = {3: [r"$\rho$", r"$\sigma$", r"$\beta$"],
         4: ["$F$", "$h$", "$c$", "$b$"]}
GREY, BLUE, GREEN = "0.45", "#2B4C7E", "#3B7A57"


def _require_dir(path, name):
    if not os.path.isdir(path):
        sys.exit(f"{name} does not exist: {path}\nDid you forget:  source ./config.sh")
    return path


def best_tag(run_dir, dataset, variables, features, T, dt, noise=0.0):
    """Best completed seed of a configuration by validation NLL (never test)."""
    cands = []
    for r in runs():
        if (r["dataset"], r["variables"], r["features"], r["T"], r["dt"],
                r["noise"]) != (dataset, variables, features, T, dt, noise):
            continue
        f = f"{run_dir}/{r['tag']}.json"
        if os.path.exists(f):
            cands.append((json.load(open(f))["val_nll"], r["tag"]))
    if not cands:
        return None
    return sorted(cands)[0][1]


def in_support_means(samples, lo, hi):
    """Posterior mean of each observation over draws inside the prior box,
    for the parameters and for the two Lorenz-96 composites."""
    n_obs = samples.shape[0]
    out = np.full((n_obs, 6), np.nan)
    for i in range(n_obs):
        s = samples[i]
        ok = np.all((s >= lo) & (s <= hi), axis=1)
        s = s[ok]
        if len(s) == 0:
            continue
        F, h, c, b = s.T
        out[i, :4] = s.mean(0)
        out[i, 4] = (h * c / b).mean()
        out[i, 5] = (c * b).mean()
    return out


def r2(true, pred):
    ok = np.isfinite(pred)
    t, p = true[ok], pred[ok]
    return 1.0 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()


# ---------------------------------------------------------------- recovery
def fig_recovery(run_dir, data_dir, outdir):
    lo, hi = prior_bounds(f"{data_dir}/{L96}")
    rows = [("X",  "$X$ only"), ("XU", r"$(X,\bar Y)$")]
    cols = ["$F$", "$h$", "$c$", "$b$", "$hc/b$", r"$c\,b$"]
    fig, axes = plt.subplots(2, 6, figsize=(13.5, 4.6))
    for ri, (variables, label) in enumerate(rows):
        tag = best_tag(run_dir, L96, variables, "temporal", 200, 1)
        if tag is None:
            print(f"  recovery: no completed run for {variables}/temporal T=200 dt=1")
            continue
        d = np.load(f"{run_dir}/{tag}_samples.npz")
        S, truths = d["samples"].astype(np.float64), d["truths"].astype(np.float64)
        pred = in_support_means(S, lo, hi)
        F, h, c, b = truths.T
        true = np.column_stack([truths, h * c / b, c * b])
        for ci in range(6):
            ax = axes[ri, ci]
            ax.plot(true[:, ci], pred[:, ci], ".", ms=2.5, color=BLUE, alpha=0.5)
            a, z = np.nanmin(true[:, ci]), np.nanmax(true[:, ci])
            ax.plot([a, z], [a, z], "k--", lw=1)
            ax.set_xlim(a, z); ax.set_ylim(a, z)
            ax.set_title(f"{cols[ci]}   $R^2={r2(true[:, ci], pred[:, ci]):.2f}$",
                         fontsize=9)
            ax.tick_params(labelsize=7)
            if ci == 0:
                ax.set_ylabel(f"{label}\nposterior mean", fontsize=9)
            if ri == 1:
                ax.set_xlabel("truth", fontsize=9)
        print(f"  recovery row {label}: {tag}")
    fig.tight_layout()
    out = f"{outdir}/l96_recovery_X_vs_XYbar_2mtu.pdf"
    fig.savefig(out); plt.close(fig); print(f"-> {out}")


# ---------------------------------------------------------------- pairplot
def corner(truth, layers, names, title=""):
    """layers: list of (label, colour, samples)."""
    p = len(truth)
    allS = np.concatenate([s for _, _, s in layers], 0)
    lo = np.minimum(np.percentile(allS, 0.2, 0), truth)
    hi = np.maximum(np.percentile(allS, 99.8, 0), truth)
    pad = 0.08 * (hi - lo + 1e-12); lo, hi = lo - pad, hi + pad
    fig, axes = plt.subplots(p, p, figsize=(2.4 * p, 2.4 * p))
    for i in range(p):
        for j in range(p):
            ax = axes[i, j]
            if j > i:
                ax.axis("off"); continue
            if i == j:
                for _, col, s in layers:
                    marginal(ax, s[:, i], col, (lo[i], hi[i]))
                ax.axvline(truth[i], color="k", lw=1.2, ls="--")
                ax.set_yticks([]); ax.set_xlim(lo[i], hi[i])
            else:
                for _, col, s in layers:
                    panel(ax, s[:, j], s[:, i], col,
                          rng=[[lo[j], hi[j]], [lo[i], hi[i]]])
                ax.plot(truth[j], truth[i], "k+", ms=11, mew=1.8)
                ax.set_xlim(lo[j], hi[j]); ax.set_ylim(lo[i], hi[i])
            if i == p - 1: ax.set_xlabel(names[j])
            else:          ax.set_xticklabels([])
            if j == 0 and i > 0: ax.set_ylabel(names[i])
            elif j != 0:         ax.set_yticklabels([])
            ax.tick_params(labelsize=8)
    handles = [Line2D([], [], color=col, lw=2, label=lab) for lab, col, _ in layers]
    handles.append(Line2D([], [], color="k", ls="--", lw=1.2, label="truth"))
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=10,
               bbox_to_anchor=(0.99, 0.90))
    if title:
        fig.suptitle(title, fontsize=10, x=0.015, y=0.995, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    return fig


def _paired(run_dir, stem):
    """Find a paired flow file by stem, searching subdirectories too."""
    hits = sorted(glob.glob(f"{run_dir}/{stem}.npz")) or \
           sorted(glob.glob(f"{run_dir}/**/{stem}.npz", recursive=True))
    return hits[0] if hits else None


def fig_pairplots(run_dir, outdir, theta=2):
    specs = {
        "l96_posterior_pairplot.pdf": (
            f"ces_L96_{L96}_T10000_theta{theta}",
            [("$X$ only, 2 MTU",        GREY, "flow_X_temporal_T200_dt1"),
             (r"$(X,\bar Y)$, 2 MTU",   BLUE, "flow_XU_temporal_T200_dt1")]),
        "l63_posterior_pairplot.pdf": (
            f"ces_L63_{L63}_T1000_theta{theta}",
            [("raw moments, 10 MTU",     GREY,  "flow_-_ces_T1000_dt1"),
             ("trajectory, 2 MTU",       BLUE,  "flow_-_temporal_T200_dt1"),
             ("hybrid, 10 MTU",          GREEN, "flow_-_hybrid_T1000_dt20")]),
    }
    for out_name, (base, layers) in specs.items():
        found, truth = [], None
        for label, col, suffix in layers:
            f = _paired(run_dir, f"{base}_{suffix}")
            if f is None:
                print(f"  pairplot: missing {base}_{suffix}.npz "
                      f"(run flow_posterior.py for it first)")
                continue
            d = np.load(f, allow_pickle=True)
            truth = np.asarray(d["truth"], float)
            found.append((label, col, np.asarray(d["flow_samples"], float)))
            print(f"  pairplot layer {label}: {os.path.basename(f)}  "
                  f"flow {d['flow_tag']}")
        if len(found) < 2:
            print(f"  pairplot: skipping {out_name}, fewer than two layers found")
            continue
        title = "truth (" + ", ".join(f"{x:.2f}" for x in truth) + ")"
        fig = corner(truth, found, NAMES[len(truth)], title)
        out = f"{outdir}/{out_name}"
        fig.savefig(out); plt.close(fig); print(f"-> {out}")


# ---------------------------------------------------------------- seeds
def fig_seeds(run_dir, outdir):
    style = {"temporal": ("raw trajectory", "o", "none"),
             "hybrid":   ("hybrid",          "s", BLUE),
             "chunked":  ("block-reduced",   "x", "k")}
    # The window sweep of the trajectory table: (T, dt) pairs.  The window is
    # T steps regardless of the stride, so 10000 steps is 100 MTU at any dt.
    sweep = {(5, 1), (50, 1), (200, 1), (1000, 20), (10000, 20)}
    pts = []
    for r in runs():
        if r["dataset"] != L63 or r["variables"] != "-" or r["noise"] != 0:
            continue
        if r["features"] not in style or (r["T"], r["dt"]) not in sweep:
            continue
        f = f"{run_dir}/{r['tag']}.json"
        if not os.path.exists(f):
            continue
        j = json.load(open(f))
        pts.append((r["features"], r["T"] * MTU_PER_STEP, r["seed"],
                    j["r2_within_mode"]))
    if not pts:
        print("  seeds: no completed canonical Lorenz-63 runs found"); return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for k, (ax, pi, nm) in enumerate(zip(axes, (1, 2), (r"$\sigma$", r"$\beta$"))):
        for feat, (lab, mk, fc) in style.items():
            sel = [(w, v[pi]) for ft, w, s, v in pts if ft == feat]
            if not sel:
                continue
            w, v = np.array(sel).T
            ax.scatter(w, np.clip(v, -0.1, 1.05), marker=mk,
                       facecolors=fc, edgecolors=BLUE if fc == "none" else fc,
                       s=34, label=lab, zorder=3)
        ax.set_xscale("log"); ax.set_xlabel("window (MTU)")
        ax.set_title(f"within-mode $R^2$ of {nm}", fontsize=10)
        ax.axhline(0, color="0.7", lw=0.8); ax.set_ylim(-0.12, 1.07)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("$R^2$ (one point per seed)")
    axes[0].legend(frameon=False, fontsize=9, loc="center right")
    fig.tight_layout()
    out = f"{outdir}/l63_seed_bimodality.pdf"
    fig.savefig(out); plt.close(fig); print(f"-> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", nargs="*", metavar="{recovery,pairplot,seeds}")
    p.add_argument("--all", action="store_true")
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR", "./runs"))
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "."))
    p.add_argument("--outdir", default=None)
    p.add_argument("--theta", type=int, default=2,
                   help="held-out truth index for the pair plots (default 2)")
    a = p.parse_args()
    _require_dir(a.run_dir, "RUN_DIR"); _require_dir(a.data_dir, "DATA_DIR")
    valid = ["recovery", "pairplot", "seeds"]
    bad = [w for w in a.what if w not in valid]
    if bad:
        p.error(f"unknown figure {bad}; choose from {valid}")
    what = valid if a.all or not a.what else a.what
    outdir = a.outdir or f"{a.run_dir}/paper_figs"
    os.makedirs(outdir, exist_ok=True)
    if "recovery" in what:
        fig_recovery(a.run_dir, a.data_dir, outdir)
    if "pairplot" in what:
        fig_pairplots(a.run_dir, outdir, a.theta)
    if "seeds" in what:
        fig_seeds(a.run_dir, outdir)


if __name__ == "__main__":
    main()
