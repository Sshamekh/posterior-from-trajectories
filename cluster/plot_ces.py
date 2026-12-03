#!/usr/bin/env python
"""
Posterior contour plots in the style Calibrate-Emulate-Sample uses.

CES reports posteriors as pairwise density contours with the truth marked, not
as scalar skill scores, and the comparison is only legible in that form: two
methods can share a mean and differ entirely in the shape and orientation of the
posterior, which is exactly where a degeneracy between parameters shows up.  A
table of means and standard deviations hides that; a contour plot shows it.

One figure per observation.  Diagonal panels are marginal densities, lower
panels are pairwise 50% and 90% highest-density contours, and the truth is drawn
on every panel.  The EKS design is optionally overlaid on the lower panels, which
answers a question a reader will otherwise ask about any CES result: whether the
emulator was ever trained near the posterior it is reporting.

Usage:
    python plot_ces.py --run-dir $RUN_DIR
    python plot_ces.py --run-dir $RUN_DIR --design --outdir $RUN_DIR/figs
"""
import argparse, glob, os, sys
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NAMES = {3: [r"$\rho$", r"$\sigma$", r"$\beta$"], 4: ["$F$", "$h$", "$c$", "$b$"]}
COL = {"CES": "#B3541E", "flow": "#2B4C7E"}


def hdr_levels(H, fracs=(0.5, 0.9)):
    """Contour levels enclosing the given probability mass.

    The levels are found by sorting the histogram cells by density and walking
    down until the cumulative mass reaches each target, which is what makes a
    contour a credible region rather than an arbitrary iso-density line.
    """
    f = np.sort(H.ravel())[::-1]
    c = np.cumsum(f) / f.sum()
    return sorted(float(f[np.searchsorted(c, q)]) for q in fracs
                  if np.searchsorted(c, q) < len(f))


def nbins(n, lo=22, hi=60):
    """Bin count from the sample size.

    A contour drawn on too fine a grid traces sampling noise, and the reader
    cannot tell that ragged boundary from genuine posterior structure.  Tying the
    grid to the chain length keeps the resolution honest for whatever the sampler
    actually delivered.
    """
    return int(np.clip(np.sqrt(n / 4.0), lo, hi))


def panel(ax, x, y, colour, bins=None, rng=None):
    bins = bins or nbins(len(x))
    H, xe, ye = np.histogram2d(x, y, bins=bins, range=rng)
    H = H.T
    if H.max() <= 0:
        return
    # light smoothing so the contour follows the density and not the binning
    K = np.array([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]); K /= K.sum()
    P = np.pad(H, 1, mode="edge")
    H = sum(K[i, j] * P[i:i + H.shape[0], j:j + H.shape[1]]
            for i in range(3) for j in range(3))
    lv = hdr_levels(H)
    if len(lv) < 2 or lv[0] >= lv[1]:
        return
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    ax.contourf(xc, yc, H, levels=lv + [H.max()], colors=[colour], alpha=0.18)
    ax.contour(xc, yc, H, levels=lv, colors=[colour], linewidths=1.1)


def marginal(ax, s, colour, rng, bins=None):
    bins = bins or nbins(len(s), 25, 70)
    h, e = np.histogram(s, bins=bins, range=rng, density=True)
    ax.plot(0.5 * (e[1:] + e[:-1]), h, color=colour, lw=1.3)
    ax.fill_between(0.5 * (e[1:] + e[:-1]), h, color=colour, alpha=0.13)


def figure(truth, ces, flow, names, design=None, title=""):
    p = len(truth)
    # Shared axis ranges, so the two posteriors are compared and not merely
    # displayed; a per-method range would make a wide posterior look sharp.
    both = np.concatenate([ces, flow], 0)
    lo = np.minimum(np.percentile(both, 0.2, 0), truth)
    hi = np.maximum(np.percentile(both, 99.8, 0), truth)
    pad = 0.08 * (hi - lo + 1e-12); lo, hi = lo - pad, hi + pad

    fig, axes = plt.subplots(p, p, figsize=(2.4 * p, 2.4 * p))
    for i in range(p):
        for j in range(p):
            ax = axes[i, j]
            if j > i:
                ax.axis("off"); continue
            if i == j:
                for nm, s in (("CES", ces), ("flow", flow)):
                    marginal(ax, s[:, i], COL[nm], (lo[i], hi[i]))
                ax.axvline(truth[i], color="k", lw=1.2, ls="--")
                ax.set_yticks([]); ax.set_xlim(lo[i], hi[i])
            else:
                if design is not None:
                    ax.plot(design[:, j], design[:, i], ".", ms=1.8,
                            color="0.55", zorder=0)
                for nm, s in (("CES", ces), ("flow", flow)):
                    panel(ax, s[:, j], s[:, i], COL[nm],
                          rng=[[lo[j], hi[j]], [lo[i], hi[i]]])
                ax.plot(truth[j], truth[i], "k+", ms=11, mew=1.8)
                ax.set_xlim(lo[j], hi[j]); ax.set_ylim(lo[i], hi[i])
            if i == p - 1: ax.set_xlabel(names[j])
            else:          ax.set_xticklabels([])
            if j == 0 and i > 0: ax.set_ylabel(names[i])
            elif j != 0:         ax.set_yticklabels([])
            ax.tick_params(labelsize=8)

    handles = [Line2D([], [], color=COL["CES"], lw=2, label="CES"),
               Line2D([], [], color=COL["flow"], lw=2, label="flow"),
               Line2D([], [], color="k", ls="--", lw=1.2, label="truth")]
    if design is not None:
        handles.append(Line2D([], [], color="0.55", marker=".", ls="",
                              label="EKS design"))
    # The legend sits in the empty upper triangle rather than over the title,
    # which is space the corner layout leaves unused anyway.
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=10,
               bbox_to_anchor=(0.99, 0.90))
    if title:
        fig.suptitle(title, fontsize=10, x=0.015, y=0.995, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR", "./runs"))
    p.add_argument("--outdir", default=None)
    p.add_argument("--design", action="store_true",
                   help="overlay the last EKS iteration's design points")
    p.add_argument("--pattern", default="ces_*_flow_*.npz")
    a = p.parse_args()
    if not os.path.isdir(a.run_dir):
        sys.exit(f"RUN_DIR does not exist: {a.run_dir}\n"
                 f"Did you forget:  source ./config.sh")
    outdir = a.outdir or f"{a.run_dir}/figs"
    os.makedirs(outdir, exist_ok=True)

    files = sorted(glob.glob(f"{a.run_dir}/{a.pattern}"))
    if not files:
        sys.exit(f"nothing matching {a.pattern} in {a.run_dir}.\n"
                 f"  run flow_posterior.py first to pair each CES posterior")

    for f in files:
        d = np.load(f, allow_pickle=True)
        truth = np.asarray(d["truth"], float)
        ces = np.asarray(d["ces_samples"], float)
        flow = np.asarray(d["flow_samples"], float)
        des = None
        if a.design:
            # the unpaired file carries the design; the paired one does not
            base = f.split("_flow_")[0] + ".npz"
            if os.path.exists(base):
                des = np.asarray(np.load(base, allow_pickle=True)["eks_design"],
                                 float)[-1]
        variant = str(d["variant"]) if "variant" in d.files else "ces"
        vlab = "" if variant == "ces" else f"   CES variant: {variant}"
        title = (f"{d['dataset']}{vlab}   truth "
                 f"({', '.join(f'{x:.2f}' for x in truth)})\n"
                 f"flow: {d['flow_variables']}/{d['flow_features']} "
                 f"T={int(d['flow_T'])} dt={int(d['flow_dt'])}   "
                 f"({int(len(ces))} CES draws, {int(len(flow))} flow draws)")
        fig = figure(truth, ces, flow, NAMES[len(truth)], des, title)
        out = f"{outdir}/{os.path.basename(f)[:-4]}.png"
        fig.savefig(out, dpi=150); plt.close(fig)
        print(f"-> {out}")


if __name__ == "__main__":
    main()
