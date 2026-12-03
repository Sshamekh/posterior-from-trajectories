#!/usr/bin/env python
"""
Apply a trained flow to the same observation Calibrate-Emulate-Sample was given.

Step 7 of the protocol in ces_run.py.  The training runs score themselves on
their own held-out split, which answers a different question -- an amortized
average over many parameter values, not a posterior for one observation -- so the
per-observation comparison against CES needs this.

The observation is identified by the STORED ROW that ces_run.py conditioned on,
not by the summary vector it computed.  That is what allows a trajectory-trained
flow to be compared against CES at all: the summary is a nine- or five-vector and
cannot be fed to a sequence encoder, whereas the row can be re-read at whatever
conditioning the flow in question was trained on.  Both methods then see the same
trajectory, and the only difference between them is what they are allowed to
extract from it -- which is the comparison the paper is making.

Two details make the result meaningful rather than merely produced:

  * the window is standardised with the TRAINING statistics of the run being
    used, read from the file that run saved.  Standardising with anything else
    silently shifts the conditioning off the distribution the flow was trained on.
  * the checkpoint is chosen by lowest VALIDATION NLL among the available seeds,
    never by test performance.  The optimisation is bimodal rather than noisy --
    on canonical Lorenz-63 the sigma-informative solution is reached in about
    half of runs -- so a single arbitrary seed misrepresents the method in
    whichever direction that seed happened to fall.

Usage:
    python flow_posterior.py --ces-samples runs/ces_L96_l96_100mtu_T10000_theta7.npz \
        --variables XU --features temporal --T 10000 --dt 20
"""
import argparse, json, os, sys
import numpy as np
import torch

import data_io
from manifest import runs
from train_one import build_model


def pick_run(run_dir, dataset, variables, features, T, dt, noise=0.0):
    """Best available seed for a configuration, by validation NLL."""
    cands = []
    for r in runs():
        if (r["dataset"], r["variables"], r["features"], r["T"], r["dt"],
                r["noise"]) != (dataset, variables, features, T, dt, noise):
            continue
        f = f"{run_dir}/{r['tag']}.json"
        if os.path.exists(f):
            cands.append((json.load(open(f))["val_nll"], r["tag"]))
    if not cands:
        raise SystemExit(
            f"no completed run for {dataset}/{variables}/{features} "
            f"T={T} dt={dt} noise={noise}\n"
            f"  python manifest.py --list | grep {dataset}   to see what exists")
    cands.sort()
    return cands[0][1], cands[0][0], len(cands)


def posterior_for(cond, run_dir, tag, x_dim, device="cpu", n_samples=20000):
    """Posterior samples from a trained flow, given a raw conditioning window."""
    st = np.load(f"{run_dir}/{tag}_standardisation.npz")
    mu, sd = st["mu"], st["sd"]
    c = ((np.asarray(cond, dtype=np.float32) - mu) / sd).astype(np.float32)

    cfg = next(r for r in runs() if r["tag"] == tag)
    model = build_model(x_dim, c.shape[2], c.shape[1], cfg["features"]).to(device)
    model.load_state_dict(torch.load(f"{run_dir}/{tag}.pt",
                                     map_location=device)["net"])
    model.eval()
    with torch.no_grad():
        s = model.sample(torch.from_numpy(c).to(device),
                         n_samples=n_samples, device=device)
    return s.cpu().numpy()[0]


def restrict_to_prior_support(s, prior):
    """Drop draws the prior gives zero probability, as rescore.py does.

    A Gaussian base composed with affine transforms has unbounded support while
    the prior is truncated, so a few draws in a million land arbitrarily far out
    and destroy any mean computed from them.  The sampler is already denied that
    region by its log-prior, so keeping the draws here would silently grant the
    flow support the baseline does not have.
    """
    ok = np.all((s >= prior.lo) & (s <= prior.hi), axis=1)
    return s[ok], float(1.0 - ok.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ces-samples", required=True,
                   help="npz written by ces_run.py; supplies the row and the truth")
    p.add_argument("--variables", default=None,
                   help="what the flow observes; default is the CES observation set")
    p.add_argument("--features", default=None,
                   help="conditioning type; default is the CES summary map")
    p.add_argument("--T", type=int, default=None, help="default: the CES window")
    p.add_argument("--dt", type=int, default=None, help="default: the CES step")
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR", "./runs"))
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "."))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    for d, nm in ((a.data_dir, "DATA_DIR"), (a.run_dir, "RUN_DIR")):
        if not os.path.isdir(d):
            sys.exit(f"{nm} does not exist: {d}\nDid you forget:  source ./config.sh")

    d = np.load(a.ces_samples, allow_pickle=True)
    truth, row = d["truth"], int(d["row"])
    dataset, system = str(d["dataset"]), str(d["system"])
    T = a.T if a.T is not None else int(d["window"])
    dt = a.dt if a.dt is not None else int(d["dt"])
    variables = (a.variables if a.variables is not None
                 else str(d["variables"]) if "variables" in d.files else "-")
    features = a.features if a.features is not None else "ces"
    variant = str(d["variant"]) if "variant" in d.files else "ces"

    root = f"{a.data_dir}/{dataset}"
    cond = data_io.load_conditioning(root, system, variables, T, dt, features,
                                     rows=np.array([row]))
    tag, vnll, n = pick_run(a.run_dir, dataset, variables, features, T, dt)
    print(f"observation: {dataset} row {row}, theta {np.array2string(truth, precision=3)}")
    print(f"flow       : {tag}  (best of {n} seeds by validation NLL {vnll:.4f})")
    print(f"conditioned on {variables}/{features} T={T} dt={dt}, shape {cond.shape}")

    from forward import PRIOR_OF
    prior = PRIOR_OF(root)
    s_raw = posterior_for(cond, a.run_dir, tag, len(truth))
    s, frac_out = restrict_to_prior_support(s_raw, prior)
    if frac_out:
        print(f"  {100*frac_out:.2f}% of flow draws fell outside the prior support "
              f"and were discarded")

    ces = d["ces_samples"]
    names = ["rho", "sigma", "beta"] if len(truth) == 3 else ["F", "h", "c", "b"]
    print(f"\n{'':<8}{'truth':>9}{'CES mean':>11}{'CES sd':>9}"
          f"{'ours mean':>11}{'ours sd':>9}")
    for i, nm in enumerate(names):
        print(f"{nm:<8}{truth[i]:>9.3f}{ces[:, i].mean():>11.3f}{ces[:, i].std():>9.3f}"
              f"{s[:, i].mean():>11.3f}{s[:, i].std():>9.3f}")

    stem = a.ces_samples[:-4] if a.ces_samples.endswith(".npz") else a.ces_samples
    out = a.out or f"{stem}_flow_{variables}_{features}_T{T}_dt{dt}.npz"
    np.savez_compressed(out, ces_samples=ces, flow_samples=s.astype(np.float32),
                        truth=truth, row=row, flow_tag=tag,
                        flow_variables=variables, flow_features=features,
                        flow_T=T, flow_dt=dt, flow_frac_outside=frac_out,
                        dataset=dataset, system=system, variant=variant)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
