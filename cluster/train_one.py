#!/usr/bin/env python
"""
Train one configuration from manifest.py, selected by index.

Called once per PBS array element.  Every run uses the same parameter-disjoint
split, so results are comparable across configurations and across systems; the
published by-trajectory split is never used, because it places every theta in
both training and test and so measures recovery of parameters the model has
already seen.

Posterior SAMPLES are written, not only posterior means.  Two things in this
project depend on that: coverage and CRPS need the full posterior, and a flow
with unbounded support can place draws where the prior forbids them, which
destroys a posterior mean but is harmless once the draws are restricted to the
support.  Storing the draws means any metric can be recomputed later without
retraining -- which has already been needed twice.
"""
import argparse, json, os, time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import data_io
from manifest import runs

N_KEEP = 2000


def train_resumable(build, train_loader, val_loader, ckpt, state_path, epochs,
                    device, base_lr=0.009, weight_decay=5e-5, patience=13,
                    max_retries=3, save_every=1):
    """Training loop that survives a walltime kill.

    Mirrors train_with_guard -- gradient clipping, and a restart at a tenth the
    learning rate if the validation loss goes non-finite -- but writes model,
    optimizer, epoch, best-so-far and patience to a state file so an element that
    is cut short resumes instead of restarting.  On CPU the long-window
    configurations are the ones at risk of exceeding a twelve-hour walltime, and
    restarting each of those from scratch on resubmission would mean they never
    complete at all.
    """
    state = torch.load(state_path, map_location=device, weights_only=False) \
        if os.path.exists(state_path) else None
    attempt = state["attempt"] if state else 0
    lr = state["lr"] if state else base_lr

    while attempt < max_retries:
        torch.manual_seed(state["seed"] if state else 0)
        model = build().to(device)
        opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                               lr=lr, weight_decay=weight_decay)
        start_ep, best, bad = 1, float("inf"), 0
        if state is not None:
            model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
            start_ep, best, bad = state["epoch"] + 1, state["best"], state["bad"]
            print(f"resuming at epoch {start_ep} (best val {best:.4f})", flush=True)

        diverged = False
        for ep in range(start_ep, epochs + 1):
            model.train()
            for cb, xb in train_loader:
                xb, cb = xb.to(device), cb.to(device)
                opt.zero_grad()
                loss = model(xb, cb)
                if not torch.isfinite(loss):
                    diverged = True; break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            if diverged:
                break

            model.eval(); tot = n = 0
            with torch.no_grad():
                for cb, xb in val_loader:
                    v = model(xb.to(device), cb.to(device))
                    tot += float(v) * len(xb); n += len(xb)
            val = tot / max(n, 1)
            if not np.isfinite(val) or val > 1e6:
                diverged = True; break

            if val < best:
                best, bad = val, 0
                torch.save({"net": model.state_dict()}, ckpt)
            else:
                bad += 1
            if ep % save_every == 0 or val < best:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "epoch": ep, "best": best, "bad": bad, "lr": lr,
                            "attempt": attempt, "seed": 0}, state_path + ".tmp")
                os.replace(state_path + ".tmp", state_path)
            if bad >= patience:
                print(f"early stop at epoch {ep}", flush=True); break

        if not diverged:
            model.load_state_dict(torch.load(ckpt, map_location=device)["net"])
            return model, best, lr, attempt
        attempt += 1; lr /= 10.0; state = None
        print(f"diverged; retrying at lr={lr:g}", flush=True)
    raise RuntimeError("training diverged at every learning rate tried")


def build_model(x_dim, cond_dim, n_time, features):
    """
    Sequence features get the POOLED encoder; summaries get no encoder.

    The published encoder conditions on the LSTM's final hidden state alone,
    which cannot carry a time average across a long sequence.  Measured cost on
    the validation runs: R^2_sigma of -0.003 from a 50-step trajectory against
    0.709 from a nine-number summary of the same data, and 200 steps scoring
    worse than 10 at a fixed window.  Both violate the inequality that a
    trajectory contains its own summaries, so they are properties of the encoder
    and not of the data.  "temporal_last" keeps the published encoder as an
    explicit ablation so the effect can be reported rather than silently fixed.
    """
    from ml_models import ConditionalNF_Direct, ConditionalNF_LSTM_v2
    from models_cluster import ConditionalNF_LSTM_pooled
    if features == "temporal_last":
        return ConditionalNF_LSTM_v2(x_dim=x_dim, cond_dim=cond_dim, n_time=n_time,
                                     hidden_dims=[64, 64], n_flow_layers=4)
    if features in ("temporal", "hybrid", "chunked"):
        return ConditionalNF_LSTM_pooled(x_dim=x_dim, cond_dim=cond_dim,
                                         n_time=n_time, hidden_dims=(64, 64),
                                         n_flow_layers=4)
    # A summary vector is not a sequence; a recurrent encoder over one step is a
    # gated feature map, which would confound the comparison with an
    # architectural choice rather than the information content of the summary.
    return ConditionalNF_Direct(x_dim=x_dim, cond_dim=cond_dim, n_time=1,
                                hidden_dims=[64, 64], n_flow_layers=4)


@torch.no_grad()
def posterior_samples(model, c, device, n_samples, batch=256):
    """Draw the posterior for every held-out observation.

    Progress is printed because this phase writes no checkpoint, and it is the
    expensive one: on a contended core it can run for hours after training has
    early-stopped.  Without a heartbeat here a perfectly healthy run is
    indistinguishable from a dead one -- which cost a full walltime before it was
    understood.
    """
    model.eval()
    out, t0 = [], time.time()
    nb = (len(c) + batch - 1) // batch
    for i, k in enumerate(range(0, len(c), batch), 1):
        cb = torch.from_numpy(c[k:k + batch]).to(device)
        out.extend(model.sample(cb, n_samples=n_samples, device=device).cpu().numpy())
        if i % 5 == 0 or i == nb:
            el = time.time() - t0
            print(f"  sampling {i}/{nb} batches  {el/60:.1f} min  "
                  f"eta {el/i*(nb-i)/60:.1f} min", flush=True)
    return np.stack(out), (time.time() - t0) / len(c)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "."))
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR", "./runs"))
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n-samples", type=int, default=N_KEEP)
    p.add_argument("--threads", type=int, default=0,
                   help="torch CPU threads; 0 leaves the default")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    R = runs()
    if a.index >= len(R):
        raise SystemExit(f"index {a.index} out of range ({len(R)} runs)")
    cfg = R[a.index]
    root = f"{a.data_dir}/{cfg['dataset']}"
    tag = cfg["tag"]
    out_json = f"{a.run_dir}/{tag}.json"
    if os.path.exists(out_json):
        print(f"{tag}: already done"); return

    print(json.dumps(cfg, indent=2), flush=True)
    device = torch.device(a.device)
    theta, tindex, man = data_io.theta_targets(root)
    tr_ids, va_ids, te_ids = data_io.split_by_theta(len(theta))
    is_tr = np.isin(tindex, list(tr_ids))
    is_va = np.isin(tindex, list(va_ids))
    is_te = np.isin(tindex, list(te_ids))
    os.makedirs(a.run_dir, exist_ok=True)
    print(f"split: {is_tr.sum()} / {is_va.sum()} / {is_te.sum()} rows "
          f"over {len(tr_ids)}/{len(va_ids)}/{len(te_ids)} theta", flush=True)

    t0 = time.time()
    feat_for_load = "temporal" if cfg["features"] == "temporal_last" else cfg["features"]
    noise = cfg.get("noise", 0.0)
    on_samples = noise > 0 and cfg.get("noise_on_samples", False) \
        and feat_for_load != "temporal"
    if on_samples:
        # Noise on the SAMPLES, then the summary.  The raw window is loaded,
        # perturbed per channel, and only then reduced, so the summary flow and
        # the hybrid flow see statistics of noisy observations rather than a
        # perturbed statistic.  This is the like-for-like counterpart of the
        # trajectory-flow noise runs.  Memory is fine for the configurations
        # this is used on (short or coarsely sampled windows).
        traj = data_io.derived_channels(
            data_io.load_windows(root, cfg["system"], cfg["variables"],
                                 cfg["T"], cfg["dt"]), cfg["variables"])
        rng = np.random.default_rng(cfg["seed"] + 991)
        sd = traj[is_tr].std(axis=(0, 1), keepdims=True)
        traj = traj + rng.normal(0.0, 1.0, traj.shape).astype(np.float32) * \
            (noise * sd)
        cond = data_io.build_conditioning(traj, feat_for_load)
        del traj
        print(f"noise at {noise:g} of channel sd applied to the samples, "
              f"then {feat_for_load}; conditioning {cond.shape}", flush=True)
    else:
        cond = data_io.load_conditioning(root, cfg["system"], cfg["variables"],
                                         cfg["T"], cfg["dt"], feat_for_load)
        print(f"conditioning {cond.shape} in {time.time()-t0:.0f}s", flush=True)

    # Observational noise, added to the CONDITIONING.  For the sequence features
    # that is the trajectory itself; for the summary features WITHOUT
    # noise_on_samples the reduction has already happened, so noise lands on the
    # summary vector (the earlier convention, kept for the existing runs).
    if noise > 0 and not on_samples:
        rng = np.random.default_rng(cfg["seed"] + 991)
        sd = cond[is_tr].std(axis=(0, 1), keepdims=True)
        cond = cond + rng.normal(0.0, 1.0, cond.shape).astype(np.float32) * \
            (noise * sd)
        print(f"noise at {noise:g} of channel sd", flush=True)

    # Standardised with TRAINING-split statistics only, per feature.  The
    # statistics are SAVED: conditioning a trained flow on a new observation --
    # which is exactly what the Calibrate-Emulate-Sample comparison does, feeding
    # it the same y the sampler saw -- requires them, and they are not otherwise
    # recoverable without rebuilding the whole training split.
    mu = cond[is_tr].mean(axis=(0, 1), keepdims=True)
    sd = cond[is_tr].std(axis=(0, 1), keepdims=True) + 1e-8
    np.savez(f"{a.run_dir}/{tag}_standardisation.npz", mu=mu, sd=sd)
    cond = ((cond - mu) / sd).astype(np.float32)
    y = theta[tindex].astype(np.float32)

    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    g = torch.Generator(); g.manual_seed(cfg["seed"])
    dl = lambda m, sh: DataLoader(
        TensorDataset(torch.from_numpy(cond[m]), torch.from_numpy(y[m])),
        batch_size=512, shuffle=sh, generator=g if sh else None)

    os.makedirs(a.run_dir, exist_ok=True)
    ckpt = f"{a.run_dir}/{tag}.pt"
    t0 = time.time()
    model, best_val, lr_used, n_retries = train_resumable(
        lambda: build_model(y.shape[1], cond.shape[2], cond.shape[1], cfg["features"]),
        train_loader=dl(is_tr, True), val_loader=dl(is_va, False),
        ckpt=ckpt, state_path=f"{a.run_dir}/{tag}.state", epochs=a.epochs,
        device=device)
    train_min = (time.time() - t0) / 60

    samples, per_obs = posterior_samples(model, cond[is_te], device, a.n_samples)
    truths = y[is_te]
    np.savez_compressed(f"{a.run_dir}/{tag}_samples.npz",
                        samples=samples.astype(np.float32),
                        truths=truths, theta_index=tindex[is_te])

    means = samples.mean(1)
    ss_res = ((truths - means) ** 2).sum(0)
    ss_tot = ((truths - truths.mean(0)) ** 2).sum(0)
    r2 = 1.0 - ss_res / ss_tot

    # Pooled R^2 is inflated whenever the prior is multimodal, because it rewards
    # getting the mode right rather than resolving within it.  Both are recorded;
    # the within-mode figure is the one that compares to the manuscript.
    prior_spec = man.get("prior", {})
    labels = data_io.assign_modes(theta, prior_spec)
    r2w, mode_counts = data_io.r2_within_mode(truths, means, labels[tindex[is_te]])
    rec = dict(cfg, r2=[float(v) for v in r2],
               r2_within_mode=[float(v) for v in r2w],
               n_modes=int(len(np.unique(labels))), mode_counts=mode_counts,
               val_nll=float(best_val),
               train_time_min=train_min, n_retries=int(n_retries),
               lr_used=float(lr_used), inference_time_per_obs_s=per_obs,
               n_test=int(is_te.sum()), cond_shape=list(cond.shape[1:]))
    json.dump(rec, open(out_json, "w"), indent=2)
    print(f"{tag}: pooled {np.array2string(r2, precision=3)} | "
          f"within-mode {np.array2string(r2w, precision=3)}  "
          f"({train_min:.1f} min, {n_retries} retries)", flush=True)


if __name__ == "__main__":
    main()
