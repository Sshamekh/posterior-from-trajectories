#!/usr/bin/env python
"""
Loading and conditioning for the sharded cluster datasets.

Both systems are written as memory-mappable .npy shards plus a manifest.  The
manifest records the stored sampling step in units of the MANUSCRIPT's
Delta t = 1, which is 0.01 MTU for both systems; L63 is stored at exactly that,
L96 at half of it.  Everything here works in manuscript units and converts once,
in `_stride`, so that no caller has to remember which system stores what.  That
conversion is the single place the ambiguity behind the "O(10) time units"
statement in Section 3.1 can reappear.
"""
import glob, json, os
import numpy as np

SPLIT_SEED = 0
FRAC_VAL, FRAC_TEST = 0.15, 0.15


def load_manifest(root):
    return json.load(open(f"{root}/manifest.json"))


def _stride(man, dt_manuscript):
    """Stored samples per manuscript Delta t step."""
    per = man["stored_step_in_manuscript_dt_units"]      # 1.0 for L63, 0.5 for L96
    s = dt_manuscript / per
    if abs(s - round(s)) > 1e-9:
        raise ValueError(f"Delta t={dt_manuscript} is not a multiple of the stored step")
    return int(round(s))


def split_by_theta(n_theta):
    """Parameter-disjoint train/val/test over whole theta values."""
    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(n_theta)
    n_te = int(FRAC_TEST * n_theta); n_va = int(FRAC_VAL * n_theta)
    return (set(order[n_te + n_va:].tolist()), set(order[n_te:n_te + n_va].tolist()),
            set(order[:n_te].tolist()))


def shard_files(root, kind):
    pat = {"L63": "traj_shard*.npy", "X": "X_shard*.npy", "Y": "Y_shard*.npy"}[kind]
    return sorted(glob.glob(f"{root}/{pat}"))


def _shard_kinds(system, variables):
    # XU and U are DERIVED from the fast field, so both shard families must be
    # read even though Y itself is discarded afterwards by derived_channels.
    return {"L63": ["L63"], "X": ["X"], "Y": ["Y"], "XY": ["X", "Y"],
            "XU": ["X", "Y"], "U": ["X", "Y"]}[
        "L63" if system == "L63" else variables]


def iter_blocks(root, system, variables, T, dt_manuscript, rows=None):
    """
    Yield the conditioning window one shard at a time.

    Streaming matters for the summary features: reducing shard by shard keeps
    peak memory at one shard, whereas materialising the whole trajectory first
    needs 51200 x 20000 x 72 x 4 bytes -- about 295 GB -- for a 100 MTU window
    on Lorenz-96.  T is in MANUSCRIPT steps, so the window covers T * 0.01 MTU
    and is sampled every dt_manuscript of them.
    """
    man = load_manifest(root)
    stride = _stride(man, dt_manuscript)
    n_take = T // dt_manuscript
    span = n_take * stride
    if span > man["n_samples_per_trajectory"]:
        raise ValueError(f"window {T} at dt={dt_manuscript} needs {span} stored "
                         f"samples; file has {man['n_samples_per_trajectory']}")

    kinds = _shard_kinds(system, variables)
    files = [shard_files(root, k) for k in kinds]
    off = 0
    for parts in zip(*files):
        n = np.load(parts[0], mmap_mode="r").shape[0]
        sel = None
        if rows is not None:
            loc = rows[(rows >= off) & (rows < off + n)] - off
            if len(loc) == 0:
                off += n
                continue
            sel = loc
        chans = []
        for f in parts:
            a = np.load(f, mmap_mode="r")
            blk = a[:, :span:stride, :] if sel is None else a[sel][:, :span:stride, :]
            chans.append(np.asarray(blk, dtype=np.float32))
        off += n
        yield np.concatenate(chans, axis=2) if len(chans) > 1 else chans[0]


def load_windows(root, system, variables, T, dt_manuscript, rows=None):
    """Whole conditioning array, (N, n_time, n_channels) float32."""
    return np.concatenate(
        list(iter_blocks(root, system, variables, T, dt_manuscript, rows)), axis=0)


def load_conditioning(root, system, variables, T, dt_manuscript, features,
                      rows=None):
    """
    Conditioning for one configuration, streamed where the features allow it.

    Summary features are reduced per shard and never held as a full trajectory;
    sequence features have to be materialised, but the manifest only asks for
    those at sampling intervals that keep the result small.
    """
    if features in ("mean", "moments", "ces"):
        out = []
        for blk in iter_blocks(root, system, variables, T, dt_manuscript, rows):
            blk = derived_channels(blk, variables)
            out.append(summary_features(blk.astype(np.float64), features))
        return np.concatenate(out, 0)[:, None, :].astype(np.float32)
    traj = load_windows(root, system, variables, T, dt_manuscript, rows)
    return build_conditioning(derived_channels(traj, variables), features)


def summary_features(traj, kind):
    """
    Time-averaged summaries.

    mean    : per-channel time mean -- the submitted manuscript's summaries
    moments : mean and standard deviation, plus for Lorenz-63 the three
              cross-correlations
    ces     : the Calibrate-Emulate-Sample observation map.  For Lorenz-63 the
              three first moments and six RAW second moments (x_i x_j); for
              Lorenz-96 (X, Ybar, X^2, X Ybar, Ybar^2) averaged over sites.
              Raw moments are not interchangeable with mean/sd/correlation once a
              Gaussian likelihood is imposed -- beta is fixed by the exact
              relation <xy> = beta <z>, linear in covariance coordinates and a
              four-way product in correlation coordinates -- which is why this is
              a separate option and not a reparameterisation.
    """
    if kind == "mean":
        return traj.mean(1)
    if kind == "moments":
        m, s = traj.mean(1), traj.std(1)
        if traj.shape[2] == 3:                        # L63
            a = traj - m[:, None, :]
            c = np.einsum("nti,ntj->nij", a, a) / traj.shape[1]
            sd = np.sqrt(np.einsum("nii->ni", c)) + 1e-12
            corr = c / (sd[:, :, None] * sd[:, None, :])
            return np.concatenate(
                [m, s, np.stack([corr[:, 0, 1], corr[:, 0, 2], corr[:, 1, 2]], 1)], 1)
        return np.concatenate([m, s], 1)
    if kind == "ces":
        if traj.shape[2] == 3:                        # L63
            x, y, z = traj[:, :, 0], traj[:, :, 1], traj[:, :, 2]
            return np.stack([x.mean(1), y.mean(1), z.mean(1),
                             (x * x).mean(1), (y * y).mean(1), (z * z).mean(1),
                             (x * y).mean(1), (y * z).mean(1), (z * x).mean(1)], 1)
        K = 8                                          # L96
        X, Y = traj[:, :, :K], traj[:, :, K:]
        Yb = Y.reshape(Y.shape[0], Y.shape[1], K, -1).mean(3)
        return np.stack([X.mean((1, 2)), Yb.mean((1, 2)), (X * X).mean((1, 2)),
                         (X * Yb).mean((1, 2)), (Yb * Yb).mean((1, 2))], 1)
    raise ValueError(f"unknown summary kind: {kind}")


def derived_channels(traj, variables, theta_rows=None):
    """Replace the raw fast field with its site-mean, the observable a
    parameterization is built around.

    Ybar_k = (1/L) sum_l Y_{l,k} is exactly the fast-variable aggregate
    Calibrate-Emulate-Sample conditions on (its Eq. 5.12), and it is the
    physically right choice independently of that: if the fast variables stand
    for convection, what is observed is the convection, not its contribution to
    the tendency of the slow variable.  So the coupling coefficient hc/b is NOT
    applied -- not because it carries no information (it carries a great deal,
    being hc/b times something), but because it is not part of the observable.
    Multiplying it in would hand the network the composite hc/b through the
    magnitude alone.

    Observing XU therefore means seeing the resolved state and the aggregate
    behaviour of the subgrid, but never the L individual fast variables -- the
    situation a climate model is actually in.  Costs no new simulations.
    """
    K = 8
    if variables not in ("XU", "U"):
        return traj
    X, Y = traj[:, :, :K], traj[:, :, K:]
    Ybar = Y.reshape(Y.shape[0], Y.shape[1], K, -1).mean(3)
    return np.concatenate([X, Ybar], 2) if variables == "XU" else Ybar


def block_reduce(traj, n_blocks):
    """Bound recurrent depth by summarising fixed-length blocks.

    A long sequence is split into n_blocks segments and each is replaced by its
    mean and standard deviation, so the encoder sees n_blocks steps regardless of
    T while within-block variability survives as a channel.  This separates "the
    information is absent" from "the encoder could not carry it across hundreds
    of recurrent steps".
    """
    N, T, C = traj.shape
    n_blocks = min(n_blocks, T)
    keep = (T // n_blocks) * n_blocks
    b = traj[:, :keep].reshape(N, n_blocks, keep // n_blocks, C)
    return np.concatenate([b.mean(2), b.std(2)], 2)


def build_conditioning(traj, features, n_blocks=25):
    """Conditioning tensor for one feature type, always (N, n_time, n_channels)."""
    if features == "temporal":
        return traj
    if features == "chunked":
        return block_reduce(traj, n_blocks)
    if features == "hybrid":
        # Trajectory plus its own summaries, the latter broadcast across time.
        # The encoder is handed the long-window averages rather than having to
        # learn to compute them through the recurrence.
        s = summary_features(traj.astype(np.float64), "moments").astype(np.float32)
        return np.concatenate(
            [traj, np.repeat(s[:, None, :], traj.shape[1], axis=1)], axis=2)
    return summary_features(traj.astype(np.float64), features)[:, None, :].astype(np.float32)


def assign_modes(theta, prior_spec):
    """Hard mode label per parameter value, by responsibility under the
    generative mixture.  Returns zeros for a single-component prior.

    Needed because pooled R^2 under a bimodal prior is dominated by which mode a
    trajectory came from rather than by resolution within it: at T=5 the
    published summary model scores 0.976 pooled for rho against 0.70 within
    mode, the difference being mode classification alone.  Comparisons against
    the manuscript's tables are only meaningful on the within-mode figure.
    """
    w = np.asarray(prior_spec.get("weights", [1.0]), dtype=float)
    if len(w) == 1:
        return np.zeros(len(theta), dtype=int)
    mus = np.asarray(prior_spec["means"]); sds = np.asarray(prior_spec["sds"])
    z = (theta[:, None, :] - mus[None]) / sds[None]
    logp = -0.5 * (z ** 2).sum(2) - np.log(sds).sum(1)[None] + np.log(w / w.sum())[None]
    return logp.argmax(1)


def r2_within_mode(true, pred, labels, weights=None):
    """R^2 computed inside each mode, then averaged.

    Inside a mode the denominator is that mode's own variance, so between-mode
    separation can no longer inflate the score.
    """
    ks = np.unique(labels)
    per, counts = [], []
    for k in ks:
        m = labels == k
        if m.sum() < 2:
            continue
        t, p = true[m], pred[m]
        ss_res = ((t - p) ** 2).sum(0)
        ss_tot = ((t - t.mean(0)) ** 2).sum(0)
        per.append(1.0 - ss_res / np.maximum(ss_tot, 1e-30))
        counts.append(int(m.sum()))
    if not per:
        return np.full(true.shape[1], np.nan), []
    per = np.stack(per); c = np.asarray(counts, float)
    wts = c / c.sum() if weights is None else np.asarray(weights, float)[:len(per)]
    return (wts[:, None] * per).sum(0), counts


def theta_targets(root):
    man = load_manifest(root)
    theta = np.load(f"{root}/theta.npy")
    tindex = np.load(f"{root}/theta_index.npy")
    return theta, tindex, man
