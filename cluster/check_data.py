#!/usr/bin/env python
"""
Verify the generated datasets before committing training runs to them.

Checks the three things that would silently poison everything downstream: the
sampling-interval convention, whether the trajectories are actually on the
attractor, and whether the prior has degenerate mass on its boundaries.  Each
corresponds to a defect found in the original data.
"""
import glob, json, os, sys
import numpy as np

EXPECT = {
    "l96_100mtu":            dict(units=0.5, chan={"X": 8, "Y": 64}, n_store=20000),
    "l63_paper_100mtu":      dict(units=1.0, chan={"L63": 3},        n_store=10000),
    "l63_canonical_100mtu":  dict(units=1.0, chan={"L63": 3},        n_store=10000),
}
fails = []


def chk(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not ok:
        fails.append(name)


def main(root_dir):
    for ds, exp in EXPECT.items():
        root = f"{root_dir}/{ds}"
        print(f"\n=== {ds} ===")
        if not os.path.isdir(root):
            chk("exists", False); continue
        man = json.load(open(f"{root}/manifest.json"))

        # 1. sampling-interval convention -- the one that produced the
        #    "O(10) time units" ambiguity in the manuscript
        u = man["stored_step_in_manuscript_dt_units"]
        chk("stored step in manuscript dt units", abs(u - exp["units"]) < 1e-9,
            f"{u} (expect {exp['units']})")
        chk("samples per trajectory", man["n_samples_per_trajectory"] == exp["n_store"],
            f"{man['n_samples_per_trajectory']}")
        chk("spinup >= 2 MTU", man["spinup_mtu"] >= 2.0, f"{man['spinup_mtu']} MTU")

        theta = np.load(f"{root}/theta.npy")
        tindex = np.load(f"{root}/theta_index.npy")
        chk("theta / index consistent", tindex.max() + 1 == len(theta),
            f"{len(theta)} theta, {len(tindex)} rows")

        # 2. prior must be truncated, not clipped: no mass stacked on a limit
        pile = 0
        if isinstance(man["prior"], dict) and "lo" in man["prior"]:
            lo, hi = np.array(man["prior"]["lo"]), np.array(man["prior"]["hi"])
        else:
            names = ["F", "h", "c", "b"]
            lo = np.array([man["prior"][n]["lo"] for n in names])
            hi = np.array([man["prior"][n]["hi"] for n in names])
        for j in range(theta.shape[1]):
            pile += int(np.isclose(theta[:, j], lo[j]).sum()
                        + np.isclose(theta[:, j], hi[j]).sum())
        chk("no prior mass on the boundaries", pile == 0, f"{pile} values at a limit")

        # 3. shards: count, dtype, finiteness (strided sample)
        for kind, nch in exp["chan"].items():
            pat = {"L63": "traj_shard*.npy"}.get(kind, f"{kind}_shard*.npy")
            fs = sorted(glob.glob(f"{root}/{pat}"))
            chk(f"{kind} shards present", len(fs) > 0, f"{len(fs)} files")
            if not fs:
                continue
            tot, bad = 0, 0
            for f in fs:
                a = np.load(f, mmap_mode="r")
                tot += a.shape[0]
                if a.shape[1] != exp["n_store"] or a.shape[2] != nch:
                    bad += 1
                if not np.isfinite(np.asarray(a[::29, ::577])).all():
                    bad += 1
            chk(f"{kind} shapes and finiteness", bad == 0, f"{tot} trajectories")

        # 4. stationarity: the spinup fix.  Energy in the first 2% of the window
        #    against the last 25%; the old L96 data gave 0.302 here.
        kind = "X" if "l96" in ds else "L63"
        pat = {"L63": "traj_shard*.npy"}.get(kind, f"{kind}_shard*.npy")
        fs = sorted(glob.glob(f"{root}/{pat}"))[:4]
        A = np.concatenate([np.asarray(np.load(f, mmap_mode="r")[::13]) for f in fs])
        e = (A ** 2).mean(axis=(0, 2))
        n = len(e)
        ratio = e[:max(n // 50, 1)].mean() / e[-n // 4:].mean()
        chk("stationary from the first stored sample", 0.9 < ratio < 1.1,
            f"first/last energy ratio {ratio:.4f} (old L96 data: 0.302)")

    print("\n" + ("ALL DATA CHECKS PASSED -- safe to submit the twenty"
                  if not fails else "FAILED: " + ", ".join(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1
                          else os.environ.get("DATA_DIR", ".")))
