#!/usr/bin/env python
"""
Which runs are finished, which are in flight, and which failed.

A run is judged by its artefacts rather than by the scheduler, so this stays
correct after the array leaves the queue:

  done      the results json exists
  running   a log exists and a .state checkpoint is being written
  killed    a .state exists but the log has gone quiet -- a walltime kill, which
            resumes from the checkpoint on resubmission
  failed    a log exists with no checkpoint and no result
  pending   no log at all; the array element has not started

Resubmitting the array is always safe: completed elements return immediately and
a killed one resumes rather than restarting.
"""
import argparse, collections, json, os, time
from manifest import runs


def classify(r, run_dir, log_dir, quiet_s):
    """
    Liveness is judged from the CHECKPOINT mtime, not the log.

    train_one.py writes almost nothing to the log during normal training -- only
    on resume, early stop or divergence -- so a healthy long run is silent for
    hours.  The .state checkpoint, by contrast, is rewritten every epoch, which
    makes it the reliable heartbeat.  Judging by the log instead reports running
    jobs as killed, which is exactly what it did the first time this was used.
    """
    tag = r["tag"]
    if os.path.exists(f"{run_dir}/{tag}.json"):
        return "done"

    logs = [f"{log_dir}/train_{r['idx']}.log", f"{log_dir}/val_{r['idx']}.log",
            f"{log_dir}/seed_{r['idx']}.log"]
    log = next((l for l in logs if os.path.exists(l)), None)

    state = f"{run_dir}/{tag}.state"
    if os.path.exists(state):
        quiet = time.time() - os.path.getmtime(state)
        if quiet < quiet_s:
            return "running"
        # A frozen checkpoint does not mean a dead run.  Training writes one
        # every epoch, but posterior sampling writes none, and sampling can take
        # hours -- so a run that has early-stopped and is now drawing its
        # posteriors looks exactly like one that died.  The log distinguishes
        # them: if its last line is the early-stop notice, the run has moved past
        # training and the frozen checkpoint is expected.
        if log is not None:
            try:
                tail = open(log).read().strip().splitlines()[-1]
            except (OSError, IndexError):
                tail = ""
            if "early stop" in tail or "sampling" in tail:
                return "sampling"
        return "killed"

    if log is None:
        return "pending"
    # A log with no checkpoint means the first epoch was never reached: either it
    # is still building the conditioning, which takes minutes on Lorenz-96, or it
    # died during setup.
    return ("loading" if time.time() - os.path.getmtime(log) < quiet_s
            else "failed")



def _require_dir(path, name):
    """Fail loudly on a missing directory rather than quietly finding nothing.

    These scripts default RUN_DIR and DATA_DIR to relative paths, so running one
    without sourcing config.sh points them at a directory that does not exist.
    Every lookup then misses and the script reports, truthfully but uselessly,
    that there is nothing to do -- which is indistinguishable from success.
    """
    import os as _os
    import sys as _sys
    if not _os.path.isdir(path):
        _sys.exit(f"{name} does not exist: {path}\n"
                  f"Did you forget:  source ./config.sh")
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR", "./runs"))
    p.add_argument("--log-dir", default=os.environ.get("LOG_DIR", "../logs"))
    p.add_argument("--quiet-min", type=float, default=20,
                   help="a checkpoint untouched this long is no longer 'running'")
    p.add_argument("--show", default="not-done",
                   choices=["not-done", "all", "failed", "killed", "pending",
                            "running", "loading", "sampling"])
    a = p.parse_args()
    _require_dir(a.run_dir, "RUN_DIR")

    R = runs()
    st = {r["idx"]: classify(r, a.run_dir, a.log_dir, a.quiet_min * 60) for r in R}
    n = collections.Counter(st.values())

    print(f"{n['done']}/{len(R)} done", end="")
    for k in ("running", "sampling", "loading", "killed", "failed", "pending"):
        if n[k]:
            print(f"   {k}: {n[k]}", end="")
    print("\n")

    want = {"not-done": {"running", "sampling", "loading", "killed", "failed", "pending"},
            "all": set(st.values())}.get(a.show, {a.show})
    rows = [r for r in R if st[r["idx"]] in want]
    if not rows:
        print("nothing to show")
        return
    for r in rows:
        stf = f"{a.run_dir}/{r['tag']}.state"
        age = (f"{(time.time() - os.path.getmtime(stf)) / 60:6.1f} min"
               if os.path.exists(stf) else "    --    ")
        print(f"  {st[r['idx']]:<8} {r['idx']:4d}  ckpt {age} ago  {r['tag']}")

    if n["failed"]:
        print("\nfailed runs -- check the tail of the log, e.g.:")
        f = next(r for r in R if st[r["idx"]] == "failed")
        print(f"  tail -20 {a.log_dir}/train_{f['idx']}.log")
    if n["sampling"]:
        print("\n'sampling' means training finished and posteriors are being drawn.")
        print("That phase writes no checkpoint, so a frozen heartbeat is expected.")
        print("qstat is the authority on whether the process is alive.")
    if n["killed"] or n["pending"] or n["failed"]:
        print("\nresubmit to pick up only what is missing:")
        print("  ./submit_all.sh full")

    ces_status(a.run_dir)


def ces_status(run_dir):
    """Progress of the CES elements, read from the incremental json.

    ces_run.py rewrites its json after every observation, so the file itself is
    the heartbeat: an element that has produced three of eight is alive and
    three-eighths done.  There is no checkpoint to inspect the way the training
    runs have one, and each observation is tens of minutes, so without this the
    only signal is qstat saying the job exists.
    """
    import glob
    js = sorted(glob.glob(f"{run_dir}/ces_*_T*.json"))
    if not js:
        return
    print("\nCES elements:")
    for f in js:
        try:
            recs = json.load(open(f))
        except (json.JSONDecodeError, OSError):
            print(f"  {os.path.basename(f):<48} unreadable (being written?)")
            continue
        age = (time.time() - os.path.getmtime(f)) / 60
        paired = len(glob.glob(f.replace(".json", "_theta*_flow_*.npz")))
        print(f"  {os.path.basename(f)[:-5]:<48} {len(recs)} observations, "
              f"{paired} pairings, last write {age:.0f} min ago")
    print("  pair them with:  ./submit_all.sh cespair")


if __name__ == "__main__":
    main()
