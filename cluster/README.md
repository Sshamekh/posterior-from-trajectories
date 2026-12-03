# Cluster runs — EQ12730 revision

Code lives in `/glade/work/sshamekh/param-estim/cluster`, data and results in
`/glade/derecho/scratch/sshamekh/param-estim-data`.
Full plan: `RUN_PLAN.html`.

## Order

```bash
./submit_all.sh gen        # 3 datasets, ~1 h on 64 cores
./submit_all.sh validate   # the 20 validation runs (auto-depends on gen)
./submit_all.sh check      # acceptance criteria — must pass before the next line
./submit_all.sh full       # remaining ~129 runs
./submit_all.sh ces        # Calibrate–Emulate–Sample: EKS → emulate → sample
./submit_all.sh cespair    # pair each CES posterior with the flows to compare
./submit_all.sh cesreport  # CES-style statistics and contour plots
```

`check` is a gate, not a formality. It verifies a regression against a result the
previous pipeline already produced, that the encoder is not the limiting factor,
that no run needed more than one divergence retry, that no posterior draw is
non-finite, and that noise and coarse sampling degrade in the expected direction.

## Things that will bite if forgotten

**Sampling-interval convention.** `T` and `dt` are always in MANUSCRIPT units,
where `dt = 1` is 0.01 MTU. L63 is stored at exactly that; **L96 is stored at
half of it**, so manuscript `dt = k` is every `2k`-th stored sample. The
conversion happens once, in `data_io._stride`, and the manifest of each dataset
records the factor. This is the same ambiguity that produced the "O(10) time
units" statement in Section 3.1.

**Threading.** The two workload types want opposite things, so `config.sh`
exports nothing by default. Job scripts call `pe_threads_single` (generation,
EKS, MCMC — many processes, one thread each) or `pe_threads_all 16` (training —
one PyTorch process, all cores).

**Never `fork`.** Every multiprocessing pool uses `spawn`. Forking an interpreter
that has already called into threaded numerical libraries can leave a worker
spinning at full CPU forever; this cost 13.5 hours once, on a window that needs
38 minutes, after the same code had completed three other windows normally.

**Resume.** Training writes model, optimizer, epoch and best-so-far to
`<tag>.state` every epoch. An element killed at walltime resumes on
resubmission rather than restarting — which matters because the long-window
configurations on CPU are the ones at risk of not fitting in twelve hours.
Elements whose `<tag>.json` exists return immediately, so resubmitting a whole
array is safe.

## Files

| file | role |
|---|---|
| `config.sh` | paths, account, conda env, threading helpers |
| `gen_l63.py` / `gen_l96.py` | batched RK4 generators, sharded memory-mappable output |
| `data_io.py` | shard loading, Δt conversion, split, conditioning builders |
| `manifest.py` | every run as one list; `--stage validate` selects the twenty |
| `train_one.py` | trains one array element, writes posterior samples |
| `forward.py` | true forward model and prior, for EKS |
| `ces_run.py` | EKS → emulator → MCMC, reported as posteriors not R² |
| `flow_posterior.py` | our posterior for the same stored trajectory CES was given |
| `ces_pair.py` | which flow configurations each CES posterior is compared against |
| `ces_report.py` | bias/sd, width, 90% coverage, log score — per observation |
| `plot_ces.py` | pairwise credible contours with the truth and the EKS design |
| `check_validation.py` | acceptance criteria |

## Useful

```bash
python manifest.py --count             # 149
python manifest.py --list              # every run with its array index
python manifest.py --stage validate --list
qstat -u $USER
```


## The CES comparison

Four array elements, one per (system, dataset, window); the 100 MTU Lorenz-96
element is about three core-hours of forward model, the Lorenz-63 elements are
minutes. Cost is the calibration stage: J=100 particles for 20 iterations against
the true forward model is 2000 integrations per observation, which is both the
price of doing the stage the method is named after and the number the
amortization argument is against.

Two properties make the comparison fair rather than merely close.

**The observation is a stored trajectory.** `ces_run.py` takes a held-out θ,
picks one of its stored rows, and forms the CES summary from that row rather than
simulating afresh. `flow_posterior.py` then re-reads the *same row* at whatever
conditioning the flow was trained on. Both methods see literally the same data
and differ only in what they are allowed to extract from it. Simulating
separately would leave a difference between the two observations that no care
elsewhere could remove.

**The calibration stage is a sampler, not an inversion.** Ensemble Kalman
*inversion* collapses the ensemble toward a point, so a design taken from its
last iteration has no spread and a GP fitted to it cannot support an MCMC that
has to explore. The *sampler* adds a prior drift and injected noise, and its
stationary ensemble approximates the posterior. That is why CES uses it, and it
is why the MCMC is initialised from the EKS ensemble rather than from the prior:
the emulator is informative only near its design, and walkers started from the
prior would report the emulator's ignorance instead of the posterior.

Reporting is per observation and contains no R². CES delivers a posterior for one
observation and is not amortized, so an average over many held-out θ imposes a
question the method was never built to answer. `ces_report.py` gives bias in
units of the posterior's own standard deviation, posterior width, 90% interval
coverage, and log density at the truth; `plot_ces.py` gives the pairwise contours
CES itself reports, with the EKS design overlaid so a reader can see whether the
emulator was ever trained near the posterior it reports.
