# posterior-from-trajectories

Code, results and figures for

> S. Shamekh and V. Acquaviva, *What Is Observed, Not How Long, Decides Which
> Parameters of a Multiscale Chaotic Model Can Be Identified* (EQ12730).

Conditional normalizing flows are trained to return the posterior over the
parameters of Lorenz-63 and two-scale Lorenz-96 given a stored time series, a
summary of it, or both, and compared against a Gaussian-process emulator with
MCMC and against Calibrate-Emulate-Sample (CES).

## Layout

| directory | what it holds |
|---|---|
| `cluster/` | the pipeline that produced every table and figure of the main text: data generation, the run manifest, training, rescoring, the emulator baseline, CES, reports and figures. Written for NCAR Derecho (PBS array jobs) but every script runs on one machine. |
| `referee/l96/` | the Lorenz-96 100 MTU generator and the matched emulator-versus-flow comparison on the five CES statistics (laptop runs). |
| `referee/l63/` | the Lorenz-63 scripts on the earlier, non-canonical dataset: second-moment summaries, parameter-disjoint splits, within-mode R², the emulator-plus-sampler baseline and its EKI faithfulness check. |
| `results/` | the text and JSON reports the manuscript tables were typed from. |
| `figures/` | `manuscript/` has the nine files the paper includes; `ces_l63_canonical2/` and `ces_l96/` hold every CES overlay (all eight truths, every paired flow); `paper_figs/` has the recovery, pair and seed-bimodality plots; `summary/` has the talk figures. |
| `models/` | the checkpoints behind the figures (three in git now, eighteen more after `scripts/fetch_from_derecho.sh`), and where the rest are. |
| `scripts/` | `fetch_from_derecho.sh`, which copies the figure checkpoints from Derecho. |

## Environment

```bash
conda env create -f environment.yml      # or: pip install -r requirements.txt
conda activate posterior-from-trajectories
```

PyTorch 2.9, nflows 0.14, scikit-learn (Gaussian processes), emcee (MCMC) and
corner. Everything was run on CPU.

## Reproducing the main results (`cluster/`)

`cluster/README.md` explains the stages and the conventions that bite (the
sampling-interval convention, threading, resumable training). In short:

```bash
cd cluster
export DATA_DIR=/path/to/data RUN_DIR=/path/to/runs   # config.sh sets these on Derecho
python gen_l63.py --regime canonical_chaotic --out $DATA_DIR/l63_canonical2_100mtu
python lyapunov_check.py --dataset $DATA_DIR/l63_canonical2_100mtu
python gen_l96.py --out $DATA_DIR/l96_100mtu
python manifest.py --list                               # every run with its index
python train_one.py --index 0 --data-dir $DATA_DIR --run-dir $RUN_DIR --epochs 300
python rescore.py --run-dir $RUN_DIR --data-dir $DATA_DIR    # restrict draws to the prior support
python composites.py --run-dir $RUN_DIR --data-dir $DATA_DIR # hc/b and cb for Lorenz-96
python report.py --run-dir $RUN_DIR                          # -> results/report.txt
python closeout.py coverage; python closeout.py traintime; python closeout.py direction
python emulator_baseline.py --dataset l63_canonical2_100mtu --windows 50 100 500 1000
python ces_run.py --system L63 --dataset l63_canonical2_100mtu --window 1000 --n-truth 8
python ces_pair.py --run-dir $RUN_DIR --data-dir $DATA_DIR
python ces_report.py --run-dir $RUN_DIR; python plot_ces.py --run-dir $RUN_DIR --design
python paper_figs.py --all
```

On Derecho the same sequence is `./submit_all.sh gen2 | full | emulator |
cescanon2 | cespair | cesreport`. Every configuration is trained at three
seeds (42, 101, 102) and reported as three-seed mean and as the seed with the
lowest validation NLL.

## Where each table and figure comes from

| manuscript item | file in `results/` or `figures/` | produced by |
|---|---|---|
| Lorenz-63 and Lorenz-96 R² tables (variables, window, sampling interval, noise, composites) | `report.txt`, `report.json` | `cluster/report.py` after `rescore.py` and `composites.py` |
| 90% coverage of every flow | `closeout_coverage.txt` | `cluster/closeout.py coverage` |
| training and inference cost | `closeout_traintime.txt` | `cluster/closeout.py traintime` |
| least-constrained direction of the X-only posterior | `closeout_direction.txt` | `cluster/closeout.py direction` |
| the inequality check (appendix) | `report.txt` | `cluster/report.py` |
| Lorenz-63, two inference engines, nine statistics | `emulator_l63_canonical2_100mtu.json` | `cluster/emulator_baseline.py` |
| Lorenz-96, two inference engines, five statistics | `referee/referee_c5_l96_ces_results.json`, `referee_c5_l96_flow_results.json` | `referee/l96/referee_c5_l96_ces.py` and `referee_c5_l96_flow.py` |
| CES per-observation tables (bias/sd, width, coverage, log score) and the design ablation | `ces_report.txt`, `ces_posteriors/*.json` | `cluster/ces_run.py`, `flow_posterior.py`, `ces_pair.py`, `ces_report.py` |
| CES overlay figures | `figures/manuscript/ces_*.png`, full sets in `figures/ces_l63_canonical2/` and `figures/ces_l96/` | `cluster/plot_ces.py --design` |
| posterior pair plots, recovery plot, seed bimodality | `figures/manuscript/*.pdf`, `figures/paper_figs/` | `cluster/paper_figs.py` |
| Lorenz-63 emulator dependence on summary coordinates (appendix, earlier dataset) | `referee/referee_c5_l63_emulator_results.json` (mean/sd/correlation), `referee_c5_l63_emulator_moments_results.json` (raw moments) | `referee/l63/referee_c5_emulator_mcmc.py`; the two reference columns (β from ⟨xy⟩/⟨z⟩, gradient-boosted ceiling) were computed interactively from the same summaries and are not scripted |
| chaos filter of the Lorenz-63 prior | `lyapunov_l63_canonical2.npz`, `l63_canonical2_100mtu_manifest.json` | `cluster/lyapunov_check.py`, `gen_l63.py` |

The `ces_posteriors/*.json` files are the per-truth summaries written by
`ces_run.py`; the posterior draws themselves (`ces_*_theta*.npz`) are on
Derecho, see `models/README.md`.

## Data and trained models

Datasets are regenerated by the scripts and are not in git.

| dataset | generator | size | where it is now |
|---|---|---|---|
| `l96_100mtu` (1024 θ × 50 replicates × 110 MTU) | `cluster/gen_l96.py` | ~10 core-hours, tens of GB | Derecho `$DATA_DIR` |
| `l63_canonical2_100mtu`, `l63_canonical_100mtu`, `l63_paper_100mtu` | `cluster/gen_l63.py` | minutes each | Derecho `$DATA_DIR` |
| `l96_long_100mtu` (the referee-round Lorenz-96 set) | `referee/l96/generate_l96_long.py` | ~10 core-hours | external drive; set `L96_LONG_DATA` |
| `l63_LATENT_GMM_dt1_T1000_w28_easy.npz` (earlier Lorenz-63 set) | `referee/l63/data_l63_v1.py` with `L63_config_latent_params_v0.json` | 1.2 GB | laptop, `L63/data/` |

Checkpoints: `models/README.md` lists the flows kept in git. The three
Lorenz-96 summary flows are here now; `scripts/fetch_from_derecho.sh` adds the
eighteen cluster checkpoints behind the figures (six configurations, three
seeds, about 40 MB) so they can be committed. Posterior draws and the other
328 runs stay on Derecho; `--with-draws` fetches the draws for local use only.

## Citation

Please cite the paper. A Zenodo DOI for this repository and for the
checkpoint archive will be added on acceptance.
