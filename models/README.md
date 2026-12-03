# Trained models

Only a few checkpoints are needed to reproduce the figures; the tables are
reproduced from the per-run JSON files in `results/`, not from checkpoints.

## In this repository

`l96_referee_c5/nflow_l96_ces_direct_{10,50,100}MTU.pt`
: `ConditionalNF_Direct` flows conditioned on the five CES summary statistics of
  Lorenz-96 at 10, 50 and 100 MTU (`referee/l96/referee_c5_l96_flow.py`). These are
  the "flow" rows of the table *Lorenz-96, two inference engines given the same
  five summary statistics*. Load with
  `torch.load(path)["net"]` (the file also stores the optimizer state).

## On NCAR Derecho (not in git)

Every other result in the paper comes from the array runs of `cluster/`, whose
outputs are in `$DATA_DIR/runs` on Derecho (`cluster/config.sh`). Each run tag
has four files:

| file | contents |
|---|---|
| `<tag>.pt` | `{"net": state_dict}` of the flow (1 to 2 MB) |
| `<tag>.json` | metrics, seed, timing, coverage |
| `<tag>_samples.npz` | 2000 posterior draws per held-out observation |
| `<tag>_standardisation.npz` | conditioning-vector mean and sd used at training |

`scripts/fetch_from_derecho.sh` copies `<tag>.pt`, `<tag>.json` and
`<tag>_standardisation.npz` for the six configurations that appear in figures,
all three seeds each, into `derecho_runs/` (about 40 MB), where `.gitignore`
lets them be committed. The draws (`*_samples.npz`, `ces_*.npz`) are large and
stay out of git; `--with-draws` fetches them for local use. Archive the full
run set to `/glade/work` or Zenodo before Derecho's scratch purge removes it.
