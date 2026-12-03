#!/bin/bash
# Shared configuration for the NCAR Derecho / Casper runs.
# Source this from every job script.

export PROJECT="UCLB0017"
export CONDA_ENV="${CONDA_ENV:-mcs_ml}"   # override with CONDA_ENV=... if needed

export CODE_DIR=/glade/work/sshamekh/param-estim
export DATA_DIR=/glade/derecho/scratch/sshamekh/param-estim-data
export RUN_DIR=$DATA_DIR/runs          # checkpoints, results json
export LOG_DIR=$CODE_DIR/logs

mkdir -p "$DATA_DIR" "$RUN_DIR" "$LOG_DIR"

# Threading is set PER JOB, not globally, because the two workload types want
# opposite things.  Data generation, the emulator and the samplers spread work
# across processes and want one thread each, or the processes fight for cores.
# Training is a single PyTorch process on CPU and wants every core it has.
# Call one of these from the job script after sourcing this file.
pe_threads_single() {          # for multiprocessing workloads
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
           VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
}
pe_threads_all() {             # for single-process PyTorch training
    local n=${1:-${NCPUS:-8}}
    export OMP_NUM_THREADS=$n OPENBLAS_NUM_THREADS=$n MKL_NUM_THREADS=$n \
           VECLIB_MAXIMUM_THREADS=$n NUMEXPR_NUM_THREADS=$n
}

# Activate only if we are not already in the target environment, and make
# `conda activate` available in a non-interactive shell first -- a job script
# gets no interactive profile, so the shell function may not be defined.
# Do NOT purge modules here: purging removes the conda module itself, after
# which `conda` is no longer a shell function and activation fails obscurely.
if [ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]; then
    module load conda 2>/dev/null || true
    if command -v conda >/dev/null 2>&1; then
        __cb=$(conda info --base 2>/dev/null || true)
        if [ -n "$__cb" ] && [ -f "$__cb/etc/profile.d/conda.sh" ]; then
            . "$__cb/etc/profile.d/conda.sh"
        fi
        conda activate "$CONDA_ENV"
    else
        echo "config.sh: conda not found -- activate $CONDA_ENV before sourcing" >&2
        return 1 2>/dev/null || exit 1
    fi
fi

export PYTHONPATH=$CODE_DIR:$CODE_DIR/cluster:${PYTHONPATH:-}
