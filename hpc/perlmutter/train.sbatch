#!/usr/bin/env bash
#SBATCH --job-name=fkpt2-train
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=12:00:00
#SBATCH --output=fkpt2-train-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the unpacked fkPT2 root}"
source hpc/perlmutter/env.sh
example="${1:?Pass gsm, symmetron or symmetron_full}"
shift
# Perlmutter allocates two hardware threads per physical CPU core.
workers="${FKPT2_GENERATION_WORKERS:-$((SLURM_CPUS_PER_TASK / 2))}"
python hpc/perlmutter/workflow.py generate "$example" --workers "$workers" "$@"
# Training is a single NumPy process; use a bounded BLAS thread pool here.
OPENBLAS_NUM_THREADS="${FKPT2_TRAIN_THREADS:-8}" MKL_NUM_THREADS="${FKPT2_TRAIN_THREADS:-8}" \
    python hpc/perlmutter/workflow.py train "$example" "$@"
python hpc/perlmutter/workflow.py validate "$example" --workers "$workers" "$@"
