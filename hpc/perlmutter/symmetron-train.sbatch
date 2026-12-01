#!/usr/bin/env bash
#SBATCH --job-name=symmetron-train
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=24:00:00
#SBATCH --output=symmetron-train-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the fkPT2 root}"
source hpc/perlmutter/env.sh
survey="${1:?Pass cmass or a desi-* sample}"
model="${2:?Pass fast or full}"
shift 2
workers="${FKPT2_GENERATION_WORKERS:-$((SLURM_CPUS_PER_TASK / 2))}"
runner=examples/symmetron_emulator_mcmc/run.py
python "$runner" generate --survey "$survey" --model "$model" --workers "$workers" "$@"
OPENBLAS_NUM_THREADS="${FKPT2_TRAIN_THREADS:-8}" MKL_NUM_THREADS="${FKPT2_TRAIN_THREADS:-8}" \
    python "$runner" train --survey "$survey" --model "$model" "$@"
python "$runner" validate --survey "$survey" --model "$model" --workers "$workers" "$@"
