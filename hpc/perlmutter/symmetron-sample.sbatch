#!/usr/bin/env bash
#SBATCH --job-name=symmetron-mcmc
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --output=symmetron-mcmc-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the fkPT2 root}"
source hpc/perlmutter/env.sh
unset COBAYA_NOMPI
survey="${1:?Pass cmass or a desi-* sample}"
model="${2:?Pass fast or full}"
shift 2
srun --cpu-bind=cores python -u examples/symmetron_emulator_mcmc/run.py sample \
    --survey "$survey" --model "$model" --expect-mpi "$SLURM_NTASKS" "$@"
