#!/usr/bin/env bash
#SBATCH --job-name=fkpt2-mcmc
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --output=fkpt2-mcmc-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the unpacked fkPT2 root}"
source hpc/perlmutter/env.sh
unset COBAYA_NOMPI
example="${1:?Pass gsm, symmetron or symmetron_full}"
shift
# Cobaya writes one communicating chain per rank. Additional arguments may
# include --resume, --backend direct or --max-samples 20 for a short test.
srun --cpu-bind=cores python -u hpc/perlmutter/workflow.py sample "$example" \
    --expect-mpi "$SLURM_NTASKS" "$@"
