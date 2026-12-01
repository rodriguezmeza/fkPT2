#!/usr/bin/env bash
#SBATCH --job-name=fkpt2-test
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=2
#SBATCH --time=00:15:00
#SBATCH --output=fkpt2-test-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the unpacked fkPT2 root}"
source hpc/perlmutter/env.sh
python hpc/perlmutter/smoke.py
python tests/test_gsm_regression.py --fkpt2 "$FKPT2_ROOT/fkpt2"
python tests/test_symmetron.py --fkpt2 "$FKPT2_ROOT/fkpt2" --python
srun --cpu-bind=cores python hpc/perlmutter/smoke.py --mpi "$SLURM_NTASKS"
