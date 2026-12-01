#!/usr/bin/env bash
# Source this file in every new login shell and every batch job.
FKPT2_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export FKPT2_ROOT
if [[ ${FKPT2_LOCAL:-0} != 1 ]]; then
    if ! type module >/dev/null 2>&1; then
        echo 'NERSC modules unavailable. Use FKPT2_LOCAL=1 only for local serial testing.' >&2
        return 2
    fi
    module load PrgEnv-gnu cray-mpich python
fi
export FKPT2_VENV="${FKPT2_VENV:-$FKPT2_ROOT/.venv-perlmutter}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="$FKPT2_ROOT/work/perlmutter/matplotlib"
mkdir -p "$MPLCONFIGDIR"
if [[ -x "$FKPT2_VENV/bin/python" ]]; then
    source "$FKPT2_VENV/bin/activate"
fi
