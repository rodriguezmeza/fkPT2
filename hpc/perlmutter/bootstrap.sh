#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$FKPT2_ROOT"
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    echo 'Run bootstrap on a login node with network access, before submitting jobs.' >&2
    exit 2
fi
"${FKPT2_PYTHON:-python3}" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,13), "Use Python 3.11--3.13"'
for tool in gcc g++ make; do command -v "$tool" >/dev/null; done
if [[ ! -e "$FKPT2_VENV" ]]; then
    "${FKPT2_PYTHON:-python3}" -m venv "$FKPT2_VENV"
fi
if [[ ! -x "$FKPT2_VENV/bin/python" ]]; then
    echo "Incomplete environment at $FKPT2_VENV; choose a fresh FKPT2_VENV path." >&2
    exit 2
fi
source "$FKPT2_VENV/bin/activate"
python -c 'import sys; assert sys.prefix != sys.base_prefix; assert (3,11) <= sys.version_info[:2] <= (3,13)'
export CC=gcc CXX=g++
python -m pip install --upgrade pip==25.1.1
python -m pip install -r hpc/perlmutter/requirements.txt
if [[ ${FKPT2_LOCAL:-0} != 1 ]]; then
    # Bind mpi4py to Cray MPICH and Slingshot; do not install a bundled MPI.
    command -v cc >/dev/null
    MPICC='cc -shared' MPI4PY_BUILD_MPICC='cc -shared' python -m pip install \
        --no-cache-dir --no-build-isolation --no-binary=mpi4py mpi4py==4.1.2
fi
export FKPT2_MAKE_ARGS="CC=gcc CLASSLIBON=0 USEGSL=0 CLPTON=1 GSMON=1 EMULATORON=1 MODELSYMMETRONON=1 MODELSYMMETRONFULLON=1 OPENMPMACHINE=${FKPT2_OPENMP:-0}"
read -r -a build_options <<< "$FKPT2_MAKE_ARGS"
make -j "${FKPT2_BUILD_JOBS:-8}" "${build_options[@]}" all fkpt2-emulate
python -m pip install --no-build-isolation --no-deps --editable .
python -m pip check
mkdir -p work/perlmutter
python -m pip freeze --all > work/perlmutter/requirements.resolved.txt
if type module >/dev/null 2>&1; then
    module -t list 2> work/perlmutter/modules.txt
fi
python hpc/perlmutter/smoke.py --record
printf '%s\n' 'Build complete. Prepare the data on this login node, then submit validate.sbatch; see hpc/perlmutter/README.md.'
