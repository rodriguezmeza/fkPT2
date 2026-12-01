#!/usr/bin/env python3
"""Fast native build, package-origin, emulator, and optional MPI checks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import fkpt2
from fkpt2_emulator import export_model
from fkpt2_inference import atomic_json, solver_fingerprint

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--mpi', type=int, help='Required communicator size; launch with srun')
    args = parser.parse_args()
    if args.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        assert comm.Get_size() == args.mpi, (comm.Get_size(), args.mpi)
        assert comm.allreduce(comm.Get_rank()) == args.mpi*(args.mpi-1)//2
        print(f'MPI rank {comm.Get_rank()}/{comm.Get_size()}: {MPI.Get_library_version()}', flush=True)
        return
    assert {'LCDM', 'Symmetron', 'SymmetronFull'} <= set(fkpt2.available_models())
    assert {'clpt', 'gsm', 'emulator'} <= set(fkpt2.available_addons())
    spectrum = ROOT/'tests/fkpt/Input/pkl_z05.dat'
    k, pk = np.loadtxt(spectrum, unpack=True)
    lcdm = fkpt2.compute(k, pk, Nk=4, nquadSteps=36, eps=1e-8)
    for model in ('Symmetron', 'SymmetronFull'):
        zero = fkpt2.compute(k, pk, model=model, modelOptions='beta0=0,m0=0.1,a_ssb=0.5', Nk=4, nquadSteps=36, eps=1e-8)
        # Full uses growing SPT initial conditions; the legacy displacement
        # path has a small decaying transient. Match the Full GR regression.
        tolerance = 4e-4 if model == 'SymmetronFull' else 1e-6
        np.testing.assert_allclose(zero.multipoles, lcdm.multipoles, rtol=tolerance, atol=1e-6)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/'affine.fkem'
        export_model(dict(param_columns=['theta'], bounds=[[-1, 1]], param_mean=[0], param_std=[1],
                          target_mean=[0, 0], target_std=[1, 1], target_transform='linear',
                          coefs=[[[2, -1]]], intercepts=[[.5, .25]]), path)
        np.testing.assert_allclose(fkpt2.Emulator(path).predict([.4]), [1.3, -.15])
    subprocess.run([sys.executable, str(ROOT/'tests/test_perlmutter.py')], check=True)
    subprocess.run([sys.executable, str(ROOT/'tests/test_symmetron_mcmc.py')], check=True)
    stamp = dict(python=sys.executable, prefix=sys.prefix, native_module=fkpt2.__file__, code=solver_fingerprint())
    if args.record:
        if sys.prefix == sys.base_prefix:
            raise RuntimeError('Activate the project virtual environment before recording an install')
        atomic_json(ROOT/'work/perlmutter/install.json', stamp)
    print(json.dumps(stamp, indent=2))
    print('Native GR limit, emulator C runtime and workflow checks passed.')


if __name__ == '__main__':
    main()
