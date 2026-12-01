#!/usr/bin/env python3
"""Measure native in-memory power convergence, normalization and thread scaling.

Run with PYTHONPATH=python after building the selected native extension.
JSON is evidence, not an automatic scientific-accuracy certificate. No survey
or CLASS downloads are needed. Thread equality failures give a nonzero exit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def difference(actual, reference):
    delta = actual[:, 1:] - reference[:, 1:]
    scale = np.maximum(np.abs(reference[:, 1:]), 1.)
    return {'max_abs_per_multipole': np.max(np.abs(delta), axis=0).tolist(),
            'max_relative_with_unit_floor': np.max(np.abs(delta)/scale, axis=0).tolist(),
            'relative_l2_per_multipole': (np.linalg.norm(delta, axis=0)/np.linalg.norm(reference[:, 1:], axis=0)).tolist()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--label', default='local')
    parser.add_argument('--threads', nargs='+', type=int, default=[1, 2, 4, 8])
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args(argv)
    if args.repeats < 3 or any(t < 1 for t in args.threads):
        parser.error('Use >=3 repeats and positive thread counts')
    import fkpt2
    source = ROOT/'tests/fkpt/Input/pkl_z05.dat'
    k, pk = np.loadtxt(source, unpack=True)
    info = subprocess.run([str(ROOT/'fkpt2'), 'options=make-info'], text=True, capture_output=True, check=True).stdout
    output = {'label': args.label, 'platform': platform.platform(), 'cpu': platform.processor(),
              'logical_cpus': os.cpu_count(), 'python': sys.version, 'numpy': np.__version__,
              'extension_sha256': digest(fkpt2.__file__), 'spectrum_sha256': digest(source),
              'build_info': info, 'environment': {key: os.environ.get(key) for key in
                  ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OMP_PROC_BIND', 'OPENBLAS_NUM_THREADS', 'FKPT2_MAKE_ARGS')},
              'timings': [], 'normalization': {}, 'convergence': {}}
    settings = {'Nk': 48, 'kmin': .01, 'kmax': .25, 'nquadSteps': 256, 'numberThreads': 1}
    cases = {'LCDM power': {}, 'F5 power': {'model': 'HS', 'fR0': 1e-5},
             'DGP power': {'model': 'DGP'},
             'Symmetron power': {'model': 'Symmetron', 'modelOptions': 'beta0=0.7,m0=0.4,a_ssb=0.5'},
             'SymmetronFull power': {'model': 'SymmetronFull', 'modelOptions': 'beta0=0.7,m0=0.4,a_ssb=0.5',
                                     'Nk': 8, 'nquadSteps': 64},
             'LCDM GSM': {'gsm': True, 'Nk': 6, 'nquadSteps': 64, 'Ns': 8, 'smin': 45., 'smax': 115.,
                          'Nr': 3, 'rmin': 45., 'rmax': 115., 'clpt_Nk': 60, 'clpt_kmax': 12.,
                          'NqperLogDecade': 90, 'Nk_qFunctionsQuad': 280, 'gsm_width': 35., 'clpt_b1': .65}}
    for name, extra in cases.items():
        options = {**settings, **extra}
        reference = fkpt2.compute(k, pk, **options)
        tables = ['linear', 'kfunctions', 'kfunctions_nw', 'multipoles']
        tables += list(reference.addon_tables)
        for threads in args.threads:
            parameters = dict(options, numberThreads=threads)
            result = fkpt2.compute(k, pk, **parameters)  # warm-up excluded
            for table in tables:
                np.testing.assert_array_equal(getattr(result, table), getattr(reference, table), err_msg=f'{name}: {table}')
            times = []
            for _ in range(args.repeats):
                started = time.perf_counter()
                result = fkpt2.compute(k, pk, **parameters)
                times.append(time.perf_counter()-started)
            entry = {'case': name, 'threads_requested': threads, 'settings': parameters,
                     'seconds': times, 'median_seconds': statistics.median(times), 'all_tables_equal_to_one_thread': True}
            output['timings'].append(entry)
            print(f'{args.label}: {name}, threads={threads}, median={entry["median_seconds"]:.5f}s', flush=True)
    analytic_k = np.geomspace(1e-6, 30., 601)
    result = fkpt2.compute(analytic_k, analytic_k**-2, Nk=4, nquadSteps=36, numberThreads=1, eps=1e-9)
    expected = np.sqrt(3/(80*np.pi)-result.linear[0, 0]/(2*np.pi**2))
    output['normalization'] = {'spectrum': 'P(k)=1/k^2', 'expected_finite_sigma8': float(expected),
                               'measured_sigma8': result.sigma8, 'relative_error': float(result.sigma8/expected-1)}
    np.testing.assert_allclose(result.sigma8, expected, rtol=1e-6)
    for model, extra in [('LCDM', {}), ('F5', {'model': 'HS', 'fR0': 1e-5}),
                         ('Symmetron', {'model': 'Symmetron', 'modelOptions': 'beta0=0.7,m0=0.4,a_ssb=0.5'})]:
        models = []
        for steps in (64, 128, 256, 512, 800):
            parameters = {**settings, **extra, 'nquadSteps': steps, 'eps': 1e-9}
            models.append((steps, fkpt2.compute(k, pk, **parameters)))
        reference = models[-1][1]
        output['convergence'][model] = {'reference_nquadSteps': 800, 'Nk': 48, 'kmin': .01, 'kmax': .25,
            'comparisons': [{'nquadSteps': steps, **difference(result.multipoles, reference.multipoles)} for steps, result in models[:-1]]}
    reference = fkpt2.compute(k, pk, **settings)
    resampled = []
    # Resample only inside the fixture support; report interpolation choice.
    for samples in (60, 120, 300, 600):
        grid = np.geomspace(k[0], k[-1], samples)
        power = np.exp(np.interp(np.log(grid), np.log(k), np.log(pk)))
        result = fkpt2.compute(grid, power, **settings)
        resampled.append({'samples': samples, 'sigma8': result.sigma8, **difference(result.multipoles, reference.multipoles)})
    output['input_sampling'] = {'method': 'log-linear resampling of supplied fixture over identical endpoints', 'comparisons': resampled}
    direct = fkpt2.compute(k, pk, **{**settings, 'model': 'HS', 'fR0': 1e-5, 'is_PS_input_LCDM': 0})
    output['input_convention'] = {'lcdm_sigma8': reference.sigma8,
        'HS_direct_input_sigma8': direct.sigma8,
        'note': 'Direct HS input uses the same fixture for a normalization test, not a physical HS-spectrum prediction.'}
    angular = fkpt2.compute(k, pk, **{**settings, 'ngausslegpoints': 32})
    output['angular_parameter_scope'] = {
        'core_multipoles_identical_at_ngausslegpoints_16_and_32': bool(np.array_equal(reference.multipoles, angular.multipoles)),
        'note': 'The fkPT core hard-codes 10-node angular loop rules; ngausslegpoints controls the CLPT kernel setup.'}
    # A changed native growth/background parameter does not replace a linear transfer shape.
    changed = fkpt2.compute(k, pk, **{**settings, 'Om': .35, 'h': .72, 'is_PS_input_LCDM': 0})
    output['fixed_transfer_shape'] = {'linear_input_power_identical_when_background_changes':
        bool(np.array_equal(reference.linear[:, :2], changed.linear[:, :2])),
        'sigma8_original': reference.sigma8, 'sigma8_changed_background': changed.sigma8}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')

if __name__ == '__main__':
    main()
