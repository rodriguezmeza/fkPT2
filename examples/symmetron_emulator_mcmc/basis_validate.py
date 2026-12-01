"""Apply the original accuracy gates and a separately seeded fresh check."""
import argparse
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from basis_model import BasisEmulator
from fkpt2_inference import (DirectModel, atomic_json, identity, latin_hypercube,
                             load_config, predictions, sha256)


def native_truth(config,data,points,workers,cache=None):
    """Cache only native truth, keyed by exact inputs and the native identity.

    Neither predictions nor emulator gate decisions are cached. Validation
    targets remain outside the training corpus for every refinement round.
    """
    points=np.ascontiguousarray(points,dtype=np.float64)
    stamp=identity(config,data)
    point_hash=hashlib.sha256(points.tobytes()).hexdigest()
    stamp=json.loads(json.dumps(stamp))
    metadata=dict(identity=stamp,points_sha256=point_hash,shape=list(points.shape),
                  scope='Independent native validation targets; never training data')
    if cache is None:return np.array(list(predictions(config,data,points,workers)))
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()
    path=cache/f'{key}.npz';report=path.with_suffix('.json')
    with (cache/f'{key}.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists() and report.exists():
            record=json.loads(report.read_text())
            if record.get('metadata')!=metadata or sha256(path)!=record.get('npz_sha256'):
                raise ValueError('Native validation cache identity/checksum changed')
            with np.load(path,allow_pickle=False) as bundle:
                if not np.array_equal(bundle['X'],points):raise ValueError('Native validation cache points changed')
                truth=bundle['truth'].copy()
            if truth.ndim!=2 or len(truth)!=len(points) or not np.isfinite(truth).all():
                raise ValueError('Invalid native validation cache targets')
            return truth
        truth=np.array(list(predictions(config,data,points,workers)))
        if truth.ndim!=2 or len(truth)!=len(points) or not np.isfinite(truth).all():
            raise ValueError('Invalid independent native validation targets')
        with tempfile.NamedTemporaryFile(dir=cache,delete=False) as stream:
            temporary=Path(stream.name);np.savez_compressed(stream,X=points,truth=truth)
        temporary.replace(path)
        atomic_json(report,dict(metadata=metadata,npz_sha256=sha256(path)))
        return truth


def numerical_check(config,data,directory):
    path=directory/'preflight.json'
    stamp=identity(config,data)
    if path.exists():
        previous=json.loads(path.read_text())
        if previous.get('identity')==stamp and previous.get('passed') is True:return previous
    point=np.array([p['ref'] for p in config['parameters'].values()])
    start=time.monotonic();direct=DirectModel(config,data)
    base=direct.predict(point)
    refined=copy.deepcopy(config)
    for name in ('Nk','nquadSteps','variance_points'):
        if name in refined['solver']:refined['solver'][name]*=2
    refined['angular_points']*=2
    if 'spectrum_grid' in refined:refined['spectrum_grid']['samples']*=2
    for name in ('k_per_decade_for_pk','k_per_decade_for_bao'):
        if name in refined['class']:refined['class'][name]*=2
    if 'tol_perturbations_integration' in refined['class']:
        refined['class']['tol_perturbations_integration']*=.1
    fine=DirectModel(refined,data).predict(point)
    residual=direct.measurement.whitener@(base-fine)
    chi=float(direct.measurement.policy['precision_scale']*(residual@residual))
    report=dict(identity=stamp,passed=bool(chi<=config['validation']['max_numerical_chi2']),
        numerical_chi2=chi,elapsed_seconds=time.monotonic()-start,
        scope='Reference-point refinement of loop, variance, angular and CLASS/input sampling; not a global numerical-error guarantee')
    np.savez_compressed(directory/'preflight.npz',theta=point,base=base,refined=fine)
    atomic_json(path,report)
    return report


def validate(source,work,survey,workers=8,round_index=0,native_cache=None):
    config_path=source/f'configs/{survey}_fast.json'
    data=source/f'data/{survey}_pk.npz';directory=work/survey
    config=load_config(config_path)
    paths=[directory/'validation.json',directory/'validation-fresh.json']
    for path in paths:atomic_json(path,dict(passed=False,status='validation running'))
    emulator=BasisEmulator(config_path,data,directory,require_gate=False)
    numerical=numerical_check(config,data,directory)
    measurement=emulator.measurement;limits=config['validation']
    with np.load(directory/'basis-targets.npz',allow_pickle=False) as targets:
        training_x=targets['X'][:len(targets['Y'])]
    reports=[]
    for path,offset in zip(paths,(1000003,2000003+104729*round_index)):
        points=latin_hypercube(config,limits['samples'],config['training']['seed']+offset)
        if any(np.any(np.all(training_x==point[:7],axis=1)) for point in points):
            raise ValueError('A validation body point overlaps the coefficient design')
        truth=native_truth(config,data,points,workers,native_cache)
        prediction=emulator.predict(points)
        white=(prediction-truth)@measurement.whitener.T
        errors=measurement.policy['precision_scale']*np.sum(white*white,axis=1)
        delta=np.array([measurement.logp(p)-measurement.logp(t) for p,t in zip(prediction,truth)])
        maximum=float(errors.max());max_delta=float(abs(delta).max())
        passed=bool(maximum<=limits['max_emulator_chi2'] and max_delta<=limits['max_abs_delta_loglike']
                    and numerical['passed'])
        report=dict(passed=passed,identity=identity(config,data),model_sha256=emulator.model_sha256,
            math_sha256=emulator.metadata['math_sha256'],validation_samples=len(points),
            max_emulator_chi2=maximum,mean_emulator_chi2=float(errors.mean()),
            max_abs_delta_loglike=max_delta,reference_numerical_chi2=numerical['numerical_chi2'],
            limits=limits,seed=config['training']['seed']+offset,
            scope='Original full-prior likelihood and prediction-error gates; independent native targets; no native fallback in emulator predictions')
        np.savez_compressed(path.with_suffix('.npz'),X=points,truth=truth,prediction=prediction,
                            error_chi2=errors,delta_loglike=delta)
        atomic_json(path,report);reports.append(report)
        print(survey,path.name,json.dumps(report),flush=True)
    return bool(all(r['passed'] for r in reports))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--survey',required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--round-index',type=int,default=0)
    parser.add_argument('--native-cache',type=Path)
    args=parser.parse_args()
    if not validate(args.source.resolve(),args.work.resolve(),args.survey,args.workers,args.round_index,args.native_cache):
        raise SystemExit('Original/fresh accuracy gates failed; emulator-only sampling remains disabled')


if __name__=='__main__':main()
