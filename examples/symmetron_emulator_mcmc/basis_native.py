"""Generate exact nuisance-polynomial targets over the unchanged fast prior.

The expensive native solve depends on seven cosmology/gravity coordinates.
Eight coefficient vectors describe all bias/EFT combinations exactly; the
constant residual shot term is projected analytically. No validation targets
are used to build the design or fit these coefficients.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'python'))
from fkpt2_inference import Measurement, PowerObservation, atomic_json, identity, load_config, sha256
from fkpt2_observation import flat_lcdm_background, legendre

BODY_NAMES = ('hubble','omega_b','omega_cdm','As','beta0','m0','a_ssb')
COEFFICIENTS = ('one','b1','b2','b1sq','b1b2','b2sq','eft0','eft2')
NUISANCE_SCALE = np.array([1.,1.5,5.,2.25,7.5,25.,1.,1.])


def nuisance_features(theta):
    theta = np.asarray(theta)
    x, y = theta[...,7]-2, theta[...,8]
    return np.stack([np.ones_like(x),x,y,x*x,x*y,y*y,theta[...,9]/100,theta[...,10]/150],axis=-1)


def geometry(operator, cosmology):
    actual = flat_lcdm_background(cosmology, operator.config['solver']['zout'])
    ratio = actual['h']/operator.fiducial['h']
    parallel = ratio*operator.fiducial['H']/actual['H']
    perpendicular = ratio*actual['D_M']/operator.fiducial['D_M']
    stretch = np.sqrt((operator.mu/parallel)**2+(1-operator.mu**2)/perpendicular**2)
    return parallel, perpendicular, stretch


def project_basis(operator, k, basis, cosmology):
    parallel, perpendicular, stretch = geometry(operator, cosmology)
    true_k = operator.measurement.p[:,None]*stretch
    if true_k.min() < k[0] or true_k.max() > k[-1]:
        raise ValueError('Basis grid does not cover AP/window support')
    true_mu = operator.mu/parallel/stretch
    values = CubicSpline(k,basis,axis=-1,extrapolate=False)(true_k)
    angular = np.einsum('blpm,lm->bpm',values,np.array([legendre(l,true_mu) for l in (0,2,4)]))
    poles = np.einsum('lm,bpm->blp',operator.project,angular)/(parallel*perpendicular**2)
    return np.einsum('alkp,blp->bak',operator.measurement.window,poles).reshape(len(basis),-1)


def shot_projection(operator, cosmology):
    parallel, perpendicular, _ = geometry(operator,cosmology)
    poles = operator.project@np.ones_like(operator.mu)/(parallel*perpendicular**2)
    return np.einsum('alkp,l->ak',operator.measurement.window,poles).ravel()


class NativeBasis:
    def __init__(self, config, data):
        self.config=config
        if (tuple(config['parameters']) != BODY_NAMES+('bias1','bias2','eft0','eft2','shot')
                or config['solver']['model'].lower() != 'symmetron'
                or config['bias_relation'] != 'local_lagrangian'
                or any(config['solver'].get(k,0) != 0 for k in ('alpha4','ctilde','alpha2shot'))
                or config['solver'].get('alpha0shot',1) != 1):
            raise ValueError('Unsupported physical target for the exact nuisance basis')
        self.measurement=Measurement(data,config)
        self.operator=PowerObservation(config,self.measurement)

    def configuration(self, point):
        cosmology=dict(self.config['class'])
        for name,value in zip(BODY_NAMES[:4],point[:4]):
            cosmology[self.config['parameters'][name]['target'][6:]]=float(value)
        settings=dict(self.config['solver'],rsd_basis=True,b1=2.,b2=0.,bs2=-4/7,
                      b3nl=32/315,alpha0=0.,alpha2=0.,pshotp=0.)
        return cosmology,settings

    def predict(self, point):
        from fkpt2_class import linear_spectrum
        cosmology,settings=self.configuration(point)
        grid=self.config.get('spectrum_grid')
        fixed_k=np.geomspace(grid['kmin'],grid['kmax'],grid['samples']) if grid else None
        k,pk,synchronized=linear_spectrum(cosmology,redshift=settings['zout'],k=fixed_k,parameters=settings)
        return self.predict_from_spectrum(point,k,pk,synchronized)

    def predict_from_spectrum(self,point,k,pk,synchronized):
        import fkpt2
        cosmology,settings=self.configuration(point)
        settings.update({n:synchronized[n] for n in ('h','Om','zout')})
        beta,mass,assb=point[4:7]
        def solve(coupling):
            settings['modelOptions']=f'beta0={coupling:.17g},m0={mass:.17g},a_ssb={assb:.17g}'
            result=fkpt2.compute(k,pk,parameters=settings)
            table=result.addon_tables['rsd_basis']
            basis=table[:,1:].reshape(-1,8,3).transpose(1,2,0)
            return project_basis(self.operator,table[:,0],basis,cosmology)
        baseline=solve(0.)
        broken=assb < 1/(1+settings['zout']) and beta != 0
        modified=solve(beta) if broken else baseline.copy()
        return np.stack([baseline,modified-baseline])


def design(config, count, seed):
    """Half uniform full prior; half enriches active/strong forces within it."""
    bounds=np.array([[config['parameters'][n]['min'],config['parameters'][n]['max']] for n in BODY_NAMES])
    sobol=qmc.Sobol(7,scramble=True,seed=seed)
    unit=sobol.random_base2(int(np.ceil(np.log2(count))))[:count]
    points=bounds[:,0]+unit*np.diff(bounds,axis=1)[:,0]
    enriched=np.arange(count)%2 == 1
    points[enriched,4]=bounds[4,1]*np.sqrt(unit[enriched,4])
    points[enriched,5]=np.exp(np.log(bounds[5,0])+unit[enriched,5]*np.log(bounds[5,1]/bounds[5,0]))
    high=min(bounds[6,1],1/(1+config['solver']['zout']))
    points[enriched,6]=bounds[6,0]+unit[enriched,6]*(high-bounds[6,0])
    if len(np.unique(points,axis=0)) != len(points):
        raise ValueError('Duplicate design points')
    return points


_WORKER=None
def initialize(config,data):
    global _WORKER
    _WORKER=NativeBasis(config,data)
def predict(point):
    return _WORKER.predict(point)


def generate(source,output,survey,count=8192,seed=20261129,workers=6):
    config_path=source/f'configs/{survey}_fast.json'
    data=source/f'data/{survey}_pk.npz'
    config=load_config(config_path)
    directory=output/survey
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'basis-targets.npz'
    points=design(config,count,seed)
    stamp=dict(identity=identity(config,data),generator_sha256=sha256(Path(__file__)),
               count=count,seed=seed,body_names=BODY_NAMES,source_config_sha256=sha256(config_path))
    # JSON round trip gives tuple/list equality a single canonical form.
    stamp=json.loads(json.dumps(stamp))
    values=[]
    if path.exists():
        with np.load(path,allow_pickle=False) as bundle:
            if json.loads(str(bundle['metadata'])) != stamp or not np.array_equal(bundle['X'],points):
                raise ValueError('Cannot resume a different native-basis target/design')
            values=list(bundle['Y'])
    def checkpoint():
        with tempfile.NamedTemporaryFile(dir=directory,delete=False) as stream:
            temporary=Path(stream.name)
            np.savez_compressed(stream,X=points,Y=np.asarray(values),metadata=json.dumps(stamp))
        os.replace(temporary,path)
        atomic_json(directory/'generation.json',dict(completed=len(values),planned=count,
            survey=survey,source=str(source),dataset_sha256=sha256(path),elapsed_seconds=time.monotonic()-start))
    start=time.monotonic()
    try:
        with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn'),
                                 initializer=initialize,initargs=(config,data)) as pool:
            # Bounded ordered tasks retain exact design order and deterministic resumption.
            from collections import deque
            remaining=iter(points[len(values):]);pending=deque()
            for _ in range(2*workers):
                point=next(remaining,None)
                if point is not None:pending.append(pool.submit(predict,point))
            while pending:
                values.append(pending.popleft().result())
                if len(values)%32 == 0:
                    checkpoint()
                    print(f'{survey}: {len(values)}/{count}, {time.monotonic()-start:.1f}s',flush=True)
                point=next(remaining,None)
                if point is not None:pending.append(pool.submit(predict,point))
    finally:
        checkpoint()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--survey',nargs='+',required=True)
    parser.add_argument('--samples',type=int,default=8192)
    parser.add_argument('--seed',type=int,default=20261129)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    for survey in args.survey:
        generate(args.source.resolve(),args.output.resolve(),survey,args.samples,args.seed,args.workers)


if __name__ == '__main__':
    main()
