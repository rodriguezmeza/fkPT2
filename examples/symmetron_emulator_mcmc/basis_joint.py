"""Generate coherent fast-model coefficient targets, sharing CLASS across bins."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from basis_native import NativeBasis, BODY_NAMES
from basis_design import design
from fkpt2_class import class_power_parameters, solver_parameters
from fkpt2_inference import atomic_json, identity, load_config, sha256

SURVEYS=('cmass','desi-bgs','desi-lrg1','desi-lrg2','desi-lrg3','desi-elg','desi-qso')


class JointNative:
    def __init__(self,source,surveys=SURVEYS):
        self.source=Path(source)
        self.models={s:NativeBasis(load_config(self.source/f'configs/{s}_fast.json'),
                                  self.source/f'data/{s}_pk.npz') for s in surveys}
        specifications=[m.config['class'] for m in self.models.values()]
        if any(c != specifications[0] for c in specifications):
            raise ValueError('Shared CLASS requires identical primordial/background specifications')
        if specifications[0].get('z_max_pk',0) < 2:
            raise ValueError('Fix common CLASS time support before sharing computations')

    def spectra(self,point):
        from classy import Class
        first=next(iter(self.models.values()))
        cosmology,_=first.configuration(point)
        redshifts={s:m.config['solver']['zout'] for s,m in self.models.items()}
        specification=class_power_parameters(cosmology,min(redshifts.values()))
        specification['z_pk']=','.join(format(z,'.17g') for z in redshifts.values())
        grid=first.config['spectrum_grid']
        k=np.geomspace(grid['kmin'],grid['kmax'],grid['samples'])
        cosmo=Class()
        try:
            cosmo.set(specification);cosmo.compute(['fourier'])
            background={n:v[-1] for n,v in cosmo.get_background().items()}
            _,native_k,_=cosmo.get_pk_and_k_and_z(nonlinear=False)
            result={}
            for s,model in self.models.items():
                _,settings=model.configuration(point)
                synchronized,cb,neutrinos=solver_parameters(background,redshifts[s],settings)
                if cb or neutrinos:
                    raise ValueError('This workflow uses the original massless-neutrino fast model')
                h=synchronized['h']
                physical=k*h
                if physical[0] < native_k[0]*(1-1e-12) or physical[-1] > native_k[-1]*(1+1e-12):
                    raise ValueError('CLASS does not cover the fixed spectrum grid')
                if np.isclose(physical[0],native_k[0],rtol=1e-12,atol=0):
                    physical[0]=native_k[0]*(1+5e-15)
                physical[-1]=min(physical[-1],native_k[-1]*(1-5e-15))
                power=np.fromiter((cosmo.pk_lin(float(q),redshifts[s]) for q in physical),
                                  dtype=float,count=len(physical))*h**3
                if not np.isfinite(power).all() or np.any(power<=0):
                    raise ValueError('Invalid shared CLASS spectrum')
                result[s]=(k,power,synchronized)
        finally:
            cosmo.struct_cleanup()
        return result

    def predict(self,points):
        first=next(iter(points.values()))
        if any(not np.array_equal(point[:4],first[:4]) for point in points.values()):
            raise ValueError('Joint task cosmologies differ')
        spectra=self.spectra(first)
        return {s:self.models[s].predict_from_spectrum(point,*spectra[s]) for s,point in points.items()}


_WORKER=None
def initialize(source,surveys):
    global _WORKER
    _WORKER=JointNative(source,surveys)
def task(item):
    index,points=item
    return index,_WORKER.predict(points)


def atomic_npz(path,**arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        temporary=Path(stream.name)
        np.savez_compressed(stream,**arrays)
    os.replace(temporary,path)


def generate(source,output,surveys=SURVEYS,count=8192,seed=20261129,workers=8):
    source,output=Path(source),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    designs={};stamps={};ledgers={};buffers={s:[] for s in surveys}
    for s in surveys:
        config=load_config(source/f'configs/{s}_fast.json')
        designs[s]=design(config,count,seed)
        stamps[s]=dict(identity=identity(config,source/f'data/{s}_pk.npz'),
            generator_sha256=sha256(Path(__file__)),
            design_sha256=sha256(Path(__file__).with_name('basis_design.py')),
            basis_native_sha256=sha256(Path(__file__).with_name('basis_native.py')),
            seed=seed,body_names=list(BODY_NAMES),source_config_sha256=sha256(source/f'configs/{s}_fast.json'))
        directory=output/s;directory.mkdir(exist_ok=True);(directory/'chunks').mkdir(exist_ok=True)
        path=directory/'generation.json'
        ledger=json.loads(path.read_text()) if path.exists() else dict(completed=0,chunks=[],metadata=stamps[s])
        if ledger['metadata'] != stamps[s] or ledger['completed']>count:
            raise ValueError('Different native target or a smaller requested design; use another output')
        if ledger.get('planned',0)>count:
            raise ValueError('Cannot shrink an existing design')
        for entry in ledger['chunks']:
            path=directory/'chunks'/entry['name']
            if sha256(path) != entry['sha256']:
                raise ValueError('Native target checkpoint changed')
            with np.load(path,allow_pickle=False) as chunk:
                if not np.array_equal(chunk['X'],designs[s][entry['start']:entry['end']]):
                    raise ValueError('An extended design changed existing points')
        ledgers[s]=ledger
    start=time.monotonic()

    def publish():
        atomic_json(output/'generation.json',dict(planned=count,elapsed_seconds=time.monotonic()-start,
            studies={s:dict(completed=l['completed'],planned=count) for s,l in ledgers.items()},
            source=str(source.resolve()),status='generating'))

    def checkpoint(s):
        if not buffers[s]:return
        ledger=ledgers[s];begin=ledger['completed'];end=begin+len(buffers[s])
        name=f'{begin:06d}-{end:06d}.npz';path=output/s/'chunks'/name
        atomic_npz(path,X=designs[s][begin:end],Y=np.asarray(buffers[s]),metadata=json.dumps(stamps[s]))
        ledger['chunks'].append(dict(name=name,start=begin,end=end,sha256=sha256(path)))
        ledger.update(completed=end,planned=count)
        atomic_json(output/s/'generation.json',ledger)
        buffers[s].clear()
        if end%512==0 or end==count:
            data=[]
            for entry in ledger['chunks']:
                with np.load(output/s/'chunks'/entry['name'],allow_pickle=False) as chunk:data.append(chunk['Y'])
            atomic_npz(output/s/'basis-targets.npz',X=designs[s],Y=np.concatenate(data),metadata=json.dumps(stamps[s]))
        print(f'{s}: {end}/{count}, elapsed {time.monotonic()-start:.1f}s',flush=True)
        publish()

    completed={s:l['completed'] for s,l in ledgers.items()}
    items=((i,{s:x[i] for s,x in designs.items() if i>=completed[s]})
           for i in range(min(completed.values()),count))
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize,initargs=(source,surveys)) as pool:
        pending=deque()
        for _ in range(workers*2):
            item=next(items,None)
            if item is not None:pending.append(pool.submit(task,item))
        while pending:
            index,values=pending.popleft().result()
            for s,value in values.items():
                if index != ledgers[s]['completed']+len(buffers[s]):
                    raise ValueError('Non-contiguous native checkpoint')
                buffers[s].append(value)
                if len(buffers[s])>=64:checkpoint(s)
            if (output/'STOP').exists():break
            item=next(items,None)
            if item is not None:pending.append(pool.submit(task,item))
    for s in surveys:checkpoint(s)
    publish()
    atomic_json(output/'generation-finished.json',dict(
        completed=all(l['completed']==count for l in ledgers.values()),
        counts={s:l['completed'] for s,l in ledgers.items()}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--survey',nargs='+',choices=SURVEYS,default=list(SURVEYS))
    parser.add_argument('--samples',type=int,default=8192)
    parser.add_argument('--seed',type=int,default=20261129)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    generate(args.source.resolve(),args.output.resolve(),args.survey,args.samples,args.seed,args.workers)


if __name__=='__main__':main()
