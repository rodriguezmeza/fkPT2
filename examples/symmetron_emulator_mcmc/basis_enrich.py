"""Independent boundary/strong-force training enrichment; priors stay fixed."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import multiprocessing
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.stats import qmc
from basis_joint import SURVEYS,atomic_npz,initialize,task
from basis_native import BODY_NAMES
from fkpt2_inference import atomic_json,identity,load_config,sha256


def design(config,count,seed):
    bounds=np.array([[config['parameters'][n]['min'],config['parameters'][n]['max']] for n in BODY_NAMES])
    unit=qmc.Sobol(7,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(count))))[:count]
    # Repeating row patterns otherwise select dyadic subintervals of Sobol
    # coordinates: e.g. the joint strong/early face covered only 1/8 of h.
    # Randomize assignment to components/faces independently of those bits.
    unit=unit[np.random.default_rng(seed+32452843).permutation(count)]
    points=bounds[:,0]+unit*np.diff(bounds,axis=1)[:,0]
    strong=np.arange(count)%4!=0
    points[strong,4]=np.sqrt(.6**2+unit[strong,4]*(bounds[4,1]**2-.6**2))
    # Cover strong couplings at every allowed mass. One third of the strong
    # rows additionally resolves the low-mass transition; the other two
    # thirds span the entire original mass interval logarithmically.
    mass_upper=np.where(np.arange(count)%4==2,min(.3,bounds[5,1]),bounds[5,1])
    points[strong,5]=np.exp(np.log(bounds[5,0])+unit[strong,5]*np.log(mass_upper[strong]/bounds[5,0]))
    upper=min(.45,bounds[6,1],1/(1+config['solver']['zout']))
    points[strong,6]=bounds[6,0]+unit[strong,6]*(upper-bounds[6,0])
    # Interior points on the boundary faces are needed in addition to the
    # simultaneous corners: strong/early gravity faces span five otherwise
    # free coordinates and cannot be learned from the 128 corners alone.
    for row in range(128,count):
        phase=row%16
        if phase in (0,1):
            axis=(row//16)%4;points[row,axis]=bounds[axis,(row//64)%2]
        elif phase==3:points[row,4]=bounds[4,1]
        elif phase==5:points[row,5]=bounds[5,(row//16)%2]
        elif phase==7:points[row,6]=bounds[6,0]
        elif phase==15:points[row,4]=bounds[4,1];points[row,6]=bounds[6,0]
    corners=np.array(list(itertools.product((0.,1.),repeat=7)))
    points[:min(128,count)]=bounds[:,0]+corners[:min(128,count)]*np.diff(bounds,axis=1)[:,0]
    if not np.all((points>=bounds[:,0])&(points<=bounds[:,1])):raise ValueError('Training design escaped original priors')
    return points


def generate(source,output,surveys,count,seed,workers):
    output.mkdir(parents=True,exist_ok=True);configs={s:load_config(source/f'configs/{s}_fast.json') for s in surveys}
    points={s:design(configs[s],count,seed) for s in surveys};ledgers={};buffers={s:[] for s in surveys}
    for s in surveys:
        directory=output/s;(directory/'chunks').mkdir(parents=True,exist_ok=True)
        stamp=json.loads(json.dumps(dict(identity=identity(configs[s],source/f'data/{s}_pk.npz'),
            generator_sha256=sha256(Path(__file__)),basis_native_sha256=sha256(Path(__file__).with_name('basis_native.py')),
            source_config_sha256=sha256(source/f'configs/{s}_fast.json'),body_names=BODY_NAMES,seed=seed,
            representation='Original native nuisance coefficients; independent strong-force and boundary enrichment')))
        path=directory/'generation.json';ledger=json.loads(path.read_text()) if path.exists() else dict(completed=0,chunks=[],metadata=stamp)
        if ledger['metadata']!=stamp:raise ValueError('Enrichment target/design changed')
        for entry in ledger['chunks']:
            path=directory/'chunks'/entry['name']
            if sha256(path)!=entry['sha256']:raise ValueError('Enrichment checkpoint changed')
            with np.load(path,allow_pickle=False) as data:
                if not np.array_equal(data['X'],points[s][entry['start']:entry['end']]):raise ValueError('Enrichment prefix changed')
        ledgers[s]=ledger
    start=time.monotonic()
    def publish():
        atomic_json(output/'generation.json',dict(studies={s:dict(completed=v['completed'],planned=count) for s,v in ledgers.items()},
            source=str(source),elapsed_seconds=time.monotonic()-start,stage='independent-training-enrichment'))
    def checkpoint(s):
        if not buffers[s]:return
        ledger=ledgers[s];begin=ledger['completed'];end=begin+len(buffers[s]);name=f'{begin:06d}-{end:06d}.npz';path=output/s/'chunks'/name
        atomic_npz(path,X=points[s][begin:end],Y=np.array(buffers[s]),metadata=json.dumps(ledger['metadata']))
        ledger['chunks'].append(dict(name=name,start=begin,end=end,sha256=sha256(path)));ledger.update(completed=end,planned=count);buffers[s].clear()
        atomic_json(output/s/'generation.json',ledger)
        if end//512!=begin//512 or end==count:
            chunks=[]
            for entry in ledger['chunks']:
                with np.load(output/s/'chunks'/entry['name'],allow_pickle=False) as data:chunks.append(data['Y'])
            atomic_npz(output/s/'basis-targets.npz',X=points[s],Y=np.concatenate(chunks),metadata=json.dumps(ledger['metadata']))
        publish();print(s,end,count,flush=True)
    publish();complete={s:l['completed'] for s,l in ledgers.items()}
    items=iter((i,{s:x[i] for s,x in points.items() if i>=complete[s]}) for i in range(min(complete.values()),count))
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(source,surveys)) as pool:
        pending=deque()
        for _ in range(2*workers):
            item=next(items,None)
            if item is not None:pending.append(pool.submit(task,item))
        while pending:
            index,values=pending.popleft().result()
            for s,value in values.items():
                if index!=ledgers[s]['completed']+len(buffers[s]):raise ValueError('Enrichment order changed')
                buffers[s].append(value)
                if len(buffers[s])>=64:checkpoint(s)
            if (output/'STOP').exists():break
            item=next(items,None)
            if item is not None:pending.append(pool.submit(task,item))
    for s in surveys:checkpoint(s)
    atomic_json(output/'generation-finished.json',dict(completed=all(l['completed']==count for l in ledgers.values())))


def merge(base,extra,output):
    output.mkdir(parents=True,exist_ok=True);studies={}
    for s in SURVEYS:
        destination=output/s;destination.mkdir(parents=True,exist_ok=True)
        datasets=[]
        for root in (base,extra):
            path=root/s/'basis-targets.npz'
            if not path.exists():continue
            with np.load(path,allow_pickle=False) as data:
                datasets.append((data['X'][:len(data['Y'])].copy(),data['Y'].copy(),json.loads(str(data['metadata'])),sha256(path)))
        if not datasets:raise ValueError('No native targets for '+s)
        stamp=datasets[0][2]
        for _,_,metadata,_ in datasets[1:]:
            if any(metadata[key]!=stamp[key] for key in ('identity','basis_native_sha256','source_config_sha256')):
                raise ValueError('Cannot merge different physics, data or native runtimes')
        x=np.concatenate([d[0] for d in datasets]);y=np.concatenate([d[1] for d in datasets])
        # Repeated deterministic corner anchors are retained only once.
        _,unique,inverse=np.unique(x,axis=0,return_index=True,return_inverse=True)
        if not np.allclose(y,y[unique[inverse]],rtol=1e-11,atol=1e-7):
            raise ValueError('Repeated native point has inconsistent coefficient targets')
        unique=np.sort(unique);x=x[unique];y=y[unique]
        metadata={**stamp,'training_sources':[dict(metadata=d[2],rows=len(d[1]),sha256=d[3]) for d in datasets],
                  'merge_sha256':sha256(Path(__file__))}
        atomic_npz(destination/'basis-targets.npz',X=x,Y=y,metadata=json.dumps(metadata));studies[s]=dict(completed=len(y),planned=len(y))
        for name in ('preflight.json','preflight.npz','model.npz','validation.json','validation-fresh.json','validation.npz','validation-fresh.npz'):
            path=base/s/name
            if path.exists():shutil.copyfile(path,destination/name)
    atomic_json(output/'generation.json',dict(studies=studies,stage='merged-independent-native-corpora'))
    atomic_json(output/'generation-finished.json',dict(completed=True))
    return min(v['completed'] for s,v in studies.items() if (extra/s/'basis-targets.npz').exists())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('generate','merge'))
    p.add_argument('--source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--survey',nargs='+',choices=SURVEYS,default=list(SURVEYS));p.add_argument('--samples',type=int,default=4096)
    p.add_argument('--seed',type=int,default=20261130);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--base',type=Path);p.add_argument('--extra',type=Path);a=p.parse_args()
    if a.stage=='generate':generate(a.source.resolve(),a.output.resolve(),a.survey,a.samples,a.seed,a.workers)
    else:print(merge(a.base.resolve(),a.extra.resolve(),a.output.resolve()))


if __name__=='__main__':main()
