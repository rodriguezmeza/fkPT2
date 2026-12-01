"""Fit smooth GR and modified-gravity coefficient surfaces, without nuisances.

Model selection uses a reserved component-validation split. The original
128-point production gate is never used for fitting or selecting a candidate.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lstsq
from scipy.spatial.distance import cdist

from basis_native import BODY_NAMES, NUISANCE_SCALE, nuisance_features
from basis_math import powers, polynomial, coordinates, predict_component, coefficient_amplitude, normalization, group_arrays, coefficient_shape, kernel_matrix
from fkpt2_inference import Measurement, atomic_json, load_config, sha256








def fit_polynomial(x,y,degree,condition=1e-13,weights=None):
    exponents=powers(x.shape[1],degree)
    matrix=polynomial(2*x-1,exponents)
    if weights is not None:
        matrix=matrix*weights[:,None];y=y*weights[:,None]
    coefficient,_,rank,_=lstsq(matrix,y,cond=condition,lapack_driver='gelsd')
    if rank != matrix.shape[1] and condition <= 1e-13:
        raise ValueError(f'Polynomial design rank deficient: {rank}/{matrix.shape[1]}')
    return exponents,coefficient






_score_cache={}


def scoring(prediction,truth,config,measurement,x,seed=163,return_parts=False,offset=None):
    """Score actual likelihood errors across 96 original-prior nuisance draws.

    Only component-validation native coefficients enter this selection.
    Neither original nor fresh production gate coordinates are used.
    """
    if offset is not None:prediction=prediction+offset[0];truth=truth+offset[1]
    if not np.all(np.isfinite(prediction)):
        report=dict(max_error_chi2=1e300,mean_error_chi2=1e300,max_abs_delta_loglike=1e300,score=1e300)
        return (report,np.full(8,1e300)) if return_parts else report
    key=(measurement.sha256,json.dumps(config,sort_keys=True),x.shape,x.tobytes(),seed)
    if key not in _score_cache:
        import itertools
        from scipy.stats import qmc
        from basis_native import shot_projection
        from fkpt2_inference import PowerObservation
        limits=np.array([[p['min'],p['max']] for p in config['parameters'].values()])
        unit=np.concatenate([np.array(list(itertools.product((0.,1.),repeat=5))),qmc.Sobol(5,scramble=True,seed=seed).random_base2(6)])
        nuisance=limits[7:,0]+unit*np.diff(limits[7:],axis=1)[:,0]
        theta=np.tile(limits.mean(axis=1),(len(unit),1));theta[:,7:]=nuisance
        feature=nuisance_features(theta);shot=nuisance[:,-1]
        operator=PowerObservation(config,measurement);units=[]
        for point in x:
            cos=dict(config['class'])
            for name,v in zip(BODY_NAMES[:4],point[:4]):cos[config['parameters'][name]['target'][6:]]=v
            units.append(shot_projection(operator,cos))
        if len(_score_cache)>=16:_score_cache.pop(next(iter(_score_cache)))
        _score_cache[key]=(feature,shot,np.array(units)@measurement.whitener.T)
    feature,shot,shot_white=_score_cache[key]
    tw=truth.reshape(len(x),8,-1)@measurement.whitener.T
    ew=(prediction-truth).reshape(len(x),8,-1)@measurement.whitener.T
    data_white=measurement.data@measurement.whitener.T
    gram=ew@ew.transpose(0,2,1);cross=ew@tw.transpose(0,2,1)
    eu=np.einsum('nbd,nd->nb',ew,shot_white);ed=ew@data_white
    error=np.maximum(np.einsum('si,nij,sj->ns',feature,gram,feature,optimize=True),0.)
    residual_dot=np.einsum('si,nbi->nsb',feature,cross,optimize=True)+shot[None,:,None]*eu[:,None,:]-ed[:,None,:]
    linear=np.einsum('sb,nsb->ns',feature,residual_dot)
    component_error=feature[None,:,:]**2*np.diagonal(gram,axis1=1,axis2=2)[:,None,:]
    precision=measurement.policy['precision_scale']
    if measurement.policy['kind']=='sellentin_heavens':
        tt=tw@tw.transpose(0,2,1);tu=np.einsum('nbd,nd->nb',tw,shot_white);td=tw@data_white
        old=np.einsum('si,nij,sj->ns',feature,tt,feature,optimize=True)
        old+=2*shot[None,:]*(tu@feature.T)-2*(td@feature.T)
        old+=shot[None,:]**2*np.sum(shot_white**2,axis=1)[:,None]-2*shot[None,:]*(shot_white@data_white)[:,None]+data_white@data_white
        old=np.maximum(old,0.);mocks=measurement.policy['mocks']
        delta=-.5*mocks*(np.log1p(np.maximum(old+2*linear+error,0)/(mocks-1))-np.log1p(old/(mocks-1)))
        part=-.5*mocks*(np.log1p(np.maximum(old[:,:,None]+2*feature[None,:,:]*residual_dot+component_error,0)/(mocks-1))-np.log1p(old[:,:,None]/(mocks-1)))
    else:
        delta=-precision*(linear+.5*error)
        part=-precision*(feature[None,:,:]*residual_dot+.5*component_error)
    # Retain the conservative bound as a diagnostic, not as an unattainable
    # sign-wise envelope for selecting physically realizable nuisances.
    error_bound=np.einsum('b,nbd->nd',NUISANCE_SCALE,abs(ew))
    residual_bound=np.einsum('b,nbd->nd',NUISANCE_SCALE,abs(tw))+abs(data_white)
    residual_bound+=max(abs(config['parameters']['shot']['min']),abs(config['parameters']['shot']['max']))*abs(shot_white)
    chi_bound=precision*np.sum(error_bound**2,axis=1)
    likelihood_bound=precision*np.sum(error_bound*(residual_bound+.5*error_bound),axis=1)
    report=dict(max_error_chi2=float(precision*error.max()),mean_error_chi2=float(precision*error.mean()),
        max_abs_delta_loglike=float(abs(delta).max()),nuisance_chi2_bound=float(chi_bound.max()),
        nuisance_delta_loglike_bound=float(likelihood_bound.max()),nuisance_draws=len(feature),
        score=float(max(precision*error.max()/.1,abs(delta).max()/.2)),
        score_kind='Actual likelihood over 32 nuisance corners and 64 independent full-prior Sobol draws, at each reserved component body point')
    if not return_parts:return report
    scores=np.maximum(precision*component_error.max(axis=(0,1))/.1,abs(part).max(axis=(0,1))/.2)
    return report,scores


def response_groups(common,choices,dimension):
    arrays={k:v for k,v in common.items() if k.startswith(('gr_','mean_')) or k in
            ('whitener','inverse_whitener','amplitude_floor','mg_norm_kind','coordinate_kind','growth_mean')}
    arrays['group_count']=8
    for b,choice in enumerate(choices):
        for name in ('mg_powers','mg_coefficients','mg_condition','centers','lengths',
                     'rbf_weights','mg_transform','kernel_id','mg_scale','mg_jitter'):
            value=choice.get(name,0.)
            if name in ('mg_coefficients','rbf_weights'):value=value[:,b*dimension:(b+1)*dimension]
            elif name=='mg_scale':value=value[b*dimension:(b+1)*dimension]
            arrays[f'group_{b}_{name}']=value
    return arrays


def stable_factor(matrix,jitter,regularization):
    """Increase only training regularization when a flat kernel loses SPD."""
    value=max(float(jitter),1e-14)
    for _ in range(8):
        candidate=np.array(matrix,order='F',copy=True)
        candidate.flat[::len(candidate)+1]+=value*regularization
        try:return cho_factor(candidate,lower=True,check_finite=False,overwrite_a=True),value
        except np.linalg.LinAlgError:value*=10
    raise np.linalg.LinAlgError('Interpolation kernel remains indefinite after regularization')


def refit_all(arrays,z,g,y,normalized_shapes):
    """Refit selected settings on all native training-design points.

    The independent production gates remain entirely outside this corpus.
    Component test metrics are recorded before this final refit.
    """
    arrays=dict(arrays);n=len(z);body=z[:,4:]
    baseline=y[:,0].reshape(n,-1)
    design=polynomial(2*z[:,:4]-1,arrays['gr_powers'])
    arrays['gr_coefficients']=lstsq(design,baseline,cond=1e-13,lapack_driver='gelsd')[0]
    if 'gr_centers' in arrays:
        matrix=kernel_matrix(cdist(z[:,:4]/arrays['gr_lengths'],z[:,:4]/arrays['gr_lengths'],'sqeuclidean'),int(arrays.get('gr_kernel_id',0)))
        factor,actual=stable_factor(matrix,float(arrays.get('gr_jitter',1e-10)),np.ones(n))
        arrays['gr_centers']=z[:,:4]
        arrays['gr_weights']=cho_solve(factor,baseline-design@arrays['gr_coefficients'],check_finite=False)
        arrays['gr_refit_jitter']=actual
    active=np.flatnonzero(g>1e-5)
    amp,shape=normalized_shapes
    normalized=(((y[active,1]/coefficient_shape(shape)[active])@arrays['whitener'].T)/
        (g[active,None,None]*amp[active,:,None]))
    if 'group_count' in arrays:
        factors={};weight=np.minimum(1.,g[active]/np.quantile(g[active],.8))
        reg=1/weight**2;centers=body[active]
        for b in range(8):
            group=group_arrays(arrays,b);prefix=f'group_{b}_'
            target=normalized[:,b]/group['mg_scale']
            if int(group['mg_transform']):target=np.arcsinh(target)
            design=polynomial(2*centers-1,group['mg_powers'])
            coefficient=lstsq(design*weight[:,None],target*weight[:,None],cond=float(group['mg_condition']),lapack_driver='gelsd')[0]
            arrays[prefix+'mg_coefficients']=coefficient
            if not len(group['centers']):continue
            key=(group['lengths'].tobytes(),int(group['kernel_id']),float(group['mg_jitter']))
            if key not in factors:
                distance=cdist(centers/group['lengths'],centers/group['lengths'],'sqeuclidean')
                matrix=kernel_matrix(distance,int(group['kernel_id']))
                factors[key]=stable_factor(matrix,float(group['mg_jitter']),reg)
            arrays[prefix+'centers']=centers
            factor,actual=factors[key];arrays[prefix+'mg_jitter']=actual
            arrays[prefix+'rbf_weights']=cho_solve(factor,target-design@coefficient,check_finite=False)
        return arrays
    target=normalized.reshape(len(active),-1)/arrays['mg_scale']
    if int(arrays['mg_transform']):target=np.arcsinh(target)
    design=polynomial(2*body[active]-1,arrays['mg_powers'])
    weight=np.minimum(1.,g[active]/np.quantile(g[active],.8))
    arrays['mg_coefficients']=lstsq(design*weight[:,None],target*weight[:,None],cond=float(arrays['mg_condition']),lapack_driver='gelsd')[0]
    if len(arrays['centers']):
        arrays['centers']=body[active]
        distance=cdist(body[active]/arrays['lengths'],body[active]/arrays['lengths'],'sqeuclidean')
        matrix=kernel_matrix(distance,int(arrays['kernel_id']))
        reg=np.maximum(1.,(np.quantile(g[active],.8)/g[active])**2)
        factor,actual=stable_factor(matrix,float(arrays['mg_jitter']),reg)
        arrays['mg_jitter']=actual
        arrays['rbf_weights']=cho_solve(factor,target-design@arrays['mg_coefficients'],check_finite=False)
    return arrays


def component_split(x,config,seed=90117):
    """Fit all exact prior-boundary anchors; reserve interior native designs.

    Prior boundaries have zero measure under the original continuous priors.
    All production validation coordinates remain separate and unchanged.
    """
    bounds=np.array([[config['parameters'][name]['min'],config['parameters'][name]['max']] for name in BODY_NAMES])
    boundary=np.any((x==bounds[:,0])|(x==bounds[:,1]),axis=1)
    anchors=np.flatnonzero(boundary);interior=np.flatnonzero(~boundary)
    cut=len(x)//10
    if len(interior)<2*cut+100:raise ValueError('Insufficient independent interior component-validation targets')
    order=np.random.default_rng(seed).permutation(interior)
    test=order[:cut];validation=order[:2*cut];train=np.concatenate([anchors,order[2*cut:]])
    return train,validation,test,anchors


def fit(source,work,survey,rows=None,normalization_kind=1,final_refit=False,coordinate_kind=0,growth_mean=False):
    directory=work/survey
    config=load_config(source/f'configs/{survey}_fast.json')
    measurement=Measurement(source/f'data/{survey}_pk.npz',config)
    with np.load(directory/'basis-targets.npz',allow_pickle=False) as data:
        n=min(rows or len(data['Y']),len(data['Y']))
        x=data['X'][:n].copy();y=data['Y'][:n].copy();metadata=json.loads(str(data['metadata']))
    if n < 256:raise ValueError('Need >=256 complete component targets')
    z,g=coordinates(x,config,coordinate_kind)
    body=z[:,4:]
    baseline=y[:,0].reshape(n,-1)
    modified=y.sum(axis=1).reshape(n,-1)
    train,validation,test,anchors=component_split(x,config)
    log=[]
    best=None
    for degree in (3,4,5,6,8,10,12):
        if len(powers(4,degree)) > len(train)//3:continue
        try:
            exponents,coefficient=fit_polynomial(z[train,:4],baseline[train],degree)
        except ValueError as error:
            print('Skipped GR degree',degree,error,flush=True)
            continue
        predicted=polynomial(2*z[validation,:4]-1,exponents)@coefficient
        result=scoring(predicted,baseline[validation],config,measurement,x[validation])
        print('GR',degree,result,flush=True)
        log.append(dict(component='GR',degree=degree,**result))
        if best is None or result['score'] < best[0]:best=(result['score'],exponents,coefficient)
    whitening=measurement.whitener*np.sqrt(measurement.policy['precision_scale'])
    amplitudes,shapes=normalization(baseline,whitening,np.zeros(8),normalization_kind)
    floors=np.median(amplitudes[train],axis=0)*1e-5
    amplitudes=np.maximum(amplitudes,floors)
    arrays=dict(gr_powers=best[1],gr_coefficients=best[2],whitener=whitening,
                inverse_whitener=np.linalg.inv(whitening),amplitude_floor=floors,mg_norm_kind=normalization_kind,
                coordinate_kind=coordinate_kind)
    residual_gr=baseline[train]-polynomial(2*z[train,:4]-1,arrays['gr_powers'])@arrays['gr_coefficients']
    gr_best=(best[0],None,None,0,1e-10)
    for scale in (.5,1.,2.):
        lengths=np.array([1.,2.,1.,2.])*scale
        distance=cdist(z[train,:4]/lengths,z[train,:4]/lengths,'sqeuclidean')
        query=cdist(z[validation,:4]/lengths,z[train,:4]/lengths,'sqeuclidean')
        for kind in (0,2,3):
            for jitter in (1e-10,1e-12):
                matrix=kernel_matrix(distance,kind)
                try:factor,actual=stable_factor(matrix,jitter,np.ones(len(matrix)))
                except np.linalg.LinAlgError:continue
                weights=cho_solve(factor,residual_gr,check_finite=False)
                predicted=polynomial(2*z[validation,:4]-1,arrays['gr_powers'])@arrays['gr_coefficients']
                predicted+=kernel_matrix(query,kind)@weights
                result=scoring(predicted,baseline[validation],config,measurement,x[validation])
                print('GR RBF',scale,kind,actual,result,flush=True)
                log.append(dict(component='GR RBF',scale=scale,kernel=kind,jitter=actual,**result))
                if result['score']<gr_best[0]:gr_best=(result['score'],lengths,weights,kind,actual)
    if gr_best[1] is not None:
        arrays.update(gr_centers=z[train,:4],gr_lengths=gr_best[1],gr_weights=gr_best[2],gr_kernel_id=gr_best[3],gr_jitter=gr_best[4])
    offsets=None
    if growth_mean:
        import growth_mean as mean_model
        y_original=y.copy()
        mean_k=np.tile(measurement.x,len(measurement.ells))
        mean_ells=np.repeat(measurement.ells,len(measurement.x))
        tree,loop=mean_model.scaling(x,config,mean_k,mean_ells)
        mean_powers,mean_weights=mean_model.fit_weights(baseline,modified,tree,loop,z,train)
        native_offset=mean_model.offset(baseline,z,tree,loop,mean_powers,mean_weights)
        gr_prediction=predict_component(arrays,z,np.zeros_like(g))
        predicted_offset=mean_model.offset(gr_prediction,z,tree,loop,mean_powers,mean_weights)
        y[:,1]-=native_offset.reshape(y[:,1].shape)
        modified=y.sum(axis=1).reshape(n,-1)
        offsets=(predicted_offset,native_offset)
        arrays.update(growth_mean=1,mean_k=mean_k,mean_ells=mean_ells,mean_powers=mean_powers,mean_weights=mean_weights)
        print('Fitting residual about the growth-response mean',flush=True)
    def score_modified(prediction,truth,config,measurement,points,seed=163,return_parts=False):
        indices=test if seed==7651 else validation
        extra=tuple(o[indices] for o in offsets) if offsets is not None else None
        return scoring(prediction,truth,config,measurement,points,seed,return_parts,extra)
    active=train[g[train]>1e-5]
    if len(active) < 100:raise ValueError('Insufficient active-force targets')
    # Divide only the MG correction; the known beta^2 * duration^2 factor is
    # restored at inference and makes the complete unbroken phase exactly GR.
    normalized=(((y[active,1]/coefficient_shape(shapes)[active])@whitening.T)/(g[active,None,None]*amplitudes[active,:,None])).reshape(len(active),-1)
    gain_reference=np.quantile(g[active],.8)
    regularization=np.maximum(1.,(gain_reference/g[active])**2)
    weight=1/np.sqrt(regularization)
    center=np.average(normalized,axis=0,weights=weight**2)
    scale=np.maximum(np.sqrt(np.average((normalized-center)**2,axis=0,weights=weight**2)),1e-10)
    linear_target=normalized/scale
    target=np.concatenate([linear_target,np.arcsinh(linear_target)],axis=1)
    arrays['mg_scale']=scale
    dimension=normalized.shape[1]
    trends=[(list(range(body.shape[1])),2,condition) for condition in (1e-4,1e-6,1e-8)]
    reduced=[0,1,2,3,4,5,6,8,10,12,14,16,18,19]
    for columns in (reduced,list(range(body.shape[1]))):
        if len(powers(len(columns),3))<=2*len(active):
            trends.extend((columns,3,condition) for condition in (1e-4,1e-6,1e-8))
    selected=None
    raw=[0,1,2,3,4,18,19]
    for degree in range(3,8):
        if len(powers(len(raw),degree))<=.9*len(active):
            trends.extend((raw,degree,condition) for condition in (1e-6,1e-8))
    raw_selected=None
    for columns,degree,condition in trends:
        small,coeff=fit_polynomial(body[active][:,columns],target,degree,condition,weight)
        expo=np.zeros((len(small),body.shape[1]),dtype=np.int16);expo[:,columns]=small
        score=1e300
        for transform in (0,):
            sl=slice(transform*dimension,(transform+1)*dimension)
            trial={**arrays,'mg_powers':expo,'mg_coefficients':coeff[:,sl],
                'centers':np.empty((0,body.shape[1])),'lengths':np.ones(body.shape[1]),
                'rbf_weights':np.empty((0,dimension)),'mg_transform':transform,'kernel_id':0}
            result=score_modified(predict_component(trial,z[validation],g[validation]),modified[validation],config,measurement,x[validation])
            score=min(score,result['score'])
        print('MG trend',len(columns),degree,condition,score,flush=True)
        log.append(dict(component='MG trend',columns=columns,degree=degree,condition=condition,score=score))
        if selected is None or score<selected[0]:selected=(score,expo,coeff,condition)
        if columns==raw and (raw_selected is None or score<raw_selected[0]):
            raw_selected=(score,expo,coeff,condition)
    _,exponents,coefficient,condition=selected
    trend_models=[(exponents,coefficient,condition)]
    if raw_selected is not None and not np.array_equal(raw_selected[1],exponents):
        trend_models.append(raw_selected[1:])
    for degree in (0,1):
        expo,coeff=fit_polynomial(body[active],target,degree,1e-6,weight)
        trend_models.append((expo,coeff,1e-6))
    residual=np.concatenate([target-polynomial(2*body[active]-1,e)@c for e,c,_ in trend_models],axis=1)
    arrays.update(centers=body[active])
    best=None
    part_best=[None]*8
    def keep_parts(candidate,prediction):
        result,scores=score_modified(prediction,modified[validation],config,measurement,x[validation],return_parts=True)
        for b,score in enumerate(scores):
            if part_best[b] is None or score<part_best[b][0]:part_best[b]=(score,candidate,prediction)
        return result
    from basis_ard import optimize_lengths
    initial=np.r_[2.,10.,10.,10.,2.,1.,np.ones(12),10.,10.,np.ones(body.shape[1]-20)]
    optimized_lengths,optimized_jitter=optimize_lengths(body[active],residual[:,:dimension],regularization,initial)
    for trend,(expo,coeff,condition) in enumerate(trend_models):
        for transform in (0,):
            sl=slice(transform*dimension,(transform+1)*dimension)
            candidate={**arrays,'mg_powers':expo,'mg_coefficients':coeff[:,sl],'mg_condition':condition,
                'centers':np.empty((0,body.shape[1])),'lengths':np.ones(body.shape[1]),
                'rbf_weights':np.empty((0,dimension)),'mg_transform':transform,'kernel_id':0}
            prediction=predict_component(candidate,z[validation],g[validation])
            result=keep_parts(candidate,prediction)
            print('MG polynomial',trend,transform,result,flush=True)
            log.append(dict(component='MG polynomial',trend=trend,transform=transform,**result))
            if best is None or result['score']<best[0]:best=(result['score'],candidate)
    settings=[(str(scale),initial*scale,(1e-10,1e-12)) for scale in (.25,.5,1.,2.)]
    settings.extend((f'wide-{scale}',initial*scale,(1e-12,1e-14)) for scale in (4.,8.))
    physical=np.full(body.shape[1],1e6);physical[raw]=[1.,2.,2.,2.,1.,1.,1.]
    settings.extend((f'physical-{scale}',physical*scale,(1e-10,1e-12)) for scale in (.5,1.,2.))
    if np.quantile(optimized_lengths,.7)>.021:
        settings.extend((f'ARD-{scale}',optimized_lengths*scale,(optimized_jitter,1e-12)) for scale in (.5,1.,2.))
    for scale,lengths,jitters in settings:
        distance=cdist(body[active]/lengths,body[active]/lengths,'sqeuclidean')
        for kind in (0,1,2,3):
            matrix=kernel_matrix(distance,kind)
            for jitter in jitters:
                diagonal=jitter*regularization
                matrix.flat[::len(matrix)+1]+=diagonal
                try:
                    factor=cho_factor(matrix,lower=True,check_finite=False)
                    weights=cho_solve(factor,residual,check_finite=False)
                except np.linalg.LinAlgError:
                    print('Singular RBF',kind,scale,jitter,flush=True)
                    matrix.flat[::len(matrix)+1]-=diagonal
                    continue
                for trend,(expo,coeff,condition) in enumerate(trend_models):
                    for transform in (0,):
                        sl=slice(transform*dimension,(transform+1)*dimension)
                        offset=slice((2*trend+transform)*dimension,(2*trend+transform+1)*dimension)
                        candidate={**arrays,'mg_powers':expo,'mg_coefficients':coeff[:,sl],'mg_condition':condition,
                            'lengths':lengths,'rbf_weights':weights[:,offset],
                            'kernel_id':kind,'mg_transform':transform,'mg_jitter':jitter}
                        prediction=predict_component(candidate,z[validation],g[validation])
                        result=keep_parts(candidate,prediction)
                        print('MG RBF',trend,kind,transform,scale,jitter,result,flush=True)
                        log.append(dict(component='MG RBF',trend=trend,kernel=kind,transform=transform,scale=scale,jitter=jitter,**result))
                        if best is None or result['score']<best[0]:best=(result['score'],candidate)
                matrix.flat[::len(matrix)+1]-=diagonal
    if best is None:raise ValueError('No stable RBF fit')
    # Individual nuisance responses need not share the same time/scale
    # interpolation. Coordinate selection minimizes the full likelihood
    # error on the reserved split, beginning with the best complete model.
    options=[];seen=set()
    for _,candidate,prediction in part_best:
        if id(candidate) not in seen:options.append((candidate,prediction));seen.add(id(candidate))
    flat=best[1];combined=predict_component(flat,z[validation],g[validation]).reshape(len(validation),8,-1)
    options.append((flat,combined.reshape(len(validation),-1).copy()))
    choices=[flat]*8;group_score=best[0]
    for _ in range(2):
        for b in range(8):
            old=combined[:,b].copy();chosen=choices[b]
            for candidate,prediction in options:
                combined[:,b]=prediction.reshape(len(validation),8,-1)[:,b]
                result=score_modified(combined.reshape(len(validation),-1),modified[validation],config,measurement,x[validation])
                if result['score']<group_score:
                    group_score=result['score'];chosen=candidate;old=combined[:,b].copy()
            combined[:,b]=old;choices[b]=chosen
    if group_score<best[0]:
        grouped=response_groups(flat,choices,modified.shape[1]//8)
        result=score_modified(predict_component(grouped,z[validation],g[validation]),modified[validation],config,measurement,x[validation])
        print('Response-specific interpolation',result,flush=True)
        log.append(dict(component='MG response-specific',**result))
        if result['score']<best[0]:best=(result['score'],grouped)
    arrays=best[1]
    result=score_modified(predict_component(arrays,z[test],g[test]),modified[test],config,measurement,x[test],seed=7651)
    print('Component selection check',n,result,flush=True)
    if final_refit:
        if growth_mean:
            mean_powers,mean_weights=mean_model.fit_weights(baseline,y_original.sum(axis=1).reshape(n,-1),tree,loop,z,np.arange(n))
            y[:,1]=y_original[:,1]-mean_model.offset(baseline,z,tree,loop,mean_powers,mean_weights).reshape(y[:,1].shape)
            arrays.update(mean_powers=mean_powers,mean_weights=mean_weights)
        arrays=refit_all(arrays,z,g,y,(amplitudes,shapes))
        print('Refit selected settings on all',n,'native design points; independent production gates remain pending',flush=True)
    destination=directory/f'candidate-{n}.npz'
    provenance=dict(native_targets=metadata,training_rows=n,train_indices=train.tolist(),
        validation_indices=validation.tolist(),test_indices=test.tolist(),boundary_anchor_indices=anchors.tolist(),
        training_sha256=sha256(Path(__file__)),math_sha256=mean_model.fingerprint() if growth_mean else sha256(Path(__file__).with_name('basis_math.py')),test_report=result,selection_log=log,
        final_refit_all=final_refit,final_fit_indices=list(range(n)) if final_refit else train.tolist(),
        test_scope='Component selection validation; original/fresh production gate points are separate and never used for fitting',
        representation='Exact nuisance polynomial; GR plus whitened relative MG correction in LCDM growth-response proxy coordinates')
    with tempfile.NamedTemporaryFile(dir=directory,delete=False) as stream:
        temporary=Path(stream.name)
        np.savez_compressed(stream,**arrays,metadata=json.dumps(provenance))
    temporary.replace(destination)
    atomic_json(directory/f'candidate-{n}.json',provenance)
    return destination


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--survey',required=True)
    parser.add_argument('--rows',type=int)
    parser.add_argument('--normalization-kind',type=int,choices=(0,1,2),default=1)
    parser.add_argument('--coordinate-kind',type=int,choices=(0,1),default=0)
    parser.add_argument('--growth-mean',action='store_true')
    parser.add_argument('--refit-all',action='store_true')
    args=parser.parse_args()
    fit(args.source.resolve(),args.work.resolve(),args.survey,args.rows,args.normalization_kind,args.refit_all,args.coordinate_kind,args.growth_mean)


if __name__ == '__main__':main()
