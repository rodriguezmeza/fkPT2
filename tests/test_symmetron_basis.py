"""Contracts for the exact nuisance decomposition and emulator-only inference."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/symmetron_emulator_mcmc'))
import basis_native as native
import basis_model as models
import basis_math as math
import run as studies
from fkpt2_inference import PowerObservation,sha256
from fkpt2_observation import flat_lcdm_background


class BasisTests(unittest.TestCase):
    def test_proposal_covariance_is_invariant_to_amplitude_and_shot_units(self):
        from basis_proposal import covariance_factor,set_covariance
        correlation=np.array([[1.,.4,-.2],[.4,1.,.1],[-.2,.1,1.]])
        sigma=np.array([1e-9,1e4,.1])
        covariance=sigma[:,None]*correlation*sigma[None,:]
        scales,lower=covariance_factor(covariance)
        transform=scales[:,None]*lower
        np.testing.assert_allclose(transform@transform.T,covariance,rtol=3e-15,atol=0)
        stub=SimpleNamespace(d=lambda:3,i_of_j=np.array([2,0,1]),j_start=[0],
                             proposer=[SimpleNamespace(n=3)],log=Mock())
        set_covariance(stub,covariance)
        expected=covariance[np.ix_(stub.i_of_j,stub.i_of_j)]
        np.testing.assert_allclose(stub.transform[0]@stub.transform[0].T,expected,rtol=3e-15,atol=0)
        np.testing.assert_array_equal(stub.propose_matrix,covariance)

    def test_scaled_covariance_check_still_rejects_indefinite_or_asymmetric_matrices(self):
        from basis_proposal import covariance_factor
        with self.assertRaises(np.linalg.LinAlgError):
            covariance_factor(np.array([[1.,2.],[2.,1.]]))
        sigma=np.array([1e-9,1e4])
        with self.assertRaisesRegex(ValueError,'symmetric'):
            covariance_factor(sigma[:,None]*np.array([[1.,.2],[.3,1.]])*sigma[None,:])
        with self.assertRaisesRegex(ValueError,'positive'):
            covariance_factor(np.diag([1.,0.]))

    def test_production_mixture_components_cover_their_free_prior_coordinates(self):
        import basis_joint
        for survey,z in zip(studies.SURVEYS,(.57,.295,.51,.706,.919,1.317,1.491)):
            config=studies.profile(survey,'fast',z)
            before=json.dumps(config,sort_keys=True)
            bounds=np.array([[config['parameters'][n]['min'],config['parameters'][n]['max']] for n in native.BODY_NAMES])
            x=basis_joint.design(config,4096,20261129)
            np.testing.assert_array_equal(x,basis_joint.design(config,8192,20261129)[:4096])
            unit=(x-bounds[:,0])/np.diff(bounds,axis=1)[:,0]
            self.assertTrue(np.all(unit[::2].min(axis=0)<.01))
            self.assertTrue(np.all(unit[::2].max(axis=0)>.99))
            self.assertTrue(np.all(unit[1::2,:4].min(axis=0)<.01))
            self.assertTrue(np.all(unit[1::2,:4].max(axis=0)>.99))
            log_mass=np.log(x[1::2,5]/bounds[5,0])/np.log(bounds[5,1]/bounds[5,0])
            self.assertLess(log_mass.min(),.01);self.assertGreater(log_mass.max(),.99)
            self.assertEqual(json.dumps(config,sort_keys=True),before)

    def test_strong_early_face_spans_every_free_coordinate(self):
        import basis_enrich
        config=studies.profile('cmass','fast',.57)
        bounds=np.array([[config['parameters'][n]['min'],config['parameters'][n]['max']] for n in native.BODY_NAMES])
        x=basis_enrich.design(config,4096,20261130)
        rows=np.arange(len(x));face=(rows>=128)&(rows%16==15)
        free=np.column_stack([(x[face,:4]-bounds[:4,0])/np.diff(bounds[:4],axis=1)[:,0],
            np.log(x[face,5]/bounds[5,0])/np.log(bounds[5,1]/bounds[5,0])])
        self.assertTrue(np.all(free.min(axis=0)<.05),free.min(axis=0))
        self.assertTrue(np.all(free.max(axis=0)>.95),free.max(axis=0))
        self.assertTrue(np.all(x[face,4]==bounds[4,1]))
        self.assertTrue(np.all(x[face,6]==bounds[6,0]))

    def test_component_selection_fits_boundary_anchors_and_reserves_interior_points(self):
        import basis_enrich
        from basis_fit import component_split
        config=studies.profile('cmass','fast',.57)
        x=np.concatenate([native.design(config,512,6127),basis_enrich.design(config,512,8721)])
        bounds=np.array([[config['parameters'][n]['min'],config['parameters'][n]['max']] for n in native.BODY_NAMES])
        train,validation,test,anchors=component_split(x,config)
        boundary=np.any((x==bounds[:,0])|(x==bounds[:,1]),axis=1)
        self.assertGreater(len(anchors),128)
        self.assertTrue(np.all(boundary[anchors]))
        self.assertTrue(set(anchors)<=set(train))
        self.assertFalse(boundary[validation].any())
        self.assertFalse(set(train)&set(validation))
        self.assertTrue(set(test)<=set(validation))
        np.testing.assert_array_equal(np.sort(np.r_[train,validation]),np.arange(len(x)))
        # Without explicit anchors, retain the original independent split.
        interior=native.design(config,512,1903)
        old=np.random.default_rng(90117).permutation(len(interior));cut=len(interior)//10
        a,b,c,d=component_split(interior,config)
        np.testing.assert_array_equal(a,old[2*cut:]);np.testing.assert_array_equal(b,old[:2*cut])
        np.testing.assert_array_equal(c,old[:cut]);self.assertEqual(len(d),0)

    def test_multi_nuisance_selection_matches_actual_likelihoods(self):
        import basis_fit
        from fkpt2_inference import Measurement
        config=studies.profile('cmass','fast',.57)
        x=native.design(config,256,6318)[:3]
        rng=np.random.default_rng(2187)
        truth=rng.normal(size=(3,8,3));prediction=truth+.01*rng.normal(size=truth.shape)
        unit=np.array([1.2,-.2,.1])
        white=np.array([[.1,0,0],[.03,.2,0],[-.01,.04,.3]])
        for policy in [dict(kind='gaussian',precision_scale=.91),
                       dict(kind='sellentin_heavens',precision_scale=1.,mocks=2048)]:
            measurement=SimpleNamespace(data=np.array([2.,-1.,.3]),whitener=white,
                policy=policy,sha256='nuisance-contract-'+policy['kind'])
            with patch('fkpt2_inference.PowerObservation'),patch.object(native,'shot_projection',return_value=unit):
                report,parts=basis_fit.scoring(prediction.reshape(3,-1),truth.reshape(3,-1),config,
                    measurement,x,return_parts=True,seed=3182)
            key=(measurement.sha256,json.dumps(config,sort_keys=True),x.shape,x.tobytes(),3182)
            feature,shot,_=basis_fit._score_cache[key]
            self.assertEqual(len(feature),96)
            errors=[];deltas=[];component=[]
            for i in range(len(x)):
                for f,s in zip(feature,shot):
                    t=f@truth[i]+s*unit;p=f@prediction[i]+s*unit
                    e=white@(p-t);errors.append(policy['precision_scale']*(e@e))
                    deltas.append(Measurement.logp(measurement,p)-Measurement.logp(measurement,t))
                    scores=[]
                    for b in range(8):
                        one=t+f[b]*(prediction[i,b]-truth[i,b]);err=white@(one-t)
                        scores.append(max(policy['precision_scale']*(err@err)/.1,
                            abs(Measurement.logp(measurement,one)-Measurement.logp(measurement,t))/.2))
                    component.append(scores)
            np.testing.assert_allclose(report['max_error_chi2'],max(errors),rtol=1e-8,atol=1e-10)
            np.testing.assert_allclose(report['max_abs_delta_loglike'],np.max(np.abs(deltas)),rtol=2e-6,atol=2e-7)
            np.testing.assert_allclose(parts,np.max(component,axis=0),rtol=2e-6,atol=2e-6)

    def test_serialized_mixture_kernels_restore_gr_and_modified_response(self):
        from scipy.spatial.distance import cdist
        rng=np.random.default_rng(8217)
        body=rng.random((7,20));z=np.column_stack([rng.random((7,4)),body])
        centers=rng.random((5,20));weights=rng.normal(size=(5,8));gr_weights=rng.normal(size=(5,8))
        arrays=dict(gr_powers=np.zeros((1,4),int),gr_coefficients=np.zeros((1,8)),
            gr_centers=z[:5,:4],gr_lengths=np.ones(4),gr_weights=gr_weights,gr_kernel_id=2,
            mg_powers=np.zeros((1,20),int),mg_coefficients=np.zeros((1,8)),centers=centers,
            lengths=np.ones(20),rbf_weights=weights,mg_scale=np.ones(8),kernel_id=3,
            whitener=np.eye(1),inverse_whitener=np.eye(1),amplitude_floor=np.ones(8),mg_norm_kind=0)
        def kernel(d,scale):
            radius=np.sqrt(5*d)
            return np.exp(-.5*d)+scale*(1+radius+radius**2/3)*np.exp(-radius)
        baseline=kernel(cdist(z[:,:4],z[:5,:4],'sqeuclidean'),.01)@gr_weights
        expected=baseline+.2*(kernel(cdist(body,centers,'sqeuclidean'),.0001)@weights)*np.maximum(abs(baseline),1)
        with patch.dict(sys.modules,{'fkpt2':SimpleNamespace(compute=Mock(side_effect=AssertionError('Native call')))}):
            np.testing.assert_allclose(math.predict_component(arrays,z,np.zeros(7)),baseline,rtol=1e-13,atol=1e-13)
            np.testing.assert_allclose(math.predict_component(arrays,z,np.full(7,.2)),expected,rtol=1e-13,atol=1e-13)

    def test_emulator_sampling_cannot_start_when_one_cohort_gate_fails(self):
        import basis_sample
        config=studies.profile('cmass','fast',.57)
        info=dict(sampler={'mcmc':{}},params={n:{'ref':{}} for n in config['parameters']})
        mpi=SimpleNamespace(COMM_WORLD=SimpleNamespace(Get_size=lambda:4))
        run_sampler=Mock()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with patch.dict(sys.modules,{'mpi4py':SimpleNamespace(MPI=mpi),
                    'cobaya.mpi':SimpleNamespace(is_main_process=lambda:True,share_mpi=lambda x:x),
                    'cobaya.run':SimpleNamespace(run=run_sampler)}),\
                 patch.object(basis_sample,'paths',return_value=(root/'config',root/'data',root/'output')),\
                 patch.object(basis_sample,'load_config',return_value=config),\
                 patch.object(basis_sample,'cobaya_info',return_value=info),\
                 patch.object(basis_sample,'all_gates',side_effect=ValueError('One dataset failed its accuracy gate')):
                with self.assertRaisesRegex(RuntimeError,'One dataset failed'):
                    basis_sample.sample(root,'cmass',4)
                run_sampler.assert_not_called()
                self.assertFalse((root/'output/run-emulator.json').exists())

    def test_flat_kernel_refit_recovers_positive_definiteness(self):
        from basis_fit import stable_factor
        matrix=np.ones((12,12))-np.eye(12)*1e-12
        (factor,lower),actual=stable_factor(matrix,1e-14,np.ones(12))
        self.assertTrue(lower);self.assertGreater(actual,1e-14)
        l=np.tril(factor)
        np.testing.assert_allclose(l@l.T,matrix+actual*np.eye(12),atol=2e-14,rtol=2e-14)

    def test_independent_sampling_still_rejects_its_own_failed_accuracy_gate(self):
        import basis_sample
        config=studies.profile('desi-qso','fast',1.491)
        info=dict(sampler={'mcmc':{}},params={n:{'ref':{}} for n in config['parameters']})
        mpi=SimpleNamespace(COMM_WORLD=SimpleNamespace(Get_size=lambda:4))
        run_sampler=Mock()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with patch.dict(sys.modules,{'mpi4py':SimpleNamespace(MPI=mpi),
                    'cobaya.mpi':SimpleNamespace(is_main_process=lambda:True,share_mpi=lambda x:x),
                    'cobaya.run':SimpleNamespace(run=run_sampler)}),\
                 patch.object(basis_sample,'paths',return_value=(root/'config',root/'data',root/'output')),\
                 patch.object(basis_sample,'load_config',return_value=config),\
                 patch.object(basis_sample,'cobaya_info',return_value=info),\
                 patch.object(basis_sample,'BasisEmulator',side_effect=ValueError('Selected study failed its native gate')):
                with self.assertRaisesRegex(RuntimeError,'Selected study failed'):
                    basis_sample.sample(root,'desi-qso',4,independent_study=True)
                run_sampler.assert_not_called()
                self.assertFalse((root/'output/run-emulator.json').exists())

    def test_independent_study_gate_loads_the_selected_fingerprinted_model(self):
        import basis_sample
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            checked=SimpleNamespace(stamp={'target':'original'},model_sha256='validated-weights')
            with patch.object(basis_sample,'BasisEmulator',return_value=checked) as loader:
                cohort=basis_sample.study_gate(root,'desi-qso')
            loader.assert_called_once_with(*basis_sample.paths(root,'desi-qso'))
            self.assertEqual(cohort,{'desi-qso':dict(identity=checked.stamp,model_sha256=checked.model_sha256)})

    def test_enrichment_covers_boundaries_without_modifying_any_prior(self):
        import basis_enrich
        for survey,z in zip(studies.SURVEYS,(.57,.295,.51,.706,.919,1.317,1.491)):
            config=studies.profile(survey,'fast',z)
            bounds=np.array([[config['parameters'][n]['min'],config['parameters'][n]['max']] for n in native.BODY_NAMES])
            points=basis_enrich.design(config,512,68291)
            self.assertTrue(np.all((points>=bounds[:,0])&(points<=bounds[:,1])))
            self.assertEqual(len(np.unique(points[:128],axis=0)),128)
            self.assertTrue(np.all((points[:128]==bounds[:,0])|(points[:128]==bounds[:,1])))
            strong=(np.arange(len(points))%4!=0)&(np.arange(len(points))>=128)
            self.assertTrue(np.any(points[strong,5]>.8))
            interior_cos=np.all((points[:,0:4]>bounds[:4,0])&(points[:,0:4]<bounds[:4,1]),axis=1)
            joint_face=interior_cos&(points[:,4]==bounds[4,1])&(points[:,6]==bounds[6,0])
            self.assertGreaterEqual(joint_face.sum(),20)
            self.assertGreater(np.ptp(points[joint_face,5]),.6)

    def test_native_validation_cache_reuses_truth_but_invalidates_changed_targets(self):
        import basis_validate
        points=np.arange(24,dtype=float).reshape(2,12)
        truth=np.array([[3.,4.,5.],[6.,7.,8.]])
        with tempfile.TemporaryDirectory() as folder:
            cache=Path(folder)
            with patch.object(basis_validate,'identity',return_value={'native':'one'}),\
                 patch.object(basis_validate,'predictions',return_value=iter(truth)) as native_predict:
                np.testing.assert_array_equal(basis_validate.native_truth({},'data',points,1,cache),truth)
                np.testing.assert_array_equal(basis_validate.native_truth({},'data',points,1,cache),truth)
                self.assertEqual(native_predict.call_count,1)
            with patch.object(basis_validate,'identity',return_value={'native':'two'}),\
                 patch.object(basis_validate,'predictions',return_value=iter(truth+1)) as native_predict:
                np.testing.assert_array_equal(basis_validate.native_truth({},'data',points,1,cache),truth+1)
                self.assertEqual(native_predict.call_count,1)
            with patch.object(basis_validate,'identity',return_value={'native':'one'}),\
                 patch.object(basis_validate,'predictions',return_value=iter(truth+2)) as native_predict:
                np.testing.assert_array_equal(basis_validate.native_truth({},'data',points+.01,1,cache),truth+2)
                self.assertEqual(native_predict.call_count,1)
                for target in cache.glob('*.npz'):
                    if json.loads(target.with_suffix('.json').read_text())['metadata']['identity']!={'native':'one'}:continue
                    with np.load(target) as bundle:
                        if np.array_equal(bundle['X'],points):break
                else:self.fail('Expected cached original native point set')
                target.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'checksum'):
                    basis_validate.native_truth({},'data',points,1,cache)

    def test_enrichment_merge_deduplicates_and_checks_native_provenance(self):
        import basis_enrich
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);base=root/'base';extra=root/'extra'
            stamp=dict(identity={'native':'pinned','data':'original'},
                       basis_native_sha256='basis',source_config_sha256='prior')
            x=np.arange(21,dtype=float).reshape(3,7)
            y=np.arange(96,dtype=float).reshape(3,2,8,2)
            for survey in basis_enrich.SURVEYS:
                directory=base/survey;directory.mkdir(parents=True)
                np.savez(directory/'basis-targets.npz',X=x[:2],Y=y[:2],metadata=json.dumps(stamp))
            directory=extra/'cmass';directory.mkdir(parents=True)
            np.savez(directory/'basis-targets.npz',X=x[1:],Y=y[1:],metadata=json.dumps(stamp))
            self.assertEqual(basis_enrich.merge(base,extra,root/'merged'),3)
            with np.load(root/'merged/cmass/basis-targets.npz') as merged:
                np.testing.assert_array_equal(merged['X'],x)
                np.testing.assert_array_equal(merged['Y'],y)
                self.assertEqual([s['rows'] for s in json.loads(str(merged['metadata']))['training_sources']],[2,2])
            with np.load(root/'merged/desi-bgs/basis-targets.npz') as merged:
                np.testing.assert_array_equal(merged['Y'],y[:2])
            bad=y[1:].copy();bad[0,0,0,0]+=1
            np.savez(directory/'basis-targets.npz',X=x[1:],Y=bad,metadata=json.dumps(stamp))
            with self.assertRaisesRegex(ValueError,'inconsistent coefficient'):
                basis_enrich.merge(base,extra,root/'bad-target')
            changed={**stamp,'identity':{'native':'different','data':'original'}}
            np.savez(directory/'basis-targets.npz',X=x[1:],Y=y[1:],metadata=json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'different physics'):
                basis_enrich.merge(base,extra,root/'bad-physics')

    def test_growth_mean_retains_exact_gr_phase_without_native_calls(self):
        import growth_mean
        c=studies.profile('cmass','fast',.57)
        theta=np.array([[p['ref'] for p in c['parameters'].values()]]*2)
        theta[0,4]=0.;theta[1,6]=.74
        def forbidden(*args,**kwargs):raise AssertionError('Native calculation in emulator mean')
        with patch.dict(sys.modules,{'fkpt2':SimpleNamespace(compute=forbidden,compute_from_class=forbidden)}):
            tree,loop=growth_mean.scaling(theta,c,np.array([.05,.1,.05,.1]),np.array([0,0,2,2]))
        np.testing.assert_array_equal(tree,np.ones((2,8,4)))
        np.testing.assert_array_equal(loop,np.ones_like(tree))
    def test_relative_response_and_serialized_neural_trend_round_trip_covariance(self):
        config=studies.profile('cmass','fast',.57)
        theta=np.array([p['ref'] for p in config['parameters'].values()]);theta[6]=.3
        z,g=math.coordinates(theta[None,:7],config)
        dim=z.shape[1]-4
        baseline=np.arange(16).reshape(1,-1)+1.
        white=np.array([[.1,0.],[-.03,.2]])
        amplitude,shape=math.normalization(baseline,white,np.zeros(8),1)
        delta=np.arange(16).reshape(1,8,2)*.017-.05
        target=(((delta/shape[:,None,:])@white.T)/(g[:,None,None]*amplitude[:,:,None])).reshape(1,-1)
        for neural in (False,True):
            arrays=dict(gr_powers=np.zeros((1,4),int),gr_coefficients=baseline,
                mg_powers=np.zeros((1,dim),int),mg_coefficients=np.zeros_like(target) if neural else target,
                centers=np.empty((0,dim)),lengths=np.ones(dim),rbf_weights=np.empty((0,16)),
                whitener=white,inverse_whitener=np.linalg.inv(white),amplitude_floor=np.zeros(8),
                mg_scale=np.ones(16),mg_norm_kind=1)
            if neural:arrays.update(nn_layers=1,nn_mean=np.zeros(dim),nn_std=np.ones(dim),
                                    nn_weight_0=np.zeros((dim,16)),nn_bias_0=target[0])
            np.testing.assert_allclose(math.predict_component(arrays,z,g),baseline+delta.reshape(1,-1),rtol=1e-13,atol=1e-13)
            if not neural:
                from basis_fit import response_groups
                grouped=response_groups(arrays,[arrays]*8,2)
                np.testing.assert_allclose(math.predict_component(grouped,z,g),baseline+delta.reshape(1,-1),rtol=1e-13,atol=1e-13)

    def test_growth_coordinates_have_stable_onset_and_match_independent_integration(self):
        from scipy.integrate import solve_ivp
        config=studies.profile('cmass','fast',.57)
        x=np.array([[.676,.02237,.12,2.1e-9,1.2,.05,.25],
                    [.58,.020,.09,1.2e-9,0.,1.,.5]])
        omega=(x[:,1]+x[:,2])/x[:,0]**2;a=1/1.57
        u=np.log(a/x[:,6]);p,q=math.growth_features(x,omega,a,u)
        anchors=np.array([.02,.05,.1,.2,.5,1.])
        for i in range(len(x)):
            def gr_rhs(eta,y):
                om=omega[i]/(omega[i]+(1-omega[i])*np.exp(3*eta))
                return [y[1],-(2-1.5*om)*y[1]+1.5*om*y[0]]
            gr=solve_ivp(gr_rhs,(-12,np.log(a)),[np.exp(-12)]*2,method='DOP853',
                         rtol=1e-12,atol=1e-16,dense_output=True)
            np.testing.assert_allclose(math.gr_growth_rate(omega[i],a),gr.y[1,-1]/gr.y[0,-1],rtol=1e-10)
            def rhs(v,y):
                epoch=a*np.exp(u[i]*(v-1));om=omega[i]/(omega[i]+(1-omega[i])*epoch**3)
                state=gr.sol(np.log(epoch));f=state[1]/state[0]
                s=-np.expm1(-3*u[i]*v);force=3*om*s/u[i]/(1+(epoch*x[i,5]/anchors)**2*s)
                return np.r_[u[i]*y[6:],-u[i]*(2*f+2-1.5*om)*y[6:]+force*(1+x[i,4]**2*u[i]**2*y[:6])]
            solved=solve_ivp(rhs,(0,1),np.zeros(12),method='DOP853',rtol=1e-11,atol=1e-13).y[:,-1]
            np.testing.assert_allclose(p[i],solved[:6]/omega[i],rtol=2e-6,atol=2e-6)
            np.testing.assert_allclose(q[i],solved[6:]/(4.5*omega[i]),rtol=2e-6,atol=2e-6)
        onset=math.growth_features(x,omega,a,np.zeros(2))
        np.testing.assert_allclose(onset[0],0,atol=1e-14)
        np.testing.assert_allclose(onset[1],np.broadcast_to((1/(omega+(1-omega)*a**3))[:,None],onset[1].shape),atol=1e-14)

    def test_enriched_design_preserves_all_priors_and_nested_prefix(self):
        for s,z in zip(studies.SURVEYS,(.57,.295,.51,.706,.919,1.317,1.491)):
            c=studies.profile(s,'fast',z)
            bounds=np.array([[c['parameters'][n]['min'],c['parameters'][n]['max']] for n in native.BODY_NAMES])
            x=native.design(c,512,501)
            np.testing.assert_array_equal(x,native.design(c,1024,501)[:512])
            self.assertTrue(np.all((x>=bounds[:,0])&(x<=bounds[:,1])))
            self.assertEqual(len(np.unique(x,axis=0)),512)
            self.assertGreater(np.ptp(x[::2,6]),.45)

    def test_vectorized_window_projection_matches_the_original_operator(self):
        rng=np.random.default_rng(527)
        c=studies.profile('cmass','fast',.57)
        cos=dict(c['class'],h=.676,omega_b=.02237,omega_cdm=.12,A_s=2.1e-9)
        background=flat_lcdm_background(cos,.57)
        op=PowerObservation.__new__(PowerObservation)
        op.config=c;op.fiducial=background
        op.mu,w=np.polynomial.legendre.leggauss(64)
        op.project=np.array([(2*l+1)/2*w*np.polynomial.legendre.Legendre.basis(l)(op.mu) for l in (0,2,4)])
        op.measurement=SimpleNamespace(p=np.geomspace(.03,.3,9),window=rng.normal(size=(2,3,5,9)))
        k=np.geomspace(1e-4,1.,200)
        basis=np.array([[np.sin(k*(i+1))*(j+1) for j in range(3)] for i in range(8)])
        expected=np.array([op.apply(k,b,cos) for b in basis])
        np.testing.assert_allclose(native.project_basis(op,k,basis,cos),expected,atol=2e-12,rtol=2e-12)
        constant=np.array([np.ones_like(k),np.zeros_like(k),np.zeros_like(k)])
        np.testing.assert_allclose(native.shot_projection(op,cos),op.apply(k,constant,cos),atol=2e-12)

    def test_prediction_has_no_native_fallback_and_exact_unbroken_phase(self):
        c=studies.profile('cmass','fast',.57)
        model=models.BasisEmulator.__new__(models.BasisEmulator)
        model.config=c;model.parameter_names=tuple(c['parameters'])
        model.bounds=np.array([[p['min'],p['max']] for p in c['parameters'].values()])
        model.operator=object()
        dim=math.coordinates(np.array([[p['ref'] for p in c['parameters'].values()]])[:,:7],c)[0].shape[1]-4
        coefficients=np.arange(16).reshape(8,2)+1.
        model.arrays=dict(gr_powers=np.zeros((1,4),int),gr_coefficients=coefficients.reshape(1,-1),
            mg_powers=np.zeros((1,dim),int),mg_coefficients=np.ones((1,16)),
            centers=np.zeros((1,dim)),lengths=np.ones(dim),rbf_weights=np.zeros((1,16)),
            whitener=np.eye(2),inverse_whitener=np.eye(2),amplitude_floor=np.ones(8)*1e-10,mg_scale=np.ones(16))
        theta=np.array([p['ref'] for p in c['parameters'].values()]);theta[6]=.74;theta[-1]=100.
        def forbidden(*args,**kwargs):raise AssertionError('Native solver called during emulator inference')
        with patch.dict(sys.modules,{'fkpt2':SimpleNamespace(compute=forbidden,compute_from_class=forbidden)}),\
             patch.object(models,'shot_projection',return_value=np.array([2.,3.])):
            result=model.predict(theta)
        expected=native.nuisance_features(theta)@coefficients+np.array([200.,300.])
        np.testing.assert_array_equal(result,expected)
        theta[6]=.3
        _,gain=math.coordinates(theta[None,:7],c)
        amplitude=np.sqrt(np.mean(coefficients*coefficients,axis=1))
        modified=coefficients+gain[0]*amplitude[:,None]
        with patch.object(models,'shot_projection',return_value=np.array([2.,3.])):
            np.testing.assert_allclose(model.predict(theta),native.nuisance_features(theta)@modified+np.array([200.,300.]))
        with self.assertRaises(ValueError):model.predict(theta+model.bounds[:,1])

    def test_a_passed_flag_cannot_bypass_the_original_numeric_gates(self):
        c=studies.profile('cmass','fast',.57);stamp={'target':'unchanged'}
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);math_hash=sha256(ROOT/'examples/symmetron_emulator_mcmc/basis_math.py')
            metadata=dict(native_targets={'identity':stamp,
                'basis_native_sha256':sha256(ROOT/'examples/symmetron_emulator_mcmc/basis_native.py')},math_sha256=math_hash)
            np.savez(p/'model.npz',metadata=json.dumps(metadata))
            gate=dict(passed=True,identity=stamp,model_sha256=sha256(p/'model.npz'),
                limits=c['validation'],validation_samples=128,max_emulator_chi2=.01,
                max_abs_delta_loglike=.1,reference_numerical_chi2=.001,math_sha256=math_hash)
            for name in ['validation.json','validation-fresh.json']:(p/name).write_text(json.dumps(gate))
            with patch.object(models,'load_config',return_value=c),patch.object(models,'identity',return_value=stamp),\
                 patch.object(models,'Measurement'),patch.object(models,'PowerObservation'):
                models.BasisEmulator('config','data',p)
                gate['max_abs_delta_loglike']=.201
                (p/'validation-fresh.json').write_text(json.dumps(gate))
                with self.assertRaisesRegex(ValueError,'accuracy gate'):
                    models.BasisEmulator('config','data',p)


@unittest.skipUnless(os.environ.get('FKPT2_BASIS_NATIVE_TESTS')=='1','Requires the explicitly selected basis-enabled native build')
class NativeBasisTests(unittest.TestCase):
    def test_native_basis_reconstructs_full_nuisance_prior_corners(self):
        import fkpt2
        k=np.geomspace(1e-5,20,400);pk=2e4*k**.96/(1+(k/.15)**2)**2
        settings=dict(model='Symmetron',modelOptions='beta0=.7,m0=.1,a_ssb=.3',zout=.57,
            h=.676,Om=.31,Nk=24,nquadSteps=64,eps=1e-9,tauini=-4,variance_points=512,
            rsd_basis=True,numberThreads=1,ctilde=0.,alpha4=0.,pshotp=0.,alpha0shot=1.,alpha2shot=0.)
        result=fkpt2.compute(k,pk,parameters=settings)
        import growth_mean
        gr=fkpt2.compute(k,pk,parameters=dict(settings,modelOptions='beta0=0,m0=.1,a_ssb=.3'))
        select=np.flatnonzero((result.linear[:,0]>.02)&(result.linear[:,0]<.8))[::8]
        x=np.array([[.676,.02237,.31*.676**2-.02237,2.1e-9,.7,.1,.3]])
        ratio,rate=growth_mean.growth(x,1/1.57,result.linear[select,0][None,:])
        np.testing.assert_allclose(ratio[0]**2,result.linear[select,1]/gr.linear[select,1],rtol=3e-7,atol=1e-9)
        np.testing.assert_allclose(rate[0],result.linear[select,2],rtol=3e-7,atol=1e-9)
        table=result.addon_tables['rsd_basis'];basis=table[:,1:].reshape(-1,8,3).transpose(1,2,0)
        for b1,b2,a0,a2,shot in [(.5,-5.,100.,-150.,10000.),(3.5,5.,-100.,150.,-10000.)]:
            exact=fkpt2.compute(k,pk,parameters=dict(settings,rsd_basis=False,b1=b1,b2=b2,
                bs2=-4*(b1-1)/7,b3nl=32*(b1-1)/315,alpha0=a0,alpha2=a2,pshotp=shot))
            theta=np.r_[np.zeros(7),b1,b2,a0,a2,shot]
            prediction=np.einsum('b,blk->lk',native.nuisance_features(theta),basis);prediction[0]+=shot
            # Legacy gauleg(16) leaves ~2.1e-10 residuals in its constant
            # angular moments, or ~2.1e-6 at the largest allowed shot term.
            np.testing.assert_allclose(prediction,exact.multipoles[:,1:4].T,rtol=1e-11,atol=3e-6)
        a=fkpt2.compute(k,pk,parameters=dict(settings,rsd_basis=False,variance_points=0))
        b=fkpt2.compute(k,pk,parameters={key:value for key,value in dict(settings,rsd_basis=False).items() if key!='variance_points'})
        np.testing.assert_array_equal(a.multipoles,b.multipoles)


if __name__=='__main__':unittest.main()
