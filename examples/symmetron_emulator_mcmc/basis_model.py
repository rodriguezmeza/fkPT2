"""Resident factorized emulator: pure interpolation, no native-theory fallback."""
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

from basis_math import coordinates, predict_component
from basis_native import BODY_NAMES, nuisance_features, shot_projection
from fkpt2_inference import Measurement, PowerObservation, identity, load_config, sha256


class BasisEmulator:
    def __init__(self,config_path,data_path,directory,require_gate=True):
        self.config_path=Path(config_path)
        self.data_path=Path(data_path)
        self.directory=Path(directory)
        self.config=load_config(config_path)
        self.parameter_names=tuple(self.config['parameters'])
        if self.parameter_names != BODY_NAMES+('bias1','bias2','eft0','eft2','shot'):
            raise ValueError('Factorized emulator parameter order differs from its declared coordinates')
        self.bounds=np.array([[p['min'],p['max']] for p in self.config['parameters'].values()])
        self.measurement=Measurement(data_path,self.config)
        self.operator=PowerObservation(self.config,self.measurement)
        self._coefficient_cache=OrderedDict()
        self.model_path=self.directory/'model.npz'
        with np.load(self.model_path,allow_pickle=False) as bundle:
            self.metadata=json.loads(str(bundle['metadata']))
            self.arrays={key:bundle[key].copy() for key in bundle.files if key!='metadata'}
        # Identical immutable interpolation grids share inference-time caches.
        for suffix in ('centers','mg_powers'):
            canonical=[]
            for i in range(int(self.arrays.get('group_count',0))):
                key=f'group_{i}_{suffix}';value=self.arrays[key]
                for previous in canonical:
                    if np.array_equal(previous,value):
                        self.arrays[key]=previous;break
                else:canonical.append(value)
        self.stamp=identity(self.config,data_path)
        if self.metadata['native_targets']['identity'] != self.stamp:
            raise ValueError('Factorized emulator target/data/runtime changed')
        expected_math=sha256(Path(__file__).with_name('basis_math.py'))
        if self.arrays.get('operator_emulator',0):
            from loop_operator_response import fingerprint
            expected_math=fingerprint()
        if self.arrays.get('growth_mean',0):
            from growth_mean import fingerprint
            expected_math=fingerprint()
        if self.metadata.get('math_sha256') != expected_math:
            raise ValueError('Factorized emulator prediction implementation changed')
        if self.metadata['native_targets'].get('basis_native_sha256') != sha256(Path(__file__).with_name('basis_native.py')):
            raise ValueError('Exact nuisance/window projection implementation changed')
        self.model_sha256=sha256(self.model_path)
        if require_gate:
            for name in ('validation.json','validation-fresh.json'):
                report=json.loads((self.directory/name).read_text())
                limits=self.config['validation']
                metrics=np.array([report.get(k,np.inf) for k in
                    ('max_emulator_chi2','max_abs_delta_loglike','reference_numerical_chi2')])
                if (report.get('passed') is not True or report.get('identity') != self.stamp
                        or report.get('model_sha256') != self.model_sha256
                        or report.get('limits') != limits
                        or report.get('validation_samples',0)<limits['samples']
                        or not np.isfinite(metrics).all() or np.any(metrics<0)
                        or report.get('max_emulator_chi2',np.inf)>limits['max_emulator_chi2']
                        or report.get('max_abs_delta_loglike',np.inf)>limits['max_abs_delta_loglike']
                        or report.get('reference_numerical_chi2',np.inf)>limits['max_numerical_chi2']
                        or report.get('math_sha256') != self.metadata['math_sha256']):
                    raise ValueError('Original/fresh factorized-emulator accuracy gate failed or is stale')

    def predict(self,theta):
        theta=np.asarray(theta,float)
        single=theta.ndim==1
        if single:theta=theta[None,:]
        if (theta.ndim!=2 or theta.shape[1]!=len(self.parameter_names)
                or not np.isfinite(theta).all() or np.any(theta<self.bounds[:,0])
                or np.any(theta>self.bounds[:,1])):
            raise ValueError('Emulator prediction lies outside the unchanged physical prior')
        if self.arrays.get('operator_emulator',0):
            from loop_operator_response import predict_coefficients
            rows=[]
            for point in theta:
                key=point[:7].tobytes()
                value=self._coefficient_cache.get(key)
                if value is None:
                    value=predict_coefficients(self.arrays,point[None,:],self.config,self.operator,self.metadata['survey'])[0]
                    self._coefficient_cache[key]=value.copy()
                self._coefficient_cache.move_to_end(key)
                while len(self._coefficient_cache)>8:self._coefficient_cache.popitem(last=False)
                rows.append(value)
            raw=np.stack(rows)
        else:
            z,g=coordinates(theta[:,:7],self.config,int(self.arrays.get('coordinate_kind',0)))
            raw=predict_component(self.arrays,z,g)
        if self.arrays.get('growth_mean',0):
            from growth_mean import predict_offset
            baseline=predict_component(self.arrays,z,np.zeros_like(g))
            raw+=predict_offset(self.arrays,theta,z,self.config,baseline)
        coefficient=raw.reshape(len(theta),8,-1)
        prediction=np.einsum('nb,nbd->nd',nuisance_features(theta),coefficient)
        for i,point in enumerate(theta):
            cosmology=dict(self.config['class'])
            for name,value in zip(BODY_NAMES[:4],point[:4]):
                cosmology[self.config['parameters'][name]['target'][6:]]=float(value)
            prediction[i]+=point[-1]*shot_projection(self.operator,cosmology)
        if not np.isfinite(prediction).all():
            raise ValueError('Nonfinite emulator output')
        return prediction[0] if single else prediction


