"""Reduced quadratic loop emulator, followed by the original IR/AP algebra."""
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from basis_native import BODY_NAMES,project_basis
from class_tensor_model import ClassTensor
import linear_native_mean as mean
import loop_response
from fkpt2_inference import canonical_hash,sha256


def fingerprint():
    root=Path(__file__).resolve().parent
    return canonical_hash({name:sha256(root/name) for name in
        ('loop_operator_response.py','loop_response.py','linear_native_mean.py',
         'class_tensor_model.py','growth_mean.py','basis_math.py')})


def design(x,rank,cross):
    i,j=np.triu_indices(rank)
    extra=(x[:,:cross,None]*x[:,None,rank:]).reshape(len(x),-1)
    return np.column_stack([np.ones(len(x)),x,x[:,i]*x[:,j],extra])


def predict_coefficients(arrays,points,config,operator,survey):
    tensor=ClassTensor.__new__(ClassTensor)
    tensor.coefficients=arrays['input_coefficients'][:,:,:,None,:]
    tensor.bounds=arrays['input_bounds'];tensor.As_ref=float(arrays['input_As_ref'])
    tensor.grid=arrays['input_grid_physical'];tensor.input_grid=arrays['input_grid_native']
    tensor.metadata=dict(surveys=[survey],degrees=arrays['input_degrees'].tolist(),units='physical')
    if 'input_native_coefficients' in arrays:
        tensor.native_tail_coefficients=arrays['input_native_coefficients']
        tensor.tail_start=float(arrays['input_tail_start']);tensor.tail_end=float(arrays['input_tail_end'])
    results=[]
    grid=arrays['operator_grid'];theory=arrays['operator_theory_grid']
    for point in np.asarray(points):
        point=point[:7]
        power=tensor.predict(point,survey)
        internal,pl,pn,f,f0,_,_=mean.fields(point,tensor.input_grid,power,config)
        # The fourth native linear-table column is unused by IR/RSD algebra.
        linear=np.column_stack([internal,pl,f,np.zeros(len(internal)),pn])
        ratio=CubicSpline(internal,f,bc_type='natural')(grid)/f0
        fields=[];amplitudes=[]
        for p in (pl,pn):
            spline=CubicSpline(internal,p,bc_type='natural')
            amplitude=float(spline(.05));values=spline(grid)/amplitude
            fields.append(np.r_[values,values*ratio,values*ratio*ratio]);amplitudes.append(amplitude)
        fields=np.asarray(fields)
        pc=(fields/arrays['operator_input_scale']-arrays['operator_field_center'])@arrays['operator_field_vectors'].T
        omega=(point[1]+point[2])/point[0]**2
        bg=loop_response.background_coefficients(omega,config['solver']['zout'],config['solver']['tauini'])
        factors=np.r_[1.,bg[1:]]
        expanded=(factors[None,:,None]*np.column_stack([np.ones(2),pc])[:,None,:]).reshape(2,-1)
        latent=(expanded-arrays['operator_expanded_center'])@arrays['operator_expanded_vectors'].T
        latent/=float(arrays['operator_latent_scale'])
        features=design(latent,int(arrays['operator_quadratic_rank']),int(arrays['operator_hybrid_cross']))
        values=(features@arrays['operator_weights']+arrays['operator_target_center'])*arrays['operator_target_scale']
        loops=np.zeros((2,len(theory),30))
        loops[:,:,0]=theory
        loops[:,:,1:27]=values.reshape(2,len(theory),26)*np.asarray(amplitudes)[:,None,None]**2
        loops[0,:,27]=CubicSpline(internal,pl,bc_type='natural')(theory)
        loops[1,:,27]=CubicSpline(internal,pn,bc_type='natural')(theory)
        loops[:,:,28]=CubicSpline(internal,f,bc_type='natural')(theory)
        loops[:,:,29]=f0
        variance=loop_response.velocity_variance(linear,f0,config['solver']['variance_points'])
        for kind in range(2):loops[kind]=loop_response.variance_shift(loops[kind],variance,-1)
        basis=loop_response.spectral_basis(linear,loops,config['solver']['variance_points'])
        cos=dict(config['class'])
        for name,value in zip(BODY_NAMES[:4],point[:4]):cos[config['parameters'][name]['target'][6:]]=float(value)
        results.append(project_basis(operator,theory,basis,cos).ravel())
    return np.asarray(results)
