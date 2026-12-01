"""Experimental tensor interpolation of the CLASS linear input spectrum."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.fft import dctn
from scipy.interpolate import make_interp_spline


def fit(inputs,destination,input_grid=None,physical=False):
    with np.load(inputs,allow_pickle=False) as bundle:
        x=bundle['X'];power=bundle['Pk'];metadata=json.loads(str(bundle['metadata']))
    degrees=np.array(metadata['degrees']);shape=tuple(degrees+1)
    if len(x)!=np.prod(shape) or not np.isfinite(power).all() or np.any(power<=0):
        raise ValueError('Incomplete or invalid CLASS input tensor')
    bounds=np.column_stack([x.min(axis=0),x.max(axis=0)])
    if physical:
        if input_grid is None:raise ValueError('Supply the unchanged CLASS h/Mpc input grid')
        common=np.geomspace(bounds[0,1]*input_grid[0],bounds[0,0]*input_grid[-1],4096)
        transformed=[]
        for point,values in zip(x,power):
            h=point[0]
            transformed.append(np.exp(make_interp_spline(np.log(input_grid*h),np.log(values/h**3),k=7,axis=-1)(np.log(common))))
        power=np.array(transformed);metadata['units']='physical';metadata['input_grid_samples']=len(input_grid)
    else:common=np.array([])
    coefficients=dctn(np.log(power).reshape(*shape,*power.shape[1:]),type=1,axes=(0,1,2))/np.prod(degrees)
    for axis in range(3):
        for endpoint in (0,-1):
            selection=[slice(None)]*coefficients.ndim;selection[axis]=endpoint
            coefficients[tuple(selection)]*=.5
    np.savez_compressed(destination,coefficients=coefficients,bounds=bounds,As_ref=metadata['As_ref'],grid=common,
        input_grid=np.array([]) if input_grid is None else input_grid,metadata=json.dumps(metadata))


class ClassTensor:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as bundle:
            self.coefficients=bundle['coefficients'];self.bounds=bundle['bounds']
            self.As_ref=float(bundle['As_ref']);self.metadata=json.loads(str(bundle['metadata']))
            self.grid=bundle['grid'];self.input_grid=bundle['input_grid']

    def predict(self,point,survey):
        point=np.asarray(point)
        tol=8*np.finfo(float).eps
        if np.any(point[:3]<self.bounds[:,0]-tol) or np.any(point[:3]>self.bounds[:,1]+tol):
            raise ValueError('CLASS input tensor queried outside the original prior')
        z=np.clip(2*(point[:3]-self.bounds[:,0])/np.diff(self.bounds,axis=1)[:,0]-1,-1,1)
        basis=[np.polynomial.chebyshev.chebvander(t,n)[0] for t,n in zip(z,self.metadata['degrees'])]
        index=self.metadata['surveys'].index(survey)
        logpower=np.einsum('i,j,k,ijkp->p',*basis,self.coefficients[:,:,:,index,:],optimize=True)
        if self.metadata.get('units')=='physical':
            logk=np.log(self.grid);query=np.log(self.input_grid*point[0])
            result=make_interp_spline(logk,logpower,k=7)(np.clip(query,logk[0],logk[-1]))
            for mask,xx,yy in [(query<logk[0],logk[:10],logpower[:10]),(query>logk[-1],logk[-10:],logpower[-10:])]:
                slope=np.dot(xx-xx.mean(),yy-yy.mean())/np.sum((xx-xx.mean())**2)
                result[mask]=yy.mean()+slope*(query[mask]-xx.mean())
            logpower=result+3*np.log(point[0])
        if hasattr(self,'native_tail_coefficients'):
            native=np.einsum('i,j,k,ijkp->p',*basis,self.native_tail_coefficients,optimize=True)
            t=np.clip((np.log(self.input_grid)-np.log(self.tail_start))/np.log(self.tail_end/self.tail_start),0.,1.)
            weight=t*t*(3-2*t)
            logpower=(1-weight)*logpower+weight*native
        return np.exp(logpower)*(point[3]/self.As_ref)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inputs',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();fit(a.inputs,a.destination)
