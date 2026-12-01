"""Versioned numerical prediction math for factorized Symmetron emulators."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import hyp2f1
from basis_native import BODY_NAMES


def powers(dimension, degree):
    result=[]
    def visit(prefix, remaining):
        if len(prefix)==dimension:
            result.append(prefix)
        else:
            for n in range(remaining+1):visit(prefix+[n],remaining-n)
    visit([],degree)
    return np.asarray(result,dtype=np.int16)


def polynomial(x, exponents):
    x=np.atleast_2d(x)
    maximum=int(exponents.max())
    tables=[np.polynomial.legendre.legvander(x[:,j],maximum)*np.sqrt(2*np.arange(maximum+1)+1)
            for j in range(x.shape[1])]
    result=np.ones((len(x),len(exponents)))
    for j,table in enumerate(tables):result*=table[:,exponents[:,j]]
    return result


def gr_growth_rate(omega,a):
    y=(1-omega)/omega*a**3
    return 1-(6/11)*y*hyp2f1(4/3,2,17/6,-y)/hyp2f1(1/3,1,11/6,-y)


def growth_features(x,omega,a,duration,steps=64):
    """Smooth nonlinear growth-response features; no CLASS or loop evaluation.

    A fixed RK4 map of the linear response to the declared Yukawa force is
    used only as an input coordinate. The native targets and gates determine
    the accuracy of the fitted emulator, including all loop corrections.
    Divided variables retain the analytic zero-coupling/onset limits.
    """
    anchors=np.array([.02,.05,.1,.2,.5,1.])
    u=duration[:,None];om0=omega[:,None];mass=x[:,5,None,None]
    gain=x[:,4,None]**2*u*u
    density=np.zeros((len(x),len(anchors)));velocity=np.zeros_like(density)
    clock=np.arange(2*steps+1)/(2*steps);v=clock**3
    epoch=a*np.exp(u*(v-1));om=om0/(om0+(1-om0)*epoch**3)
    symmetry=-np.expm1(-3*u*v)
    onset=np.divide(symmetry,u,out=np.broadcast_to(3*v,epoch.shape).copy(),where=u>0)
    force=3*om[:,:,None]*onset[:,:,None]/(1+(epoch[:,:,None]*mass/anchors)**2*symmetry[:,:,None])
    drag=2*gr_growth_rate(om0,epoch)+2-1.5*om
    def derivative(index,p,q):
        factor=3*clock[index]**2
        return factor*u*q,factor*(-u*drag[:,index,None]*q+force[:,index]*(1+gain*p))
    dt=1/steps
    for i in range(steps):
        a1,b1=derivative(2*i,density,velocity)
        a2,b2=derivative(2*i+1,density+dt*a1/2,velocity+dt*b1/2)
        a3,b3=derivative(2*i+1,density+dt*a2/2,velocity+dt*b2/2)
        a4,b4=derivative(2*i+2,density+dt*a3,velocity+dt*b3)
        density+=dt*(a1+2*a2+2*a3+a4)/6
        velocity+=dt*(b1+2*b2+2*b3+b4)/6
    onset=duration==0
    velocity[onset]=4.5*(omega[onset]/(omega[onset]+(1-omega[onset])*a**3))[:,None]
    return density/om0,velocity/(4.5*om0)


def coordinates(x, config,kind=0):
    bounds=np.array([[config['parameters'][n]['min'],config['parameters'][n]['max']] for n in BODY_NAMES])
    z=(np.asarray(x)-bounds[:,0])/np.diff(bounds,axis=1)[:,0]
    gr=z[:,:4].copy()
    h,wb,wc=np.asarray(x)[:,:3].T
    omin=(bounds[1,0]+bounds[2,0])/bounds[0,1]**2
    omax=(bounds[1,1]+bounds[2,1])/bounds[0,0]**2
    fmin=bounds[1,0]/(bounds[1,0]+bounds[2,1])
    fmax=bounds[1,1]/(bounds[1,1]+bounds[2,0])
    z[:,0]=((wb+wc)/h**2-omin)/(omax-omin)
    z[:,1]=(h-bounds[0,0])/(bounds[0,1]-bounds[0,0])
    z[:,2]=(wb/(wb+wc)-fmin)/(fmax-fmin)
    z[:,4]=(np.asarray(x)[:,4]/bounds[4,1])**2
    a=1/(1+config['solver']['zout'])
    duration=np.maximum(np.log(a/np.asarray(x)[:,6]),0.)
    z[:,6]=duration/np.log(a/bounds[6,0])
    # Known beta^2*u^2 onset; mass suppression is encoded by the following
    # force-response features. The physical priors are unchanged.
    strength=np.asarray(x)[:,4]**2*duration**2
    omega=(wb+wc)/h**2
    density,velocity=growth_features(np.asarray(x),omega,a,duration)
    # Linear density/velocity power and one-loop amplitude responses encode
    # the known D^2 and D^4 dependence before statistical interpolation.
    gain=strength[:,None];d=omega[:,None]*density
    f=gr_growth_rate(omega,a)[:,None];v=4.5*omega[:,None]*velocity
    density_power=density*(1+.5*gain*d)
    velocity_power=(f*d+v)/(4.5*omega[:,None])*(1+gain*(f*d+v)/(2*f))
    loop_power=.5*density*(1+1.5*gain*d+gain**2*d**2+.25*gain**3*d**3)
    if kind==0:first,second,extra=density,velocity,np.empty((len(x),0))
    elif kind==1:first,second,extra=density_power,velocity_power,loop_power
    else:raise ValueError('Unknown growth feature representation')
    body=np.column_stack([z[:,:5],strength/(bounds[4,1]**2*np.log(a/bounds[6,0])**2),
                          first,second,
                          np.log(np.asarray(x)[:,5]/bounds[5,0])/np.log(bounds[5,1]/bounds[5,0]),z[:,6],extra])
    return np.column_stack([gr,body]),strength


def kernel_matrix(distance,kind):
    """Positive Gaussian/Matérn sums retain global and short-scale responses."""
    if kind==0:return np.exp(-.5*distance)
    radius=np.sqrt(5*np.maximum(distance,0))
    matern=(1+radius+radius*radius/3)*np.exp(-radius)
    if kind==1:return matern
    if kind in (2,3):return np.exp(-.5*distance)+{2:1e-2,3:1e-4}[kind]*matern
    raise ValueError('Unknown serialized interpolation kernel')


def response(arrays,body,cache):
    poly_key=('polynomial',id(arrays['mg_powers']))
    design=cache.get(poly_key)
    if design is None:
        design=polynomial(2*body-1,arrays['mg_powers']);cache[poly_key]=design
    correction=design@arrays['mg_coefficients']
    for start in range(0,len(body),256):
        sl=slice(start,start+256)
        kind=int(arrays.get('kernel_id',0))
        key=(id(arrays['centers']),arrays['lengths'].tobytes(),kind,start)
        kernel=cache.get(key)
        if kernel is None:
            distance=cdist(body[sl]/arrays['lengths'],arrays['centers']/arrays['lengths'],'sqeuclidean')
            kernel=kernel_matrix(distance,kind)
            cache[key]=kernel
        correction[sl]+=kernel@arrays['rbf_weights']
    if 'nn_layers' in arrays:
        value=(body-arrays['nn_mean'])/arrays['nn_std']
        for layer in range(int(arrays['nn_layers'])):
            value=value@arrays[f'nn_weight_{layer}']+arrays[f'nn_bias_{layer}']
            if layer+1<int(arrays['nn_layers']):value=np.tanh(value)
        correction+=value
    if int(arrays.get('mg_transform',0))==1:correction=np.sinh(correction)
    return correction*arrays['mg_scale']


def group_arrays(arrays,index):
    prefix=f'group_{index}_'
    return {key[len(prefix):]:value for key,value in arrays.items() if key.startswith(prefix)}


def predict_component(arrays,z,strength):
    base=polynomial(2*z[:,:4]-1,arrays['gr_powers'])@arrays['gr_coefficients']
    if 'gr_centers' in arrays:
        for start in range(0,len(z),256):
            sl=slice(start,start+256)
            distance=cdist(z[sl,:4]/arrays['gr_lengths'],arrays['gr_centers']/arrays['gr_lengths'],'sqeuclidean')
            base[sl]+=kernel_matrix(distance,int(arrays.get('gr_kernel_id',0)))@arrays['gr_weights']
    active=np.flatnonzero(strength>0)
    if not len(active):return base
    body=z[active,4:];cache={}
    if 'group_count' in arrays:
        if int(arrays['group_count'])!=8:raise ValueError('Expected eight exact nuisance responses')
        correction=np.stack([response(group_arrays(arrays,i),body,cache) for i in range(8)],axis=1)
    else:correction=response(arrays,body,cache).reshape(len(body),8,-1)
    amplitude,shape=normalization(base[active],arrays['whitener'],arrays['amplitude_floor'],
                                  int(arrays.get('mg_norm_kind',0)))
    correction=correction@arrays['inverse_whitener'].T
    base[active]+=strength[active,None]*(correction*amplitude[:,:,None]*coefficient_shape(shape)).reshape(len(body),-1)
    return base


def coefficient_amplitude(values,whitener,floor):
    coefficient=values.reshape(len(values),8,-1)
    white=coefficient@whitener.T
    return np.maximum(np.sqrt(np.mean(white*white,axis=-1)),floor)


def normalization(values,whitener,floor,kind=0):
    """Remove the known GR spectral shape before learning relative responses."""
    if kind==0:
        return coefficient_amplitude(values,whitener,floor),np.ones((len(values),whitener.shape[0]))
    if kind==2:
        coefficient=values.reshape(len(values),8,-1)
        rms=np.maximum(np.sqrt(np.mean(coefficient*coefficient,axis=2)),1e-30)
        shape=np.sqrt(coefficient*coefficient+(.3*rms[:,:,None])**2)/rms[:,:,None]
        divided=coefficient/shape
        return coefficient_amplitude(divided.reshape(len(values),-1),whitener,floor),shape
    if kind!=1:raise ValueError('Unknown relative-response normalization')
    reference=values.reshape(len(values),8,-1)[:,0]
    rms=np.sqrt(np.mean(reference*reference,axis=1))
    shape=np.sqrt(reference*reference+(.2*rms[:,None])**2)/rms[:,None]
    divided=values.reshape(len(values),8,-1)/shape[:,None,:]
    return coefficient_amplitude(divided.reshape(len(values),-1),whitener,floor),shape


def coefficient_shape(shape):
    return shape[:,None,:] if shape.ndim==2 else shape
