"""Loop-residual prediction normalized to the complete GR spectrum."""
import numpy as np
from basis_math import (predict_component as gr_component,response,group_arrays,
                        normalization,coefficient_shape)


def predict_component(arrays,z,strength,gr_mean):
    base=gr_component(arrays,z,np.zeros_like(strength))
    active=np.flatnonzero(strength>0)
    if not len(active):return base
    body=z[active,4:];cache={}
    if 'group_count' in arrays:
        correction=np.stack([response(group_arrays(arrays,i),body,cache) for i in range(8)],axis=1)
    else:correction=response(arrays,body,cache).reshape(len(body),8,-1)
    full_gr=base[active]+gr_mean[active]
    amp,shape=normalization(full_gr,arrays['whitener'],arrays['amplitude_floor'],int(arrays.get('mg_norm_kind',0)))
    correction=correction@arrays['inverse_whitener'].T
    base[active]+=strength[active,None]*(correction*amp[:,:,None]*coefficient_shape(shape)).reshape(len(body),-1)
    return base
