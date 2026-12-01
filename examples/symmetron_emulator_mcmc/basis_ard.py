"""Training-only covariance length optimization on a native training subset."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def optimize_lengths(x,residual,regularization,initial,maximum=512):
    """Optimize a Gaussian ARD kernel; production validation is never read."""
    probability=1/regularization;probability/=probability.sum()
    select=np.random.default_rng(72137).choice(len(x),min(maximum,len(x)),replace=False,p=probability)
    x=x[select];r=residual[select];regularization=regularization[select]
    # Leading response modes set the covariance geometry. Small modes may
    # contain subtraction/solver noise and do not get individually whitened.
    u,s,_=np.linalg.svd(r-r.mean(0),full_matrices=False)
    y=u[:,:8]*s[:8]
    y/=np.sqrt(np.mean(y*y))
    n,m=y.shape
    def objective(theta):
        lengths=np.exp(theta[:-1]);noise=np.exp(theta[-1])
        q=x/lengths
        kernel=np.exp(-.5*cdist(q,q,'sqeuclidean'))
        matrix=kernel.copy();matrix.flat[::n+1]+=noise*regularization
        try:
            factor=cho_factor(matrix,lower=True,check_finite=False)
        except np.linalg.LinAlgError:return 1e100,np.zeros_like(theta)
        alpha=cho_solve(factor,y,check_finite=False)
        value=.5*np.sum(y*alpha)+m*np.log(np.diag(factor[0])).sum()
        weight=m*cho_solve(factor,np.eye(n),check_finite=False)-alpha@alpha.T
        product=weight*kernel
        # Exact ARD derivative without allocating n*n*d differences.
        derivative=np.sum(q*q*product.sum(1)[:,None],axis=0)-np.sum(q*(product@q),axis=0)
        gradient=np.r_[derivative,.5*noise*np.sum(weight.diagonal()*regularization)]
        return float(value),gradient
    start=np.r_[np.log(initial),np.log(1e-8)]
    result=minimize(objective,start,jac=True,method='L-BFGS-B',
        bounds=[(np.log(.02),np.log(100.))]*len(initial)+[(np.log(1e-12),np.log(1e-2))],
        options=dict(maxiter=100,ftol=1e-8,maxls=30))
    print('ARD',dict(success=bool(result.success),objective=float(result.fun),
        iterations=int(result.nit),lengths=np.exp(result.x[:-1]).tolist(),noise=float(np.exp(result.x[-1]))),flush=True)
    return np.exp(result.x[:-1]),float(np.exp(result.x[-1]))
