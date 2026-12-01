"""Unit-invariant covariance checks for Cobaya's Metropolis proposal.

A_s and shot noise give physical covariance entries spanning about 26 orders
of magnitude.  Testing raw covariance eigenvalues can reject a valid matrix
through cancellation.  Cholesky of its correlation matrix tests the same
positive-definiteness condition in dimensionless units.  No jitter, clipping,
prior change, or likelihood change is applied.
"""
import numpy as np


def covariance_factor(matrix):
    matrix=np.asarray(matrix,float)
    if matrix.ndim!=2 or matrix.shape[0]!=matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError('Proposal covariance must be a finite square matrix')
    diagonal=np.diag(matrix)
    if np.any(diagonal<=0):
        raise ValueError('Proposal covariance variances must be positive')
    sigma=np.sqrt(diagonal)
    correlation=matrix/sigma[:,None]/sigma[None,:]
    if not np.allclose(correlation,correlation.T,rtol=1e-10,atol=1e-12):
        raise ValueError('Proposal covariance must be symmetric in correlation units')
    # Symmetrizing only cancels roundoff in two equivalent covariance sums.
    lower=np.linalg.cholesky((correlation+correlation.T)/2)
    return sigma,lower


def set_covariance(self,propose_matrix):
    from cobaya.log import LoggedError
    matrix=np.asarray(propose_matrix,float)
    try:
        if matrix.shape!=(self.d(),self.d()):
            raise ValueError('Proposal covariance dimension differs from the sampled parameters')
        sorted_matrix=matrix[np.ix_(self.i_of_j,self.i_of_j)]
        sigma,lower=covariance_factor(sorted_matrix)
    except (ValueError,np.linalg.LinAlgError) as error:
        raise LoggedError(self.log,'Invalid proposal covariance: %s',str(error)) from error
    self.propose_matrix=matrix.copy()
    self.transform=[]
    for start,block in zip(self.j_start,self.proposer):
        end=start+block.n
        self.transform.append(sigma[start:,None]*lower[start:,start:end])


def install():
    """Install only in this sampling process; the Cobaya package is untouched."""
    from cobaya.samplers.mcmc.proposal import BlockedProposer
    BlockedProposer.set_covariance=set_covariance
