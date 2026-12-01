#!/usr/bin/env python3
"""Independent zero-lag, NLO-dispersion and signed-shot adapter checks."""
import argparse
from pathlib import Path
import sys
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT/'python'),str(PROJECT/'examples')]
import fkpt2
import compare_symmetron_folps as shared
import audit_symmetron_conventions as audit


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folps-reference',type=Path,required=True)
    args=ap.parse_args();module=audit.public_module(args.folps_reference/'FOLPSnu.py')
    module.f0=.73;k=np.array([.05,.10,.17]);mu=np.linspace(-1,1,17)
    names=fkpt2.column_names('kfunctions');native=np.zeros((len(k),len(names)))
    native[:,names.index('k')]=k;native[:,names.index('pklinear')]=[700.,400.,200.]
    native[:,names.index('fk')]=[.74,.78,.83]
    # No physical loops at all. Restoring the three raw D terms must exactly
    # cancel public PEFT's GTNS subtraction for any choice of NLO variance.
    table=shared.native_table(native,module.f0,22.,25.,audit)
    nuisance=[1.7,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.]
    zero=module.PEFTs(k[:,None],mu[None,:],nuisance,table[:,:,None])
    np.testing.assert_allclose(zero,0.,atol=2e-12)
    for sigma in (13.,31.):
        other=shared.table_sigma(table,k,sigma)
        actual=module.PEFTs(k[:,None],mu[None,:],nuisance,other[:,:,None])
        np.testing.assert_allclose(actual,zero,atol=2e-12)
    # A changed convention for sigma_v requires the inverse fourth-power
    # conversion of ctilde to leave its physical contribution invariant.
    nu=nuisance.copy();nu[7]=-.9
    original=module.PEFTs(k[:,None],mu[None,:],nu,table[:,:,None])
    converted=nu.copy();converted[7]*=(25./13.)**2
    actual=module.PEFTs(k[:,None],mu[None,:],converted,shared.table_sigma(table,k,13.)[:,:,None])
    np.testing.assert_allclose(actual,original,rtol=2e-13,atol=2e-12)
    # Signed white noise has exactly unit isotropic response.
    nu=nuisance.copy();nu[8]=1.;nu[10]=-321.
    shot=module.PEFTs(k[:,None],mu[None,:],nu,table[:,:,None])
    np.testing.assert_allclose(shot-zero,-321.,rtol=2e-14)
    q=np.array([.06,.09,.14]);p=np.array([.04,.08,.12,.18]);y=np.array([5.,8.,7.,3.])
    np.testing.assert_array_equal(shared.NumpyProxy.interp(q,p,y),shared.spline(p,y,q))
    print('Passed: physical zero-lag cancellation; NLO variance/ctilde conversion; signed isotropic shot; common input sampler.')


if __name__=='__main__':main()
