#!/usr/bin/env python3
"""Integration checks for model-specific BAO routing and the common limit.

Requires a prepared common-BAO comparison, but does not rerun its fits.
"""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np

PROJECT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--common-directory',type=Path,default=PROJECT/'Output_Symmetron_BAO_fits_Om0281_z05')
    ap.add_argument('--backend-path',type=Path)
    args=ap.parse_args()
    sys.path[:0]=[str(args.backend_path.resolve() if args.backend_path else PROJECT/'python'),str(PROJECT/'examples')]
    fkpt2=importlib.import_module('fkpt2');split=importlib.import_module('fit_symmetron_bao_separate')
    bao=importlib.import_module('fit_symmetron_bao');core=importlib.import_module('refit_symmetron_biases')
    paper=importlib.import_module('reproduce_symmetron_paper');fixed=importlib.import_module('fit_symmetron_full_paper')
    directory=args.common_directory.resolve();meta=json.loads((directory/'preparation.json').read_text())
    source=Path(meta['source']);record=json.loads((source/'comparison.json').read_text())
    common=json.loads((directory/'fit_results.json').read_text());spectrum=bao.Spectrum(source,record,paper)
    emulator=split.ModelEmulator(directory,spectrum,core,paper,fixed)
    rows=paper.read_rows(directory/'published/figure6_absolute.csv');largest=0.
    for sharing in split.SHARING:
        joint=split.SeparateBAO(emulator,core,paper,rows,sharing==split.SHARING[1])
        for policy in split.POLICIES:
            control=common['fits'][sharing]['both'][policy];z=joint.embed_common(control)
            loss=float(np.sum(joint.residual(z)**2))
            np.testing.assert_allclose(loss,control['loss'],rtol=2e-12)
            expected=[]
            for h,names in joint.specs:
                for m in names:
                    t=np.loadtxt(directory/'fits'/sharing/'both'/policy/h/f'{m}.txt')
                    q=joint.refs[h,m]['q']
                    expected.extend((q*np.interp(q,t[:,0],t[:,1]),q*np.interp(q,t[:,0],t[:,2])))
            np.testing.assert_allclose(joint.values(z),np.concatenate(expected),rtol=3e-13)
        # Widely separated spectral pairs test routing away from the common
        # surface, including when EFT coefficients are shared between models.
        z=joint.embed_common(common['fits'][sharing]['both'][split.POLICIES[1]])
        z[:4]=[1.0173,.93,1.0617,.74]
        start=0;indices={m:[] for m in split.MODELS}
        for problem in joint.states(z,False):
            for case in problem.cases:
                n=len(case['y']);indices[case['name']].extend(range(start,start+n));start+=n
        J=joint.jac(z)
        for i,m in enumerate(split.MODELS):
            other=split.MODELS[1-i]
            np.testing.assert_array_equal(J[np.ix_(indices[other],[2*i,2*i+1])],0.)
            assert np.max(abs(J[np.ix_(indices[m],[2*i,2*i+1])]))>1.
            for column,step in ((2*i,1e-5),(2*i+1,1e-3)):
                trial=z.copy();trial[column]+=step;delta=joint.values(trial)-joint.values(z)
                np.testing.assert_array_equal(delta[indices[other]],0.)
                assert np.max(abs(delta[indices[m]]))>1e-4
        largest=max(largest,bao.derivative_check(joint,z))
    print('Passed: common-limit saved multipoles/loss; independent model BAO responses with separate/shared EFT; four-parameter Jacobian (max error %.3e).'%largest)


if __name__=='__main__':main()
