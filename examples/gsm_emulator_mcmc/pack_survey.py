#!/usr/bin/env python3
"""Pack an explicitly aligned xi/covariance/metadata set for run.py.

The table has columns s, xi_ell1, xi_ell2, ...; covariance is multipole-major.
Bins must already match the covariance. No rebinning or mask is inferred.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'python'))
from fkpt2_survey_data import SurveyData


def pack(table, covariance, edges, ells, metadata, output, likelihood):
    table, covariance, edges = np.asarray(table), np.asarray(covariance), np.asarray(edges)
    if table.ndim != 2 or table.shape[1] != 1+len(ells):
        raise ValueError('Table columns must be s followed by one column for each declared ell')
    data = table[:, 1:].T.ravel()
    if covariance.shape != (len(data), len(data)):
        raise ValueError('Data and covariance bases differ; supply a matched set, with documented binning')
    # Validate before replacing a destination file.
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        trial = Path(directory)/'measurement.npz'
        np.savez_compressed(trial, data=data, covariance=covariance, s=table[:, 0],
                            bin_edges=edges, ells=ells, metadata=json.dumps(metadata, allow_nan=False))
        SurveyData({'path': str(trial), 'likelihood': likelihood})
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(trial.read_bytes())
    return SurveyData({'path': str(output), 'likelihood': likelihood})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--covariance', type=Path, required=True)
    p.add_argument('--bin-edges', type=Path, required=True)
    p.add_argument('--ells', type=int, nargs='+', required=True)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--likelihood', choices=('gaussian','hartlap','sellentin_heavens'), required=True)
    p.add_argument('--mocks', type=int)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    policy = {'kind': a.likelihood}
    if a.mocks is not None: policy['mocks'] = a.mocks
    survey = pack(np.loadtxt(a.data), np.loadtxt(a.covariance), np.loadtxt(a.bin_edges), a.ells,
                  json.loads(a.metadata.read_text()), a.output, policy)
    print(json.dumps(survey.describe(), indent=2))


if __name__ == '__main__': main()
