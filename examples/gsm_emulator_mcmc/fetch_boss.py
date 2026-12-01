#!/usr/bin/env python3
"""Fetch and audit the official pre-reconstruction BOSS DR12 full-shape release.

This archive alone is NOT a matched 20--130 Mpc/h data/covariance/window bundle.
The audit deliberately does not guess its unlabeled covariance bin mapping.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np

URL = 'https://data.sdss.org/sas/dr12/boss/papers/clustering/Satpathy_etal_2016_COMBINEDDR12_full_shape_corrfunc_multipoles.zip'
SHA256 = 'eb44d1b2d2ba3a484ebb320d7d65dbfb7236c3e5d7b827386f04a3eb60c0bd3a'


def fetch(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    archive = output/URL.rsplit('/', 1)[-1]
    if not archive.exists():
        with urllib.request.urlopen(URL, timeout=60) as response: content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError('BOSS archive checksum changed; review the release before importing it')
        archive.write_bytes(content)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Cached BOSS archive checksum differs from the pinned release')
    files = {}
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith('Satpathy_2016_') and name.endswith(('.dat','.txt')):
                content = z.read(name)
                # Use only vetted basenames, never extract arbitrary archive paths.
                (output/Path(name).name).write_bytes(content)
                array = np.loadtxt(io.BytesIO(content))
                files[name] = {'shape': list(array.shape), 'sha256': hashlib.sha256(content).hexdigest()}
    audit = {'source': URL, 'sha256': SHA256, 'files': files, 'fit_ready': False,
        'missing': ['Covariance bin labels/edges and exact rebinning weights for the finely sampled multipoles',
                    'Paper-specific 20--130 Mpc/h covariance (paper uses 1000 mocks; release analysis uses 997)',
                    'Measured residual estimator response, if any; angular Landy-Szalay multipoles already divide by RR'],
        'estimator_reference': 'https://arxiv.org/html/1607.03148',
        'paper': 'https://arxiv.org/abs/2310.17834'}
    (output/'input_audit.json').write_text(json.dumps(audit, indent=2))
    return audit


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[2]/'work/boss_dr12/input')
    a = p.parse_args()
    print(json.dumps(fetch(a.output), indent=2))
