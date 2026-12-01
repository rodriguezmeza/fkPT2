#!/usr/bin/env python3
"""Download/verify the documented public BOSS CMASS likelihood data and pack it.

Requires h5py for import only. Selection follows PyBird io_pb.py, lines 179--215
at the pinned commit: covariance index = radial_index + ell_index * n_radial.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

import h5py
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'python'))
from fkpt2_survey_data import SurveyData

COMMIT = 'e1337ef70cf6df66adb2c570c065595563aa9574'
BLOB = '4b61d531681d35fb6fffbf38da737e854ee3c6ce'
SHA256 = 'a58e345623aaee3167d9fa6cc657cc3d2c891e4172188f606ffbce388a45e72a'
SIZE = 16050656
URL = f'https://raw.githubusercontent.com/pierrexyz/pybird/{COMMIT}/data/eftboss/boss_dr12_2pt.h5'


def verify(path):
    raw = Path(path).read_bytes()
    if len(raw) != SIZE or hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError('The public BOSS data container differs from the pinned release or is truncated')
    return raw


def download(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): verify(path); return
    partial = path.with_suffix(path.suffix+'.part')
    for _ in range(5):
        start = partial.stat().st_size if partial.exists() else 0
        if start >= SIZE: break
        headers = {'User-Agent':'fkpt2-public-survey-example'}
        if start: headers['Range'] = f'bytes={start}-'
        with urllib.request.urlopen(urllib.request.Request(URL, headers=headers), timeout=30) as response:
            if start and (response.status != 206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-')):
                raise ValueError('Server did not honor the resume range; cached partial file retained')
            with partial.open('ab' if start else 'wb') as output:
                while True:
                    block = response.read(262144)
                    if not block: break
                    output.write(block)
    verify(partial)
    partial.replace(path)


def prepare(source, output, minimum=30., maximum=130.):
    raw = verify(source)
    with h5py.File(source) as f:
        sample = f['cmass_ngc']; cf = sample['bCf']; all_s = cf['x'][()]
        selected = np.flatnonzero((all_s >= minimum) & (all_s <= maximum))
        if not len(selected) or np.any(np.diff(selected) != 1): raise ValueError('Scale cut must select contiguous bins')
        indices = np.concatenate((selected, selected+len(all_s)))
        values = np.concatenate((cf['l0'][()], cf['l2'][()]))[indices]
        covariance = cf['cov'][()][np.ix_(indices, indices)]
        s = all_s[selected]; width = float(cf['binsize'][()]); z = float(sample['z/eff'][()])
        hfid = .676  # Unit convention; it cancels from the normalized AP ratios.
        geometry = {'h':hfid, 'H':100*hfid*float(sample['fid/H'][()]),
                    'D_M':299792.458/(100*hfid)*(1+z)*float(sample['fid/D'][()])}
        metadata = {'label':'BOSS DR12 CMASS NGC (z=0.57)', 'measurement_type':'survey',
            'source':URL, 'redshift':z, 'statistic':'xi', 'ordering':'multipole_major',
            'separation_unit':'Mpc/h_fid', 'estimator':'Angular-cell Landy-Szalay correlation multipoles',
            'window_convention':'ls_angular_corrected', 'covariance_mocks':int(cf['nsims'][()]),
            'fiducial_class':{'h':hfid,'Omega_b':.05,'Omega_cdm':.26,'N_ur':3.046},
            'fiducial_geometry':geometry, 'public_data_sha256':hashlib.sha256(raw).hexdigest(),
            'source_git_commit':COMMIT, 'source_git_blob_sha1':BLOB,
            'source_covariance_indices':indices.tolist(), 'source_radial_centers':all_s.tolist(),
            'source_bin_width':width, 'source_covariance_shape':list(cf['cov'].shape),
            'reader_source':f'https://github.com/pierrexyz/pybird/blob/{COMMIT}/pybird/io_pb.py#L179-L215',
            'fiducial_note':'Use the stored H/H0 and H0*DA/c values verbatim; the approximate Omega_m label is not used to recompute them. h_fid is only a unit conversion convention.',
            'catalogue_reference':'https://arxiv.org/abs/2110.07539'}
        edges = np.r_[s-width/2, s[-1]+width/2]
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, s=s, bin_edges=edges, ells=[0,2], data=values,
                        covariance=covariance, metadata=json.dumps(metadata, allow_nan=False))
    survey = SurveyData({'path':str(output), 'likelihood':{'kind':'hartlap','mocks':metadata['covariance_mocks']}})
    audit = survey.describe() | {'mapping_verified':True, 'selected_radial_indices':selected.tolist()}
    output.with_suffix('.mapping.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=PROJECT/'work/boss_dr12/original_analysis/boss_dr12_2pt.h5')
    p.add_argument('--output', type=Path, default=PROJECT/'work/boss_dr12/prepared/cmass_ngc.npz')
    p.add_argument('--download', action='store_true')
    a = p.parse_args()
    if a.download: download(a.source)
    print(json.dumps(prepare(a.source, a.output),indent=2))
