#!/usr/bin/env python3
"""Prepare checksum-pinned public BOSS CMASS xi and windowed P(k) data."""
import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'examples/gsm_emulator_mcmc'))
from prepare_cmass import COMMIT, SHA256, URL, download, prepare, verify


def prepare_power(source, output, minimum=.02, maximum=.17):
    verify(source)
    with h5py.File(source) as container:
        sample = container['cmass_ngc']
        power = sample['bPk']
        k = power['x'][()]
        selected = np.flatnonzero((k >= minimum) & (k <= maximum))
        if len(selected) < 2:
            raise ValueError('Power scale cut selects fewer than two bins')
        indices = np.concatenate([selected, selected+len(k)])
        data = np.concatenate([power['l0'][()], power['l2'][()]])[indices]
        covariance = power['cov'][()][np.ix_(indices, indices)]
        # Input ell=4 is retained even though the likelihood observes ell=0,2.
        window = power['survey_mask/mat_kp'][()][:2, :3, selected, :]
        p = power['survey_mask/arr_p'][()]
        z = float(sample['z/eff'][()])
        h = .676
        metadata = dict(label='BOSS DR12 CMASS NGC P0/P2', statistic='pk', measurement_type='survey',
                        ordering='multipole_major', power_unit='(Mpc/h_fid)^3', k_unit='h_fid/Mpc',
                        window_convention='release_discrete_matrix', covariance_mocks=int(power['nsims'][()]),
                        redshift=z, source=URL, public_data_sha256=SHA256, source_git_commit=COMMIT,
                        source_covariance_indices=indices.tolist(), input_ells=[0, 2, 4],
                        fiducial_class={'h': h, 'Omega_b': .05, 'Omega_cdm': .26, 'N_ur': 3.046},
                        fiducial_geometry={'h': h, 'H': 100*h*float(sample['fid/H'][()]),
                                           'D_M': 299792.458/(100*h)*(1+z)*float(sample['fid/D'][()])},
                        reader_source=f'https://github.com/pierrexyz/pybird/blob/{COMMIT}/pybird/io_pb.py',
                        projection_source=f'https://github.com/pierrexyz/pybird/blob/{COMMIT}/pybird/projection.py',
                        scale_cut=[minimum, maximum],
                        binning='Release matrix maps directly to measured k bins; no second binning or dp weight',
                        catalogue_reference='https://arxiv.org/abs/2110.07539')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, k=k[selected], ells=[0, 2], data=data, covariance=covariance,
                        window_p=p, window=window, metadata=json.dumps(metadata, allow_nan=False))
    output.with_suffix('.mapping.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'work/perlmutter/data/boss_dr12_2pt.h5')
    parser.add_argument('--output', type=Path, default=ROOT/'work/perlmutter/data')
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    if args.download:
        download(args.source)
    prepare(args.source, args.output/'cmass_xi.npz')
    prepare_power(args.source, args.output/'cmass_pk.npz')
    print(f'Prepared measured xi and P(k) bundles in {args.output.resolve()}')


if __name__ == '__main__':
    main()
