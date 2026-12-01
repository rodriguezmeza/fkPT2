#!/usr/bin/env python3
"""Convert checksum-pinned DESI DR1 RSD likelihoods to the fkPT2 data basis."""
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np

from fkpt2_inference import atomic_json, sha256
from fkpt2_observation import flat_lcdm_background
from fkpt2_survey_data import validate_covariance

RELEASE = json.loads(Path(__file__).with_name('desi_dr1.json').read_text())


def filename(sample):
    entry = RELEASE['samples'][sample]
    lo, hi = entry['zrange']
    return (f"likelihood_spectrum-poles-rotated_syst-rotation-hod-photo_{entry['tracer']}"
            f'_GCcomb_z{lo:.1f}-{hi:.1f}_thetacut0.05.h5')


def verify(source, sample):
    if sha256(source) != RELEASE['samples'][sample]['sha256']:
        raise ValueError(f'DESI release checksum mismatch for {sample}: {source}')


def download(source, sample):
    source = Path(source)
    if source.exists():
        verify(source, sample)
        return
    source.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with urlopen(RELEASE['base_url']+filename(sample), timeout=120) as response, \
                tempfile.NamedTemporaryFile(dir=source.parent, delete=False) as stream:
            temporary = Path(stream.name)
            while True:
                block = response.read(1024*1024)
                if not block:
                    break
                stream.write(block)
        verify(temporary, sample)
        os.replace(temporary, source)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def labels(group):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in group['labels_values'][()]]


def prepare(source, output, sample, minimum=.02, maximum=.17):
    """Preserve release ordering, normalization, rotation and all theory columns.

    The stored `value` is already normalized and shot-subtracted (lsstypes
    Mesh2SpectrumPole); neither norm division nor shot subtraction runs again.
    window/value has axes [observed ell, k, true ell, p] after reshaping.
    """
    import h5py
    if not np.isfinite([minimum, maximum]).all() or not .02 <= minimum < maximum <= .2:
        raise ValueError('DESI scale cuts must satisfy .02 <= kmin < kmax <= .2')
    verify(source, sample)
    entry = RELEASE['samples'][sample]
    with h5py.File(source, 'r') as container:
        if container['name'][()] != b'gaussian_likelihood':
            raise ValueError('Expected the packaged DESI Gaussian likelihood')
        for prefix in ('observable', 'covariance/observable', 'window/observable', 'window/theory'):
            if labels(container[prefix]) != ['spectrum']:
                raise ValueError('Use RSD-only spectrum products, without a BAO block')
        observed = container['observable/spectrum']
        if labels(observed) != ['0', '2'] or labels(container['window/theory/spectrum']) != ['0', '2', '4']:
            raise ValueError('Unexpected observed or theory multipole order')
        k = observed['0/k'][()]
        for prefix in ('observable', 'covariance/observable', 'window/observable'):
            spectrum = container[prefix+'/spectrum']
            if labels(spectrum) != ['0', '2']:
                raise ValueError('Covariance/window multipole ordering differs from data')
            for ell in (0, 2):
                if (not np.allclose(spectrum[f'{ell}/k'][()], k, rtol=1e-12, atol=1e-14)
                        or not np.array_equal(spectrum[f'{ell}/k_edges'][()], observed[f'{ell}/k_edges'][()])):
                    raise ValueError('Covariance/window coordinates differ from data')
        z = float(observed.attrs['zeff'])
        if not np.isclose(z, entry['zeff'], rtol=0, atol=1e-12):
            raise ValueError('Effective redshift differs from the pinned sample')
        selected = np.flatnonzero((k >= minimum) & (k <= maximum))
        if len(selected) < 2:
            raise ValueError('Scale cut selects fewer than two power bins')
        indices = np.concatenate([selected, selected+len(k)])
        p = container['window/theory/spectrum/0/k'][()]
        for ell in (2, 4):
            if not np.array_equal(container[f'window/theory/spectrum/{ell}/k'][()], p):
                raise ValueError('Theory multipoles require a common window support')
        matrix = container['window/value'][()]
        if matrix.shape != (2*len(k), 3*len(p)):
            raise ValueError('Release matrix shape differs from its declared axes')
        window = matrix.reshape(2, len(k), 3, len(p)).transpose(0, 2, 1, 3)[:, :, selected, :]
        data = np.concatenate([observed[f'{ell}/value'][()] for ell in (0, 2)])[indices]
        covariance = container['covariance/value'][()][np.ix_(indices, indices)]
        validate_covariance(covariance, len(data))
        shot = observed['0/num_shotnoise'][()]/observed['0/norm'][()]
        edges = observed['0/k_edges'][()][selected]
    metadata = dict(label=f"DESI DR1 {entry['tracer']} GCcomb z={entry['zrange']} P0/P2",
                    statistic='pk', measurement_type='survey', ordering='multipole_major',
                    redshift=z, source=RELEASE['base_url']+filename(sample),
                    public_data_sha256=entry['sha256'], release=RELEASE['release'],
                    reader_source=RELEASE['reader_source'], documentation=RELEASE['documentation'],
                    fiducial_source=RELEASE['fiducial_source'], fiducial_class=RELEASE['fiducial_class'],
                    fiducial_geometry=flat_lcdm_background(RELEASE['fiducial_class'], z),
                    power_unit='(Mpc/h_fid)^3', k_unit='h_fid/Mpc', input_ells=[0, 2, 4],
                    window_convention='release_discrete_matrix', covariance_mocks=1000,
                    covariance_pre_corrected=True, source_covariance_indices=indices.tolist(),
                    scale_cut=[minimum, maximum], shotnoise_subtracted=True,
                    release_shotnoise_mean=float(np.mean(shot)),
                    covariance_convention='Released rescaled covariance with rotation/HOD/photo contributions; Gaussian, no additional Hartlap or Percival factor',
                    estimator='Released theta-cut rotated RIC/AMR-corrected FKP multipoles',
                    binning='Released matrix already integrates theory into measured bins; no extra dp or rotation')
    output = Path(output)
    arrays = dict(k=k[selected], k_edges=edges, ells=np.array([0, 2]), data=data, covariance=covariance,
                  window_p=p, window=window, metadata=np.array(json.dumps(metadata, allow_nan=False)))
    if output.exists():
        with np.load(output, allow_pickle=False) as old:
            if set(old.files) != set(arrays) or any(not np.array_equal(old[key], value) for key, value in arrays.items()):
                raise ValueError('Prepared data differs; use a new --work directory')
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, output)
    atomic_json(output.with_suffix('.mapping.json'), metadata)
    return metadata
