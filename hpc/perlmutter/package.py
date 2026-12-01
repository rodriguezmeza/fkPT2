#!/usr/bin/env python3
"""Build a clean portable source archive, optionally carrying prepared analysis.

Uses setuptools' explicit sdist manifest, including current uncommitted source.
Never transfers a venv, architecture-specific executable, credentials or .git.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'dist/fkpt2-perlmutter.tar.gz')
    parser.add_argument('--include-analysis', action='store_true', help='Include prepared data, configurations and model artifacts from work/perlmutter and work/symmetron_mcmc')
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='fkpt2-bundle-') as directory:
        temporary = Path(directory)
        subprocess.run([sys.executable, '-c', 'from setuptools.build_meta import build_sdist; import sys; build_sdist(sys.argv[1])',
                        str(temporary)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        source = next(temporary.glob('*.tar.gz'))
        with tarfile.open(source) as original, tarfile.open(destination, 'w:gz') as bundle:
            top = Path(original.getmembers()[0].name).parts[0]
            for member in original.getmembers():
                if member.issym() or member.islnk():
                    raise ValueError(f'Unexpected source symlink: {member.name}')
                if member.isfile() and member.name.endswith(('.so', '.o', '.a', '.dylib', '.pyc')):
                    raise ValueError(f'Unexpected compiled source artifact: {member.name}')
                bundle.addfile(member, original.extractfile(member) if member.isfile() else None)
            if args.include_analysis:
                paths = list((ROOT/'work/perlmutter/data').glob('*.npz'))
                for name in ('gsm', 'symmetron'):
                    for filename in ('model.fkem', 'model.json', 'validation.json', 'validation.npz', 'dataset.npz'):
                        path = ROOT/'work/perlmutter'/name/filename
                        if path.is_file():
                            paths.append(path)
                for path in (ROOT/'work/perlmutter/symmetron_full').glob('*'):
                    if path.name in ('model.fkem', 'model.json', 'validation.json', 'validation.npz', 'dataset.npz'):
                        paths.append(path)
                study = ROOT/'work/symmetron_mcmc'
                paths.extend((study/'configs').glob('*.json'))
                paths.extend((study/'data').glob('*.npz'))
                for path in study.glob('*/*/*'):
                    if path.name in ('model.fkem', 'model.json', 'validation.json', 'validation.npz', 'dataset.npz'):
                        paths.append(path)
                for path in sorted(paths):
                    if path.is_symlink():
                        raise ValueError(f'Analysis symlink is unsupported: {path}')
                    bundle.add(path, arcname=str(Path(top)/path.relative_to(ROOT)), recursive=False)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix(destination.suffix+'.sha256').write_text(f'{digest}  {destination.name}\n')
    print(json.dumps({'archive': str(destination), 'sha256': digest, 'includes_analysis': args.include_analysis}, indent=2))


if __name__ == '__main__':
    main()
