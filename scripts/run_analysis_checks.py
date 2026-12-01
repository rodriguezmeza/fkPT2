#!/usr/bin/env python3
"""Run portable, offline analysis checks as subprocesses with real exit status."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = (
    'test_emulator_mcmc_example.py', 'test_mcmc_saved.py', 'test_hmc.py',
    'test_observation_operator.py', 'test_survey_data.py', 'test_perlmutter.py',
    'test_symmetron_mcmc.py', 'test_symmetron_report.py',
    'test_symmetron_delayed.py', 'test_symmetron_basis.py',
    'test_bao_input.py', 'test_fog_fit.py', 'test_ir_damping_fit.py',
    'test_ir_resummation.py',
)

def main():
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT/'python'), env.get('PYTHONPATH', '')])
    for name in TESTS:
        print(f'Analysis check: {name}', flush=True)
        subprocess.run([sys.executable, str(ROOT/'tests'/name)], cwd=ROOT, env=env, check=True)
    print(f'All {len(TESTS)} analysis test scripts completed.', flush=True)

if __name__ == '__main__':
    main()
