# fkPT2 on Perlmutter

The complete guide is [docs/perlmutter.md](../../docs/perlmutter.md).
See [VALIDATION.md](VALIDATION.md) for completed local tests and their limits.
This directory provides a source packager, a project virtual environment,
native compilation, validation jobs, offline emulator training and MPI Cobaya
sampling. Build the environment on the destination machine.

Two examples use **measured** BOSS DR12 CMASS NGC data at z=0.57:

| Example | Theory | Measurements |
| --- | --- | --- |
| `gsm` | LCDM + CLPT + Gaussian streaming | xi0, xi2; 30–130 Mpc/h |
| `symmetron` | Fast Symmetron RSD power | P0, P2; 0.02–0.17 h/Mpc, released survey mask |

They are conditional fits at fixed background cosmology. Fast Symmetron does
not support GSM; it omits nonlinear screening vertices. The configurations
are analysis starting points, with mandatory emulator and numerical checks.
No converged observational constraints are bundled.

The [both-model Symmetron workflow](../../examples/symmetron_emulator_mcmc/README.md)
adds independent DESI DR1 and CMASS RSD analyses with `Symmetron` and
`SymmetronFull`, including preparation of all six DESI tracer bins,
cosmological/gravity sampling, Slurm dependencies and posterior native checks.
Use `symmetron-train.sbatch SURVEY fast|full` and
`symmetron-sample.sbatch SURVEY fast|full` after preparing those studies.

From the local checkout, using Python with setuptools and Cython:

```bash
python3 hpc/perlmutter/package.py
# Transfer BOTH files to your chosen Perlmutter directory:
scp dist/fkpt2-perlmutter.tar.gz dist/fkpt2-perlmutter.tar.gz.sha256 USER@perlmutter.nersc.gov:DESTINATION/
```

On a Perlmutter login node:

```bash
sha256sum -c fkpt2-perlmutter.tar.gz.sha256
tar -xzf fkpt2-perlmutter.tar.gz
cd fkpt2-0.1.0
bash hpc/perlmutter/bootstrap.sh
source hpc/perlmutter/env.sh
python hpc/perlmutter/prepare_data.py --download
sbatch -A YOUR_CPU_ACCOUNT hpc/perlmutter/validate.sbatch
```

After the validation job succeeds:

```bash
train_gsm=$(sbatch --parsable -A YOUR_CPU_ACCOUNT hpc/perlmutter/train.sbatch gsm)
train_sym=$(sbatch --parsable -A YOUR_CPU_ACCOUNT hpc/perlmutter/train.sbatch symmetron)
sbatch -A YOUR_CPU_ACCOUNT --dependency=afterok:${train_gsm} hpc/perlmutter/sample.sbatch gsm
sbatch -A YOUR_CPU_ACCOUNT --dependency=afterok:${train_sym} hpc/perlmutter/sample.sbatch symmetron
```

Replace the account, username and destination. Submit from the unpacked
project root. Sampling jobs will not start if training or accuracy checks
fail. See the full guide for resuming, precomputed emulators, direct-model
cross-checks, chain analysis, validation limits and local serial tests.
