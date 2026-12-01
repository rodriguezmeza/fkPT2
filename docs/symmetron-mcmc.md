# Symmetron emulator training and MCMC

The [runnable Symmetron workflow](https://github.com/rodriguezmeza/fkPT2/blob/main/examples/symmetron_emulator_mcmc/README.md)
extends the GSM/CMASS pipeline to independent RSD power-spectrum analyses
of BOSS DR12 CMASS NGC and DESI DR1, for both `Symmetron` and
`SymmetronFull`. Each model has its own native training set, validated C
emulator and Cobaya chains. The default analysis fits cosmology, all three
gravity parameters, bias, EFT counterterms and residual shot noise.

DESI data are checksum-pinned RSD-only release likelihoods with their
matched rotated windows and corrected covariance. All six DR1 full-shape
tracer bins are supported. The surveys are analyzed separately, with no
additional compressed BAO likelihood. See the runnable guide for priors,
data conventions, independent accuracy gates, Slurm dependencies,
checkpoint continuation, GetDist plots and posterior native checks.

```bash
python examples/symmetron_emulator_mcmc/run.py prepare --download
python examples/symmetron_emulator_mcmc/run.py generate --workers 8
python examples/symmetron_emulator_mcmc/run.py train
python examples/symmetron_emulator_mcmc/run.py validate --workers 8
python examples/symmetron_emulator_mcmc/run.py sample --survey desi-lrg1 --model full
```

The defaults prepare CMASS and DESI LRG1 for both models. Sample each model
and survey independently. Training sizes are starting settings; production
constraints require passing accuracy checks and converged chains.
