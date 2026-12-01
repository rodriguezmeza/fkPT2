# Local validation record

Validated on 2026-11-27 in a fresh CPython 3.12 virtual environment on macOS
ARM64. This records serial software tests; Perlmutter/Cray MPI validation is
provided by `validate.sbatch` and has not been run here.

The pinned environment installed and compiled successfully. The portable
archive was extracted to a temporary directory and rebuilt as a wheel.
Workflow tests (16), emulator tests (11), the existing sampler tests (10),
observation-operator tests (8, one skipped), survey-data tests (13), native
GSM regression checks and native/Python Symmetron regression checks passed.

Both examples were evaluated against the checksum-pinned public BOSS CMASS
measurements. At the **default configuration reference points**, doubling the
applicable numerical resolutions changed the predictions by chi2=0.000219
for GSM and 0.000170 for Symmetron, below the required 0.01.

The complete generate/train/validate/Cobaya path was also exercised with small
pilots: 48 exact targets, two 32-node hidden layers, 64 independent validation
points, and local priors spanning **1% of each example's default prior width**.
These pilots used the full default native solver settings. They do not
validate an emulator across the default production priors.

| Pilot | Maximum prediction-error chi2 | Maximum absolute log-likelihood shift | Gate |
| --- | ---: | ---: | --- |
| GSM | 0.0000113 | 0.00924 | Passed |
| Symmetron | 0.000697 | 0.18182 | Passed |

Each pilot completed 12 accepted direct-model samples and 12 emulator samples,
then resumed the emulator checkpoint to 1000 accepted samples. GetDist chain
loading and marginal-summary generation succeeded for both. These narrow-prior,
short, single-chain runs are **software checks, not observational constraints**.

A local resident-likelihood timing at one fixed reference point gave about
8 microseconds per small pilot emulator evaluation, compared with 1.20 seconds
for GSM and 0.93 seconds for Symmetron using the direct models. This excludes
offline training and model loading and does not predict Perlmutter throughput
or the accuracy/speed of the larger default networks.

Generated logs, pilot configurations, validation arrays and test chains are
under `work/perlmutter/local_pilot_final/`; they are deliberately excluded
from transfer archives. Full-prior training and production MPI chains must
still be run using the supplied Perlmutter jobs. The mandatory gate remains
active for those models, including the maximum log-likelihood-shift check.
