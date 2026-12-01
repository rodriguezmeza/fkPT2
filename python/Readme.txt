fkPT2 Python interface and analysis modules

Install from the repository root with python -m pip install . (or -e .).
The distribution and extension import remain fkpt2. Native sources are
compiled by Make through setup.py. Reinstall after C/Cython changes.

Core runtime: NumPy plus the bundled native library and commands.
Offline emulator training: fkpt2_emulator (NumPy).
Observation/covariance/inference: fkpt2_observation, fkpt2_survey_data,
fkpt2_inference (SciPy for relevant operations).
HMC/NUTS: fkpt2_hmc; optional Cobaya adapter: fkpt2_cobaya.
CLASS spectrum provider: fkpt2_class (matching classy or linked CLASS).
Optional full inference stack: python -m pip install '.[inference]'.

See docs/fkpt2-python.md, docs/architecture.rst, docs/inference.rst and
docs/internal_power.rst. Cite fkPT for fkPT calculations and MGPT for
MGPT-derived CLPT/GSM machinery; see CITATION.bib and docs/references.rst.
