Building and validating the fkPT2 manual

Use Python 3.11 or newer from the repository root:
    python -m pip install -r docs/requirements.txt
    python -m sphinx -E -a -n -W --keep-going -b html docs docs/_build/html

The root .readthedocs.yaml selects the same strict HTML build on Python 3.13.
Public validation builds the actual checkout before any version is released.
See release_readiness.rst and publishing.rst; hosted stable docs and PyPI are
separate snapshots. Detailed review reports are kept outside public source.

For method-specific citations see references.rst and ../CITATION.bib.
For the terminal manual, run man ./docs/man/fkpt2.1 from the repository root.
