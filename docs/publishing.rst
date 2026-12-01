Publish releases and documentation
==================================

Public validation before a release
-----------------------------------

The repository and validation are public. Follow :doc:`release_readiness`.
The development validation workflow builds this checkout without publishing
package files. PyPI and the stable manual remain versioned releases.
The currently reviewed source has changes beyond v0.1.0; increment the
version before publishing it. Commands below using 0.1.0 describe historical
release/backfill operations and must not upload changed code under that version.

PyPI releases
-------------

Use a dedicated release environment and build fresh distributions::

   python3 -m venv .venv-release
   source .venv-release/bin/activate
   python -m pip install build twine
   python -m build
   python -m twine check --strict dist/fkpt2-0.1.0.tar.gz dist/fkpt2-0.1.0-*.whl

Run ``python tests/test_packaging.py`` before uploading. It checks the source
distribution, wheel, editable installation, native commands, and runtime data
outside the source checkout. The source archive supports Linux and macOS
builds; each wheel supports only its recorded Python ABI, operating system,
and architecture.

Upload only the artifacts for the selected version to production PyPI::

   python -m twine upload --repository pypi \
       --username __token__ dist/fkpt2-0.1.0.tar.gz dist/fkpt2-0.1.0-*.whl

Twine reads an API token from the local keyring, ``TWINE_PASSWORD``, or
``~/.pypirc``, or prompts for it without echoing it. Tokens must stay outside
the repository. For the first upload, use an account token with permission
to create the ``fkpt2`` project. Future uploads can use a project-scoped token
or a configured PyPI Trusted Publisher. PyPI release files cannot be replaced;
increment the version in ``pyproject.toml`` for a new release.

After uploading, verify the public release in a fresh environment::

   python -m pip install --no-cache-dir --index-url https://pypi.org/simple fkpt2
   python -c "import fkpt2; print(fkpt2.available_models())"
   fkpt2 options=print-models

See the official
`packaging and upload guide <https://packaging.python.org/en/latest/tutorials/packaging-projects/>`_
and `PyPI Trusted Publishing guide <https://docs.pypi.org/trusted-publishers/>`_.

Build the complete wheel matrix
-------------------------------

The GitHub Actions workflow ``Build release wheels`` builds regular CPython
3.9--3.15 on native Linux x86_64/aarch64 and macOS Intel/Apple Silicon runners.
Linux jobs use manylinux_2_28 and musllinux_1_2 containers. The repaired
manylinux wheels also carry manylinux2014 / manylinux_2_17 compatibility
tags. There are 42 interpreter/platform combinations. The pinned configuration is in
``.github/cibuildwheel.toml``.

This historical backfill job is distinct from branch validation.
Publish the selected source archive first, then run this workflow from the Actions
tab with the exact published ``version`` (for example ``0.1.0``). It is manually dispatched; it does not run on source pushes. Every job downloads
the source archive from that PyPI release and checks its SHA256 before
building. The solver sources are not taken from a changing branch when
backfilling an existing release.

cibuildwheel repairs library dependencies with auditwheel/delocate and tests
the installed wheel outside the source tree. The runtime test hides compilers
and Make and checks both native commands, the Python API, bundled data,
offline tutor, and emulator. These wheels use the default addons with
``CLASSLIBON=0``, ``OPENMPMACHINE=0``, and ``USEGSL=0``. Linux builds also
force-include ``sys/types.h`` and the system ``/usr/include/strings.h``
through ``CPPFLAGS``
because the bundled ``general_libs/strings.h`` shadows the POSIX header
needed by ``strcasecmp`` with newer GCC versions. The type header declares
``mode_t`` explicitly for musl builds.

The final artifact ``fkpt2-VERSION-wheels`` is produced only after every job
succeeds and the collector verifies all 42 combinations and package metadata.
Download and unpack it into ``incoming/``, then publish using local PyPI
credentials::

   python scripts/check_wheel_matrix.py --version 0.1.0 --directory incoming
   python -m twine check --strict incoming/wheelhouse/*.whl
   python -m twine upload --repository pypi --username __token__ \
       --skip-existing incoming/wheelhouse/*.whl
   python scripts/check_wheel_matrix.py --version 0.1.0 --pypi

``--skip-existing`` preserves immutable files already published for that
version while adding the missing wheels. The ``source-provenance.json``
inside the artifact records the exact published archive and hash used for
the builds. The build workflow requires only repository read access; upload
credentials are read locally by Twine at the final publication step.

Local HTML build
----------------

Use Python 3.11 or newer and install the pinned documentation dependencies
in an environment for the docs.

.. code-block:: bash

   python3 -m pip install -r docs/requirements.txt
   python3 -m sphinx -E -a -n -W --keep-going -b html docs docs/_build/html

With the requirements installed, ``make -C docs html`` also builds the site.
Open ``docs/_build/html/index.html`` to preview it. The build reads the
reStructuredText pages, the existing Markdown guides, the package version,
and the canonical parameter definitions from the source tree. It needs
only the documentation dependencies.

Read the Docs
-------------

The repository-root ``.readthedocs.yaml`` selects the Python version,
documentation requirements, and ``docs/conf.py``. Read the Docs runs the
HTML builder and treats warnings as build errors.

#. Put the fkPT2 source and the root configuration file in the repository
   that will back the documentation project.
#. In Read the Docs, choose **Add project** and select that repository.
#. Enable the branch or tag to publish and check the first build log.
   Open the published **latest** version to verify navigation and search.

Read the Docs builds the site from the source files in the selected branch.
See the official
`project setup guide <https://docs.readthedocs.com/platform/stable/intro/add-project.html>`_
and
`configuration file reference <https://docs.readthedocs.com/platform/stable/config-file/v2.html>`_.
