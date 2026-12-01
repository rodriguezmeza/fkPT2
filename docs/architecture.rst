Architecture and execution contract
===================================

fkPT2 exposes the same native solver through the CLI, ``libfkpt2.a`` and
the Cython ``fkpt2`` module. The distribution and Python import are both
``fkpt2``; the project is named fkPT2.

Execution pipeline
------------------

#. ``include/run_parameters.def`` defines shared defaults and aliases.
   ``source/parameters.c`` merges parameter-file and explicit settings.
#. ``source/startrun.c`` validates the spectrum and prepares the 800-point
   integration table, model growth and the no-wiggle spectrum.
#. ``source/kfunctions.c`` computes normalization diagnostics and the
   wiggle/no-wiggle one-loop tables. ``source/rsd.c`` assembles biased,
   EFT-corrected power and its angular multipoles.
#. Addon descriptors register models, spectrum providers and result tables.
   CLPT constructs displacement correlators and correlations; GSM adds
   pairwise moments and the streaming projection.
#. ``source/results.c`` copies results into independently owned output
   buffers. Cython exposes NumPy results; the CLI writes labelled tables.

``setup.py`` invokes Make for the native archive and executables, then
links the Cython extension against that archive. Wheels carry native
commands, fixtures, citation metadata and the tutor documentation.
``pip install -e .`` must be repeated after native changes.

Concurrency and ownership
-------------------------

``source/workspace.c`` guards legacy global arrays with one process-wide
pthread mutex. Independent calls from multiple Python threads are safe by
serialization; they do not run independent native solves simultaneously.
Internal row jobs can use OpenMP inside that lock. Use separate processes
or MPI ranks for independent training targets or chains.

Each worker owns its temporary allocation list and error jump target in
thread-local storage. A failed row reports the lowest failing row after
the parallel region, then the top-level workspace releases allocations.
This is conditional on addons publishing only to disjoint output rows and
not mutating shared model state. Model authors must explicitly opt into
``parallel_growth`` only when their growth hooks satisfy that contract.

The emulator is independent of solver globals: loaded weights are
immutable and callers provide distinct scratch buffers. Concurrent
predictions can share a model with private workspaces. Python result arrays
and emulator objects keep the owners needed for their lifetimes.

Extension boundaries
--------------------

* Gravity hooks provide background, force and higher-order kernel sources.
* Spectrum hooks supply arrays; the linked CLASS addon is optional.
* Result hooks publish typed, labelled tables and diagnostics.
* ``python/fkpt2_emulator.py`` trains and exports networks; native C performs
  prediction and the reverse derivative.
* ``fkpt2_observation`` and ``fkpt2_survey_data`` implement observed-space
  transformations and covariance policies. ``fkpt2_inference`` binds
  those to training validation and Cobaya.

The build defaults are double precision, ``-O3 -fno-fast-math``, no GSL,
no linked CLASS and no OpenMP. Keep numerical compiler flags and addon
selection in analysis provenance. See :doc:`openmp`, :doc:`inference` and
:doc:`internal_power` for the numerical and scientific contracts.
