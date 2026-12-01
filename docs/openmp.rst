OpenMP behavior and performance review
======================================

OpenMP is opt-in at build time. Published default wheels are built serially;
setting ``numberThreads`` does not activate OpenMP in a serial binary.
Inspect ``options=make-info`` before interpreting a timing result.

.. code-block:: bash

   make -j4 OPENMPMACHINE=1 CC=gcc all
   FKPT2_MAKE_ARGS="OPENMPMACHINE=1 CC=gcc" python -m pip install .
   fkpt2 options=make-info
   fkpt2 numberThreads=4 Nk=64 nquadSteps=256 rootDir=Output_threads

On macOS choose an OpenMP-capable compiler, such as an installed Homebrew
GCC (``CC=gcc-15``). Apple Clang requires a separately configured libomp.
Both the native archive and Python extension must link the same compatible
OpenMP runtime. Follow :doc:`installation` for platform configuration.

Parallel work and serial limits
-------------------------------

The shared ``fkpt2_parallel_for`` helper uses
``schedule(guided)`` and caps threads by row count and the OpenMP thread
limit. The current loops cover growth-spectrum rows, loop-k rows, CLPT
kernels, q transforms and correlations, velocity moments and GSM projection.
Each row accumulates in a fixed local order and writes its own output.
There is no parallel floating-point reduction over the global result table.

Input parsing, endpoint fits, sine-transform smoothing, some diagnostics,
result copies and file output remain serial. Amdahl's law limits end-to-end
speedup. Short runs can slow down through thread startup, repeated small
regions, memory traffic and allocator bookkeeping. SymmetronFull kernels
have a different cost balance from fast fkPT kernels; do not transfer one
benchmark's speedup to another model or machine.

The solver's global mutex serializes independent solver calls within one
process. Cython releases the GIL, but that does not remove this native lock.
The emulator uses immutable weights and private workspaces; its small dense
network prediction does not use the native solver's OpenMP row regions.

Testing and measurement
-----------------------

.. code-block:: bash

   make OPENMPMACHINE=1 CC=gcc test-openmp
   PYTHONPATH=python python scripts/audit_numerics.py --output work/audit-metrics.json

``test-openmp`` checks CLI byte equality and Python array equality at one
and four threads, including F5/DGP GSM, both Symmetron models and recovery
after a worker error. Equality on these cases is not a proof that every
future addon is race-free. ThreadSanitizer and multi-machine stress tests
remain useful additional validation.

The audit records repeated in-memory timings and all thread counts on the
same OpenMP binary, and compares one OpenMP thread to a serial build where
available. Use medians, state the grid and compiler, and avoid other heavy
jobs during measurement. Preserve the dated
measurements rather than interpreting them as a machine-independent speedup promise.

For independent processes/ranks, start with ``numberThreads=1`` and
``OMP_NUM_THREADS=1``. Allocate CPUs so that ranks times native threads,
plus any BLAS workers, fit the allocation. Pinning and NUMA placement must
be measured on the destination cluster; the local audit is not a Perlmutter
performance result.
