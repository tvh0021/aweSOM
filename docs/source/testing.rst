Testing
=======

We use `pytest`_ for the test module. The dependency has already been included in the `requirements.txt` file and should be installed automatically with aweSOM.

Functionality tests
-------------------

Run tests for all modules in the root directory of the repository:

.. code-block:: bash

    python -m pytest

You can also run specific test modules by specifying the path to the test file:

.. code-block:: bash

    python -m pytest tests/[module]_test.py

Or run a specific test function within a module:

.. code-block:: bash

    python -m pytest tests/[module]_test.py::test_[function]

Two tests in ``sce_test.py`` import JAX with ``pytest.importorskip("jax")``.
Without JAX, pytest skips ``test_jax_gpu_available`` and ``test_jax_cpu_available`` and runs the other four tests.
With JAX installed and no GPU, all six tests pass (``test_jax_gpu_available`` loads a separate copy of ``aweSOM.sce`` under a mocked GPU backend).
SCE itself runs on the CPU with NumPy when JAX or a GPU is missing.
The ensemble loop itself works on integer contingency tables and does not need a GPU; ``sce_loop_test.py`` checks it
against the original mask-by-mask loop (bitwise on NumPy, to float32 precision on a JAX device).
``combine_clumps_test.py`` tests the clump helpers of the plasma example and is skipped when ``tqdm`` is not installed
(``pip install -r examples/plasma-turbulence/requirements.txt`` installs it).
``model_test.py`` checks ``SOMModel`` and ``Scaler`` across HDF5 and plain-text round-trips. Labels from ``SOMModel``
match ``Lattice.predict`` when the input is scaled at the same precision as the training data, whereas a lattice trained
on float32 features scaled in float32 differs from the float64 ``Scaler`` on 11,544 of :math:`10^7` binary black hole
points, or 0.12%.
``merge_target_test.py`` checks target-count cluster merging, threshold replay with ``merge_cost_used``, the ``float64`` U-matrix requirement, and frozen model metadata round-trips.
``inference_patch_test.py`` checks ``best_match_nodes_patch`` and ``aweSOM.predict(..., backend="patch")`` for bitwise agreement with ``best_match_nodes`` across smooth and random lattices, patch sizes, exact ties, and non-finite inputs, while ``model_test.py`` and ``inference_test.py`` also check ``SOMModel.predict(..., backend="patch")`` and the shared tie and non-finite contract.
``inference_screen_test.py`` checks ``best_match_nodes_screen`` against ``best_match_nodes`` across exact ties, non-finite inputs, single-node lattices, and ``float32`` runner-up overflow fallback.
``stream_test.py``, ``stream_input_check_test.py``, ``stream_checkpoint_test.py``, ``npy_writer_test.py``, ``quality_metrics_test.py``, and ``narrow_label_dtype_test.py`` check ``aweSOM.stream`` training and prediction, radius phases, parity against the committed ``82dee49`` fixture (strict when ``AWESOM_EXACT_FIXTURES=1`` is set), checkpoint and resume parity, ``NpyWriter`` and ``copy_npy_rows`` CRC integrity, ``float64`` quantization and topographic error paths, and ``narrow_label_dtype`` byte parity with ``v1.4.0`` label files.
``npy_parts_test.py`` checks sharded ``<stem>.parts/`` manifests, lazy ``ShardedNpyArray`` reads, ``open_npy``, ``verify_npy_parts``, ``stitch_npy``, output helpers, and the ``python -m aweSOM.npy_parts`` command line, while ``sce_loop_test.py`` and ``make_sce_clusters_test.py`` also cover SCE discovery and stacking over ``.parts`` inputs.
``stream_mpi_test.py``, ``label_mpi_test.py``, and ``node_local_rank_mpi_test.py`` test ``aweSOM.distributed`` and multi-rank ``train_batch_stream`` and ``predict_stream`` with both fake communicators and real ``mpirun`` subprocesses. The ``mpirun`` tests skip with a stated reason when ``mpi4py`` or ``mpirun`` is absent.
``gpu_glue_test.py``, ``gpu_device_retain_test.py``, ``gpu_pipeline_test.py``, ``label_mpi_gpu_test.py``, ``gpu_screen_test.py``, ``gpu_bucket_test.py``, and ``gpu_train_pipeline_test.py`` test ``cuda_screen`` plumbing, lazy CuPy imports, device retention, queued labelling, MPI device selection, CPU reference parity, exact bucketed search, and queued training on CPU using fake CuPy stand-ins (and ``stream_input_check_test.py`` covers queued-GPU input validation). ``gpu_screen_host_test.py`` and ``gpu_bucket_host_test.py`` compile the CUDA kernel sources on the host with ``clang++`` or ``g++`` and skip only when no C++ compiler is found (``gpu_bucket_host_test.py`` also skips on macOS GitHub Actions runners). ``gpu_test.py`` and the real-device cases in ``gpu_screen_test.py``, ``gpu_bucket_test.py``, and ``gpu_train_pipeline_test.py`` skip with a stated reason when CuPy or a CUDA device is absent.

Performance tests
-----------------

aweSOM includes many additional features compared to the original implementation of `POPSOM <https://github.com/njali2001/popsom>`_
and `ensemble learning <https://github.com/mkruuse/segmenting-turbulent-simulations-with-ensemble-learning>`_. Therefore, it is not
possible to directly compare the performance of aweSOM with these legacy packages. However, we can still make a rough comparison by 
mimicking the original implementation of ensemble learning and POPSOM in aweSOM, and then benchmarking their performance.

First install the dependencies for these legacy packages:

.. code-block:: bash

    pip install -r tests/performance/requirements.txt

Then run the performance tests inside the ``aweSOM/tests/performance/`` directory.

Benchmarking aweSOM against POPSOM
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

    python popsom_bench.py --N 10000 --F 4

where ``N`` is the number of points and ``F`` is the number of features. The script will train a POPSOM map and an aweSOM map
given the same mock dataset, and compare the training time of the two algorithms.

Additionally, high-level controls include: ``--nodes`` to specify the number of nodes in the lattice, which might be useful 
for isolated scaling tests; ``--procedure [training, mapping, both]`` to specify which part of the algorithm to benchmark; 
and ``--popsom`` or ``--awesom`` to specify one of the two algorithms to benchmark separately.

If you are running a long-duration test that requires dedicated node(s), you can refer to ``examples/slurm_scripts/submit_popsom_bench.cpu``
for an example SLURM script to run this benchmark.

For a personal computer, we recommend using a smaller number of points (:math:`N \sim 10^4`) and features (:math:`F < 5`)
for the test to complete in a reasonable amount of time. More extensive tests can be run on a high-performance computing
cluster. For example, one modern compute node with 40+ cores can perform this benchmark up to :math:`10^6` points and
:math:`\sim 20` features. POPSOM generally cannot handle more than :math:`10^6` points, since training time can exceeds 2
hours at these parameters and/or an out-of-memory error will be raised (even with 1 TB of memory per node).

The expected performance of aweSOM is a speedup of :math:`\sim 8-20 \times` compared to POPSOM, depending on the number of
points and features.

Benchmarking aweSOM against ensemble learning
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

    python sce_bench.py --N 100000 --R 20

where ``N`` is the number of points and ``R`` is the number of independent realizations. The script will generate mock cluster
IDs for the dataset and save them as ``npy`` files. Then it will perform the SCE analysis on the dataset using both the aweSOM
and legacy implementations, and compare the training time of the two algorithms.

Additionally, high-level controls include: ``--C`` to specify the number of clusters per realization; ``--legacy`` or 
``--awesom`` to specify one of the two algorithms to benchmark separately.

NOTE: If the test did not complete successfully, there will be a directory named ``som_out`` in the current working directory.
This should be cleaned up manually.

If you are running a long-duration test that requires dedicated node(s), you can refer to ``examples/slurm_scripts/submit_sce_bench.cpu``
and ``examples/slurm_scripts/submit_sce_bench.gpu`` for example SLURM scripts to run this benchmark.

NOTE: the numbers below were measured with the original mask-by-mask ensemble loop. Since v1.2.0 the loop builds
integer contingency tables with a Numba kernel. On 28 plasma label maps of :math:`128^3` cells on an M-series
laptop, the v1.1.3 loop took 338 to 345 s on the CPU; the v1.2.0 loop takes 5.0 s with float64 masks, 2.6 s with
float32 masks (the default) and 0.47 s without masks. The GPU is no longer required for the ensemble step.

In general, the Numpy version of aweSOM is around :math:`2 \times` faster than the legacy implementation. However, the GPU version of
aweSOM is slower than the legacy implementation due to the overhead for small datasets (:math:`N < 5\times10^4`). The GPU 
version of aweSOM is only faster for large datasets (:math:`N > 10^5`), and is exponentially faster as you scale up beyond
:math:`N \sim 10^6`.

We tested the performance of the SCE implementation on a single NVIDIA V-100 GPU with 32 GB of memory. At :math:`N = 10^6`
and :math:`R = 10`, aweSOM is faster than the legacy implementation by a factor of :math:`\sim 15`. At :math:`N = 10^7` and
:math:`R = 10`, aweSOM is faster by a factor of :math:`\sim 60`. In high-resolution simulations where 
:math:`L^3 \gtrsim 500, N = 10^8`, aweSOM is the only feasible option for performing the SCE analysis.


.. _pytest: https://docs.pytest.org/en/stable/

