CUDA GPU backend
================

``cuda_screen`` is an optional exact CUDA backend for best-matching-unit search, streaming inference, and batch SOM training. CPU ``bmu="auto"`` still selects only between the CPU ``"screen"`` and ``"patch"`` backends, so callers request CUDA explicitly with ``backend="cuda_screen"`` or ``bmu="cuda_screen"``.

Installation and lazy loading
-----------------------------

Install the optional ``[cuda]`` extra in a CUDA 12 environment with a matching NVIDIA driver:

.. code-block:: bash

    pip install ".[cuda]"

``[cuda]`` installs ``cupy-cuda12x`` for the ``cuda_screen`` SOM backend. SCE on GPU still needs JAX with CUDA (see :doc:`installation`).

Importing :mod:`aweSOM`, :mod:`aweSOM.inference`, :mod:`aweSOM.stream`, or :mod:`aweSOM.distributed` never imports CuPy. Call :func:`aweSOM.stream.cuda_available` to check GPU availability at runtime. It imports CuPy on demand and returns ``True`` when at least one CUDA device is visible, or ``False`` when CuPy or a CUDA device is absent.

Explicit backend selection
--------------------------

Enable ``cuda_screen`` explicitly on the functions that support it:

- :func:`aweSOM.inference.predict`: pass ``backend="cuda_screen"`` for scaled 2D arrays.
- :meth:`aweSOM.model.SOMModel.predict`: forwards ``backend`` to :func:`aweSOM.inference.predict`, so ``model.predict(raw_data, backend="cuda_screen")`` scales raw inputs on the CPU and searches on the GPU.
- :func:`aweSOM.stream.predict_stream` and :class:`aweSOM.stream.BMUSearcher`: pass ``backend="cuda_screen"`` with an optional ``device`` index.
- :func:`aweSOM.stream.train_batch_stream`: pass ``bmu="cuda_screen"``. Per-node ``float64`` accumulation and neighbourhood updates still run on the CPU in Numba. ``bmu="auto"`` stays CPU-only.
- :meth:`aweSOM.som.Lattice.predict` and :meth:`aweSOM.som.Lattice.best_match` stay CPU-only. They accept neither ``"patch"`` nor ``"cuda_screen"``. Build a :class:`aweSOM.model.SOMModel` or call :func:`aweSOM.inference.predict` or :func:`aweSOM.stream.predict_stream` to label a trained lattice on a GPU.

One device per process and MPI
------------------------------

Each process or MPI rank uses one CUDA device. Bind one GPU per process through ``CUDA_VISIBLE_DEVICES``, a scheduler flag such as ``--gpus-per-task=1``, or the ``device`` keyword argument:

- :func:`aweSOM.distributed.gpu_device` maps the calling process's :func:`aweSOM.distributed.node_local_rank` modulo the visible CUDA device count. Like :func:`aweSOM.distributed.node_local_rank`, it uses a collective shared-memory communicator split across ``comm``.
- :class:`aweSOM.stream.BMUSearcher` and :func:`aweSOM.stream.predict_stream` accept ``device`` (default ``None``, which uses the active CUDA device in single-process runs).
- When ``comm`` is passed to :func:`aweSOM.stream.predict_stream` with ``backend="cuda_screen"`` and ``device=None``, it calls :func:`aweSOM.distributed.gpu_device` automatically. That device lookup makes the call collective across ``comm``. Pass an explicit ``device`` index if you call ``predict_stream`` on a subset of ranks, or pass ``device=aweSOM.distributed.gpu_device(comm)`` when ranks label local data without passing ``comm``.
- :func:`aweSOM.stream.train_batch_stream` takes no ``device`` argument. It runs BMU search on each rank's current CUDA device. Select the active CUDA device or set ``CUDA_VISIBLE_DEVICES`` per rank before calling ``train_batch_stream(..., bmu="cuda_screen")``.

Execution and stream cleanup
----------------------------

- :class:`aweSOM.stream.BMUSearcher` calls with ``backend="cuda_screen"`` run synchronously and leave no pending device work when they return, including after an error.
- :func:`aweSOM.stream.predict_stream` with ``backend="cuda_screen"`` overlaps host copies, GPU search, and host writes across CUDA streams. It drains all queued work before returning. If an abort or error occurs, it synchronizes all streams and discards unwritten results.
- :func:`aweSOM.stream.train_batch_stream` with ``bmu="cuda_screen"`` overlaps host staging and GPU search using pinned host chunk buffers (adding three pinned buffers of chunk rows to host memory) and drains all device work on completion or error. ``info["fallbacks"]`` is always ``0`` for ``"cuda_screen"`` because the device kernel keeps no fallback counter.

Exactness and automatic search selection
----------------------------------------

``cuda_screen`` scans nodes in ``float32`` on the device, checks each winner against the ``float32`` rounding bound in ``float64``, and runs a full ``float64`` scan on the device for ambiguous rows, exact ties, non-finite inputs, overflow cases, or unsafe weights.

On CUDA GPUs with compute capability 7.0 or higher, large lattices automatically use a faster exact bucketed search on the device. Smaller lattices or lattices outside the bucketed engine's constraints use the dense exact device search. Both paths return the same ``int32`` node indices and ``float64`` distances as :func:`aweSOM.inference.best_match_nodes`.

Same-rank ``train_batch_stream(..., bmu="cuda_screen")`` and ``predict_stream(..., backend="cuda_screen")`` match CPU ``"numba"`` bit for bit on both the dense and bucketed paths. Across different MPI rank counts, ``float64`` reduction order differs in the last bits, matching CPU MPI training (see :doc:`distributed`).

Hardware scope
--------------

``cuda_screen`` was validated on two NVIDIA GB200 nodes (Grace ``aarch64`` host, compute capability 10.0, CUDA 12 runtime through ``cupy-cuda12x``, four GPUs per node). On one GPU, trained weights, node indices, and distances match CPU ``"numba"`` bit for bit on both the dense and bucketed paths. Two-rank training, one GPU per rank, gives the same weights bit for bit on one node or across two nodes, repeats bit for bit, and resumes from a checkpoint bit for bit. Two-rank ``predict_stream`` writes the same labels and nodes as one rank. The bucketed search switches on for any GPU with compute capability 7.0 or higher; other NVIDIA GPUs and host architectures have not been validated.

``cuda_screen`` supports 1 to 32 features.

Example
-------

.. code-block:: python

    import numpy as np
    from aweSOM import Lattice
    from aweSOM.distributed import get_comm
    from aweSOM.stream import cuda_available, predict_stream, train_batch_stream

    rng = np.random.default_rng(42)
    data = rng.normal(size=(4_000, 4)).astype(np.float32)

    if cuda_available():
        comm = get_comm()
        weights, info = train_batch_stream(
            data,
            xdim=12,
            ydim=8,
            epochs=5,
            phases=(2, 1, 2),
            chunk=512,
            r_min=2,
            seed=42,
            bmu="cuda_screen",
            comm=comm,
        )

        lat = Lattice(xdim=12, ydim=8)
        lat.lattice = weights
        lat.umat = lat.compute_umat()
        node_cluster = lat.assign_cluster_to_lattice(target_clusters=4).ravel(order="F")

        # When comm is not None and device is None, predict_stream calls
        # aweSOM.distributed.gpu_device(comm) automatically.
        labels, stats = predict_stream(
            weights,
            node_cluster,
            data,
            chunk=512,
            backend="cuda_screen",
            comm=comm,
        )
