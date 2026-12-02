# aweSOM - Accelerated Self-organizing Map (SOM) and Statistically Combined Ensemble (SCE)

[![status](https://joss.theoj.org/papers/b6995d7573124b56e82ec6b875f3b5d1/status.svg)](https://joss.theoj.org/papers/b6995d7573124b56e82ec6b875f3b5d1)

`aweSOM`, pronounced like the word "awesome" (`/ˈɔːsəm/`), combines a JIT-accelerated and parallelized implementation of SOM, integrating parts of [POPSOM](https://github.com/njali2001/popsom) and a contingency-table, optionally GPU-accelerated implementation of SCE using [ensemble learning](https://github.com/mkruuse/segmenting-turbulent-simulations-with-ensemble-learning). 
It is optimized for large datasets, up to $\sim 10^8$ points. 

aweSOM is developed specifically to identify intermittent structures (current sheets) in 3D plasma simulations ([Ha et al., 2024](https://arxiv.org/abs/2410.01878)).
However, it can also be used for a variety of clustering and classification tasks.

Authors: 

[Trung Ha](https://tvh0021.github.io) - University of Massachusetts-Amherst,
[Joonas Nättilä](https://natj.github.io) - University of Helsinki,
[Jordy Davelaar](https://jordydavelaar.com) - Princeton University.

Version: 1.12.0

## 1. Installation

1. Install aweSOM and required dependencies:

```bash
git clone https://github.com/tvh0021/aweSOM.git
cd aweSOM
pip install .
```

For multi-rank CPU streaming with MPI (on a system that already provides OpenMPI or MPICH), install the optional `[mpi]` extra:

```bash
pip install ".[mpi]"
```

For the optional `cuda_screen` CUDA GPU backend in a CUDA 12 environment, install the optional `[cuda]` extra:

```bash
pip install ".[cuda]"
```

`[cuda]` installs CuPy for the `cuda_screen` SOM backend. SCE on GPU still needs JAX with CUDA.

2. Install JAX with CUDA support separately:

```bash
pip install --upgrade "jax[cuda12_pip]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

If your system does not support CUDA, you can skip this step. SCE will automatically fall back to the CPU. However, the 
CPU-only version can be significantly slower for large datasets (see the [performance tests](https://awesom.readthedocs.io/en/latest/testing.html#performance-tests)).

**Experimental** 

Apple Silicon users can also use JAX with Metal support; follow the instructions in the 
[JAX documentation](https://developer.apple.com/metal/jax/) to install the Metal backend.

## 2. Testing

We use `pytest` for the test module. Dependency has already been included in the `requirements.txt` file, and should be installed automatically with aweSOM.

To run tests for all modules in the root directory of aweSOM:

```bash
python -m pytest
```

You can also run specific test modules by specifying the path to the test file:

```bash
python -m pytest tests/[module]_test.py
```

Or run a specific test function within a module:

```bash
python -m pytest tests/[module]_test.py::test_[function]
```

Two tests in `sce_test.py` import JAX with `pytest.importorskip("jax")`. Without JAX, pytest skips `test_jax_gpu_available` and `test_jax_cpu_available` and runs the other four tests. With JAX installed and no GPU, all six tests pass (`test_jax_gpu_available` loads a separate copy of `aweSOM.sce` under a mocked GPU backend). SCE itself runs on the CPU with NumPy when JAX or a GPU is missing. The `mpirun` tests in `stream_mpi_test.py`, `label_mpi_test.py`, and `node_local_rank_mpi_test.py` skip with a stated reason when `mpi4py` or `mpirun` is absent. The CPU and fake-CuPy tests in `gpu_glue_test.py`, `gpu_device_retain_test.py`, `gpu_pipeline_test.py`, `label_mpi_gpu_test.py`, `gpu_screen_test.py`, `gpu_bucket_test.py`, and `gpu_train_pipeline_test.py` run without a GPU, and `gpu_screen_host_test.py` and `gpu_bucket_host_test.py` compile the kernel sources on the host when `clang++` or `g++` is present. `gpu_test.py` and the real-device tests in `gpu_screen_test.py`, `gpu_bucket_test.py`, and `gpu_train_pipeline_test.py` skip with a stated reason when CuPy or a CUDA GPU is absent.

## 3. Basic Usage - SOM

Here are the basic steps to initialize a lattice and train the SOM to classify the Iris dataset.

The full Jupyter notebook can be found [here](examples/iris/iris.ipynb).

```python
import numpy as np
import matplotlib.pyplot as plt
from aweSOM import Lattice
```

First, load the dataset and normalize

```python
from sklearn.datasets import load_iris
iris = load_iris()

print("Shape of the data :", iris.data.shape)
print("Labeled classes :", iris.target_names)
print("Features in the set :", iris.feature_names)
```

```text
Shape of the data : (150, 4)
Labeled classes : ['setosa' 'versicolor' 'virginica']
Features in the set : ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
```

Normalize the data with a custom scaler

```python
import aweSOM.run_som as rs
iris_data_transformed = rs.manual_scaling(iris.data)
```
Initilize the lattice and train

```python
# Create an initial SOM instance
xdim, ydim = 40, 15
map = Lattice(xdim=xdim, ydim=ydim, alpha_0=0.5, train=100000)

# Train the SOM with some data in the shape of $N \times F$.
true_labels = iris.target
feature_names = iris.feature_names
map.train_lattice(iris_data_transformed, feature_names, true_labels)
```

The trained SOM is saved at  `map.lattice`

Since v1.5.0, training draws the initial lattice and the sample order from `map.seed` (42 by default; set it before `train_lattice`), so the same seed and data give the same lattice.

For large runs, `map.train_lattice(..., history=False)` skips the snapshots in `map.lattice_history` and `map.umat_history`; the final lattice and U-matrix are the same.

To visualize the SOM with U-matrix, which is saved at the end of training at `map.umat`

```python
# Compute the unique centroids
naive_centroids_matrix = map.compute_centroids() # return the centroid associated with each node
unique_centroids = map.get_unique_centroids(map.compute_centroids()) # return the indivual centroids

plot_centroids = {}
plot_centroids['position_x'] = [x+0.5 for x in unique_centroids['position_x']]
plot_centroids['position_y'] = [y+0.5 for y in unique_centroids['position_y']]

X,Y = np.meshgrid(np.arange(xdim)+0.5, np.arange(ydim)+0.5)

plt.figure(dpi=250)
plt.pcolormesh(map.umat.T, cmap='viridis')
plt.scatter(plot_centroids['position_x'],plot_centroids['position_y'], color='red', s=10)
plt.colorbar(fraction=0.02)
plt.contour(X, Y, map.umat.T, levels=np.linspace(np.min(map.umat),np.max(map.umat), 20), colors='black', alpha=0.5)
plt.gca().set_aspect("equal")
plt.title(rf'UMatrix for {xdim}x{ydim} SOM')
```
![U-matrix of a 40x15 SOM trained on Iris dataset](examples/iris/umat.png)

There are 15 centroids in this U-matrix -> there are 15 clusters. 
Now from the geometry of the U-matrix, we can see there are clearly at least two cluster (separated by the large band of high value nodes), and at most four clusters. 

Merge clusters using cost function

```python
merge_threshold = 0.2 # empirical tests reveal a threshold between 0.2 and 0.4 usually works best

# plot U-matrix with the connected components and ground truth labels (if the labels were supplied during map.train_lattice)
map.plot_heat(map.umat, merge=True, merge_cost=merge_threshold)
```

![U-matrix with labels](examples/iris/heat_labels.png)

Now, we project each data point onto the lattice and get back cluster-id

```python
final_clusters = map.assign_cluster_to_lattice(smoothing=None,merge_cost=merge_threshold)
som_labels = map.predict(iris_data_transformed)
```

`map.predict(data)` returns the int32 cluster id of each point in one call, for the training data or for new data in the same scaled space.
If the lattice has no cluster assignment yet, it calls `assign_cluster_to_lattice` first.
`aweSOM.predict(weights, node_cluster, data)` does the same from a weight array and one cluster id per node.
The older route, `map_data_to_lattice` followed by `assign_cluster_to_data`, gives the same labels but is deprecated since v1.5.0 and will be removed in a future release.

`Lattice.best_match` takes a `backend` keyword, and `Lattice.predict` takes one with the same default.
**Since v1.4.0 the default is `backend="screen"`**: a float32 scan of all nodes whose winner is checked in float64, with distances accumulated in float64.
`backend="numba"` runs the plain float64 scan and returns the same nodes.
`backend="legacy"` and `full=True` run the kernel of v1.3.0 and earlier.
For finite float64 data the default returns the same nodes as that kernel.
With a float32 lattice and float32 data, a point whose two nearest nodes are tied within float32 rounding can get the other node, and the default never selects a node with non-finite weights.

Finally, we compare the aweSOM result to the ground truth

```python
fig, axs = plt.subplots(1, 2, figsize=(20, 10))
scatter_ground = axs[0].scatter(iris.data[:,1], iris.data[:,2], c=iris.target, cmap='viridis')
axs[0].set_xlabel('Sepal Width')
axs[0].set_ylabel('Petal Length')
axs[0].legend(scatter_ground.legend_elements()[0], iris.target_names, loc="upper right", title="Classes")
scatter_som = axs[1].scatter(iris.data[:,1], iris.data[:,2], c=som_labels, cmap='viridis')
axs[1].set_xlabel('Sepal Width')
axs[1].set_ylabel('Petal Length')
axs[1].legend(scatter_som.legend_elements()[0], np.unique(som_labels), loc="upper right", title="aweSOM")
plt.show()
```

![Scatter plot comparing ground truth with aweSOM clusters](examples/iris/scatter_res.png)

Clearly, the mapping is: {'setosa' : 2, 'versicolor' : 1, 'virginica' : 0} 

```python
# Assign cluster number to class label; change manually
label_map = {'setosa' : 2, 'versicolor' : 1, 'virginica' : 0}
correct_label = 0

for i in range(len(som_labels)):
    if int(som_labels[i]) == label_map[iris.target_names[iris.target[i]]]:
        correct_label += 1

print("Number of correct predictions: ", correct_label)
print("Accuracy = ", correct_label/len(som_labels) * 100, "%")

# Precision and Recall by class
precision = np.zeros(3)
recall = np.zeros(3)

for i in range(3):
    tp = 0
    fp = 0
    fn = 0
    for j in range(len(som_labels)):
        if int(som_labels[j]) == label_map[iris.target_names[i]]:
            if iris.target[j] == i:
                tp += 1
            else:
                fp += 1
        else:
            if iris.target[j] == i:
                fn += 1
    precision[i] = tp/(tp+fp)
    recall[i] = tp/(tp+fn)

print("Precision: ", [float(np.round(precision[i],4))*100 for i in range(3)], "%")
print("Recall: ", [float(np.round(recall[i],4))*100 for i in range(3)], "%")
```

```text
Number of correct predictions:  141
Accuracy =  94.0 %
Precision:  [100.0, 90.2, 91.84] %
Recall:  [100.0, 92.0, 90.0] %
```

Is the performance of the aweSOM model.

### Saving a trained map and labeling new data

`SOMModel` and `Scaler` save the trained `map` and its feature scaling to a
file, so later runs can label raw data without `pickle`.

```python
from aweSOM import SOMModel, Scaler

# Fit on the raw training features; kind="manual" matches rs.manual_scaling
scaler = Scaler.fit(iris.data, kind="manual")

# from_lattice reads map.features_names, which cannot contain spaces or commas
map.features_names = [name.replace(" ", "_") for name in feature_names]
# map already has clusters, so merge_cost is only recorded in the metadata
model = SOMModel.from_lattice(map, scaler=scaler, merge_cost=merge_threshold)

# Save to HDF5 or plain text
model.save("iris_model.h5")
model.save_text("iris_model.txt")

# Load either file and label raw, unscaled points
loaded = SOMModel.load("iris_model.h5")
loaded_text = SOMModel.load("iris_model.txt")

raw_new_data = iris.data[:5]
new_labels = loaded.predict(raw_new_data)
new_labels, bmu_distances = loaded.predict(raw_new_data, return_distance=True)
```

`predict` scales raw input with the stored `Scaler` and forwards `backend` to
`aweSOM.inference.predict`. With `return_distance=True`, it also returns the
Euclidean distance to the best-matching node in the scaled space. `backend` is
`"screen"` (default), `"patch"`, `"numba"`, or `"cuda_screen"`. Files
record `format_version` 1. Every later 1.x release loads them, and `load` refuses
a file with a newer version. The text file can be read without HDF5, for example
from other languages.

`Scaler` works in float64. If you trained the lattice on float32 data scaled by
`rs.manual_scaling`, keep the training mean and two standard deviations in
float32, scale new data with them, and build the model with
`Scaler.identity(n_features)`. The saved file then holds no scaling, so scale every
input this way before `predict`, never with the new data's own mean and
standard deviation.

### Choosing a target cluster count

Call `map.assign_cluster_to_lattice(target_clusters=4)` to merge centroids along the greedy U-matrix path until at most four clusters remain. The `target_clusters` setting is an upper bound, because equal merge costs or the default `0.05` `merge_cost_floor` can yield fewer clusters. Target mode requires a `float64` U-matrix and records `map.merge_cost_used` and `map.n_clusters`, so later runs can replay that threshold. Treat the chosen count as a convenience setting for inspection rather than a physical result.

### Inference backends

`aweSOM.inference` provides three CPU best-matching-unit backends and an optional CUDA GPU backend that return bitwise-identical `int32` labels and `float64` distances:

- `"screen"` is the default in `SOMModel.predict`, `aweSOM.predict`, `Lattice.predict`, and `Lattice.best_match`. It scans all nodes in `float32` tiles, checks the winner against the `float32` rounding bound in `float64`, and falls back to the ascending `float64` scan on uncertified rows. Since `v1.9.0`, `"screen"` also checks that the `float32` runner-up squared distance is finite before certifying, so large finite `float64` inputs whose runner-up overflows `float32` fall back to `float64`.
- `"patch"`, added in `v1.9.0`, groups the `(xdim, ydim)` lattice into rectangular patches with `float64` bounding balls and skips patches whose triangle-inequality lower bound exceeds the current best `float64` distance. Call `model.predict(raw_data, backend="patch")` on a `SOMModel`, or `aweSOM.predict(weights, clusters.ravel(order="F"), scaled_data, backend="patch", lattice_shape=(xdim, ydim))` on scaled arrays; `Lattice.predict` and `Lattice.best_match` stay CPU-only and accept neither `"patch"` nor `"cuda_screen"`.
- `"numba"` runs the exhaustive ascending `float64` scan over every node in parallel Numba threads.
- `"cuda_screen"`, added in `v1.12.0`, runs a `float32` CuPy scan on a CUDA 12 GPU, checks each winner in `float64`, and falls back to a full `float64` device scan on ambiguous rows (requires the optional `[cuda]` extra; see `docs/source/gpu.rst`).

Keep `"screen"` on small trained maps such as `29x20` with `580` nodes, where a full `float32` tile scan runs about `2.1x` faster than patch bookkeeping. On medium trained maps such as `51x36` with `1,836` nodes or the `64x37` plasma map with `2,368` nodes, `"patch"` and `"screen"` stay within `1.3x` to `1.5x` of each other. Switch to `"patch"` on large smooth trained maps such as `91x64` with `5,824` nodes or `100x100` with `10,000` nodes, where `"patch"` runs `2.8x` faster than `"screen"` and `5.7x` faster than `"numba"` on `100x100` by skipping most patches in exact `float64` arithmetic. Avoid `"patch"` on untrained random weights, where overlapping bounding balls prevent pruning and make `"patch"` `7x` to `8x` slower than `"screen"` while still returning exact results. Across all four backends, exact ties pick the lowest node index, `NaN` candidate distances never win, non-finite or `> 1e15` weights use the full `float64` scan, and query rows with no finite distance return node `0` and distance `inf`.

### CPU streaming for large datasets

`aweSOM.stream` trains and labels maps chunk by chunk on the CPU for datasets that do not fit in memory. Batch training is a separate algorithm and does not replace the online `Lattice.train_lattice` trainer.

- `train_batch_stream(data_source, xdim, ydim, epochs=60, ...)` reads row-sliceable 2D arrays (`ndarray`, `numpy.memmap`, `h5py.Dataset`, or `NpyReader`) or zero-argument chunk callables. Library defaults are `epochs=60` with radius phases `(20, 10, 30)` from `radius_phases` and `radius_schedule`, `r_min=8` (clamped to `min(r_min, r_max)`), `bmu="auto"` (probing up to 16,384 rows of the first chunk per pass), and `final_pass="full"`. All options after `epochs` are keyword-only, and `phases=(P, T, M)` overrides the phase lengths. Pass `checkpoint="run.npz"` and `resume=True` to write `aweSOM.stream.checkpoint/1` files after each epoch and resume bit for bit in a single process (`read_checkpoint` inspects them).
- `predict_stream(weights, node_cluster, data_source, ...)` labels streamed sources using `"screen"` (default), `"patch"` (with `lattice_shape=(xdim, ydim)`), `"numba"`, or `"cuda_screen"` (with optional `device`). For callable sources, pass `n_samples` and set `fn.n_feat` (or `fn.n_features`) on the callable to skip the counting pass (`n_features` is a `train_batch_stream`-only keyword). When `out=None`, it allocates an in-memory array in the smallest of `uint8`, `uint16`, and `int32` that holds every entry of `node_cluster` via `aweSOM.inference.narrow_label_dtype`. Pass `out_node` and `out_distance` to record BMU node indices and `float64` Euclidean distances alongside cluster labels, and use `NpyWriter`, `npy_crc32`, and `copy_npy_rows` for direct `.npy` writes with CRC-32 checks.
- Exact `float64` quantization error and topographic error functions (`quantization_error`, `topographic_error`, `quantization_error_fast`, and `topographic_error_fast`) live in `aweSOM._batch_core`. See `docs/source/streaming.rst` for full examples and the source protocol.

### Distributed MPI streaming and sharded `.parts` outputs

Install the `[mpi]` extra (`pip install ".[mpi]"`) to run `train_batch_stream` and `predict_stream` across multiple MPI ranks with `mpirun -n <ranks> python -m mpi4py ...`. Importing `aweSOM`, `aweSOM.stream`, `aweSOM.distributed`, or `aweSOM.npy_parts` never imports `mpi4py`; `aweSOM.distributed.get_comm` imports it lazily when called.

- `aweSOM.distributed` exports `get_comm`, `Reducer`, `row_range`, `node_local_rank`, and `gpu_device`. Pass `comm=get_comm()` to `train_batch_stream` to distribute chunks round-robin across ranks and exchange `float64` accumulators with rank-ordered `Allgather` so every rank holds bitwise-identical weights. Runs with a fixed rank count (including checkpoint and resume, where rank 0 writes the checkpoint and broadcasts stop or error outcomes) are bitwise reproducible. Across different rank counts, the `float64` sums are added in a different order, so trained weights differ in the last bits (release tests on 40,000 rows and a 24x17 map measured a maximum relative weight difference of `1.3e-13` with identical labels across 1, 2, and 4 ranks).
- Pass `comm` to `predict_stream` so each rank labels its contiguous slice `row_range(n_samples, rank, size)` with no collectives during CPU labelling (passing `backend="cuda_screen"` with `comm` and `device=None` calls `gpu_device(comm)` collectively). Outputs (`out`, `out_node`, `out_distance`) may hold either all rows or only the calling rank's `stop - start` rows.
- On shared network filesystems, keep one writer per file by writing each rank's slice to `part-RRRR.npy` inside `<stem>.parts/` (`awesom-npy-parts` format version 1) and publishing `manifest.json` last via `write_npy_manifest`. `aweSOM.npy_parts` provides `open_npy`, `ShardedNpyArray`, `stitch_npy`, `verify_npy_parts`, `write_npy_manifest`, `part_filename`, and `parts_dir_for` (with `ShardedNpyArray`, `open_npy`, and `stitch_npy` also re-exported from `aweSOM` and `aweSOM.stream`), plus a CLI (`python -m aweSOM.npy_parts verify` and `stitch`). `aweSOM.sce` and `aweSOM.make_sce_clusters` discover and read both plain `.npy` files and `<stem>.parts/` directories transparently (preferring `.npy` when both exist for the same stem). See `docs/source/distributed.rst` for the full guide and launch notes (including the `HFI_NO_CPUAFFINITY=1` site workaround for `libpsm2` clusters).

### CUDA GPU backend (`cuda_screen`)

Install the optional `[cuda]` extra (`pip install ".[cuda]"`, which pulls `cupy-cuda12x`) in a CUDA 12 environment to run exact best-matching-unit search on NVIDIA GPUs. Importing `aweSOM`, `aweSOM.inference`, `aweSOM.stream`, or `aweSOM.distributed` never imports CuPy; `aweSOM.stream.cuda_available()` probes CUDA availability on demand and returns `False` when CuPy or a GPU is absent.

- Enable the backend explicitly with `backend="cuda_screen"` on `aweSOM.inference.predict`, `SOMModel.predict`, `aweSOM.stream.predict_stream`, and `aweSOM.stream.BMUSearcher`, or `bmu="cuda_screen"` on `aweSOM.stream.train_batch_stream`. `bmu="auto"` remains CPU-only, and `Lattice.predict` and `Lattice.best_match` stay CPU-only.
- Each process or MPI rank uses one CUDA device. Select a device with `CUDA_VISIBLE_DEVICES`, a scheduler flag such as `--gpus-per-task=1`, or `device=aweSOM.distributed.gpu_device(comm)` on `predict_stream` and `BMUSearcher`. Passing `comm` to `predict_stream(..., backend="cuda_screen")` with `device=None` calls `gpu_device(comm)` automatically (collective across `comm`). `train_batch_stream` takes no `device` keyword and runs on each rank's active CUDA device.
- On GPUs with compute capability 7.0 or higher, large lattices use a faster exact bucketed device search automatically, while smaller or unsupported lattices use the dense exact device search. Both paths return bitwise-identical labels and distances matching CPU `"numba"`. `predict_stream` and `train_batch_stream` overlap host transfers and GPU search and drain all device work cleanly on completion or error. See `docs/source/gpu.rst` for full usage details.

## 4. Basic Usage - SCE

If a dataset is complex, a single SOM result might not be sufficiently stable.
Instead, we can generate multiple SOM realizations with slightly different initial parameters, then stack the results into a set of statistically significant clusters.

Let's use the same Iris dataset:

```python
from aweSOM.run_som import save_cluster_labels
# set a parameter space to scan
parameters = {"xdim": [38, 40, 42], "ydim": [14, 16], "alpha_0": [0.1, 0.5], "train": [10000, 50000, 100000]}
merge_threshold = 0.2

for xdim in parameters["xdim"]:
    for ydim in parameters["ydim"]:
        for alpha_0 in parameters["alpha_0"]:
            for train in parameters["train"]:
                print(f'constructing aweSOM lattice for xdim={xdim}, ydim={ydim}, alpha={alpha_0}, train={train}...', flush=True)
                map = Lattice(xdim, ydim, alpha_0, train, )
                map.train_lattice(iris_data_transformed, feature_names, true_labels)
                map.assign_cluster_to_lattice(smoothing=None, merge_cost=merge_threshold)
                som_labels = map.predict(iris_data_transformed)
                save_cluster_labels(som_labels, xdim, ydim, alpha_0, train, name_of_dataset='iris')
```

Since v1.4.0, `save_cluster_labels` writes the label files as uint8 when the largest cluster id is below 256 and as uint16 when it is below 65536; the ids are unchanged.

This saves 36 realizations to the current working directory, so start the Python session in a fresh scratch directory rather than inside the repository. (The repository ships the same outputs in `examples/iris/som_results/`; to use those instead, run the rest of this section from `examples/iris/` and skip the next two shell steps.)

In the terminal, from that same scratch directory:

```bash
mkdir -p som_results
mv labels* som_results/
```

Then run SCE in a subshell, so that the Python session keeps its working directory:
```bash
(cd som_results && python3 [path_to_aweSOM]/aweSOM/src/aweSOM/sce.py --subfolder SCE --dims 150)
```

This will create (or append to) the `multimap_mappings.txt` file inside `som_results/SCE/` with the $G_{\rm sum}$ for each cluster. It also save the mask for each cluster $C$ as a `.npy` file.  

In its simplest form, the SCE stacking can be performed point-by-point: $V_{\rm SCE, i} = \Sigma_C M_i \cdot G_{\rm sum, C}$

Get the list of $G_{\rm sum}$ values, sorted in descending order

```python
file_path = 'som_results/SCE/'
file_name = 'multimap_mappings.txt'

from aweSOM.make_sce_clusters import get_gsum_values, plot_gsum_values

ranked_gsum_list, map_list = get_gsum_values(file_path+file_name)
```

Add these values together

```python
sce_sum = np.zeros((len(iris_data_transformed)))
for i in range(len(ranked_gsum_list)):
    current_cluster_mask = np.load(f"{file_path}/mask-{map_list[i][2]}-id{map_list[i][1]}.npy")
    sce_sum += current_cluster_mask
```

Visualize the result

```python
fig, axs = plt.subplots(1, 2, figsize=(20, 10))
scatter_ground = axs[0].scatter(iris.data[:,1], iris.data[:,2], c=iris.target, cmap='viridis')
axs[0].set_xlabel('Sepal Width')
axs[0].set_ylabel('Petal Length')
axs[0].legend(scatter_ground.legend_elements()[0], iris.target_names, loc="upper right", title="Classes")
scatter_sce = axs[1].scatter(iris.data[:,1], iris.data[:,2], c=sce_sum, cmap='viridis')
axs[1].set_xlabel('Sepal Width')
axs[1].set_ylabel('Petal Length')
plt.colorbar(scatter_sce, ax=axs[1])
plt.show()
```

![Comparison between ground truth and SCE Gsum gradient](examples/iris/sce_gradient.png)

Set a cutoff in $\Sigma G_{\rm sum}$ to obtain three clusters

```python
signal_cutoff = [8000, 15000]

sce_clusters = np.zeros((len(iris_data_transformed)), dtype=int)
for i in range(len(sce_sum)):
    if sce_sum[i] < signal_cutoff[0]:
        sce_clusters[i] = 0
    elif sce_sum[i] < signal_cutoff[1]:
        sce_clusters[i] = 1
    else:
        sce_clusters[i] = 2
```

The resulting SCE quality is (using the same code as in 2.):

```text
Number of correct predictions:  142
Accuracy =  94.66666666666667 %
Precision:  [100.0, 92.0, 92.0] %
Recall:  [100.0, 92.0, 92.0] %
```

Because of the simplicity of the Iris dataset, not much improvement is made with SCE, but the result is nevertheless consistent with the single SOM result.

## 5. Advanced Usage - Plasma Simulation

The Jupyter Notebook for the fiducial realization of SOM lattice is located [here](examples/plasma-turbulence/plasma.ipynb).

`examples/plasma-turbulence/combine_clumps.py` splits a 2D or 3D label array into connected clumps of equal value.
`label_clumps` returns one clump id per cell and the number of clumps, in the order of the clump list from the slower `get_clumps`.
With `periodic=True` it also joins clumps across opposite faces, which `get_clumps` does not.
`merge_double_sheets` takes three dicts of clumps (double, positive and negative sheets, each mapping a key to its cells), merges each double sheet that touches both a positive and a negative clump with the clumps it touches, and deletes the merged clumps from the positive and negative dicts.
By default (`fast=True`) it runs the array version `merge_double_sheets_fast`, and `fast=False` runs the original loop; both return the same result.
The script imports `tqdm`, which aweSOM does not install:

```bash
pip install -r examples/plasma-turbulence/requirements.txt
```

```python
import sys
sys.path.insert(0, "examples/plasma-turbulence")
from combine_clumps import generate_neighbors, label_clumps

clump_ids, n_clumps = label_clumps(cluster_map, generate_neighbors(26))  # cluster_map: 3D integer array
```

## 6. License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 7. Contributing

Anyone is welcome to contribute! Please fork the repository and create pull requests with proposed changes.

## 8. Contact

Additional inquiries/questions about aweSOM should be directed to my email: [thccrg@rit.edu](mailto:thccrg@rit.edu)
