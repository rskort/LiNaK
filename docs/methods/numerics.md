# Precision, storage, execution, and caches

## Numerical precision

Scientific geometry, normalization, classification, reductions, and fitting
use float64 where required by the implementation. Stored bulk coordinates,
profiles, cube grids, and atom-resolved matrices generally use float32 under
the `mixed-v1` policy. Cells, origins, surface geometry, accumulated moments,
resampling statistics, and potential values retain float64 as specified by
dataset policy.

For a normal floating number rounded to nearest, the relative rounding scale
is of order $2^{-24}$ for float32 and $2^{-53}$ for float64. Absolute resolution
therefore grows with magnitude. These are representation scales, not guaranteed
error bounds on a whole trajectory analysis. Subtracting nearly equal large
coordinates, threshold classification, and long reductions can amplify errors.
Upcasting a stored float32 value does not recover discarded digits.

## Compression and chunking

HDF5 compression profiles are `fast`, `balanced`, and `none`. Compression itself
is lossless with respect to the stored values; the prior dtype conversion can
be lossy. Disabling compression does not disable `mixed-v1` rounding.
`fast` uses LZF with shuffle; `balanced` uses gzip level 4; `none` disables
dataset compression. The default is `fast`.
Arrays use approximately 1 MiB chunks with a bounded leading frame dimension.
Chunking changes access patterns and memory use, not the estimator.

Writers stage and close output before atomic replacement where supported by
the writing layer. Metadata records precision/compression policies and source
provenance. Keep raw inputs when precision-sensitive reanalysis is required.
See the [HDF5 reference](../hdf5-data-model.md).

## Cost and memory

Dense pair evaluation has arithmetic work of order $TN_A N_B$. A float64
distance matrix alone needs approximately $8N_A N_B$ bytes, before vectors,
masks, histograms, and worker copies. Cutoff neighbor searches can reduce work
for sparse neighborhoods; dense solids still have substantial neighbor counts.

Molecular selectors add topology and COM construction. Automatic pair
enumeration can create many curves. Conversion removes repeated text parsing,
but it cannot remove the numerical work needed to measure each selected frame.

The shared execution policy chooses bounded batches, worker counts, threads or
processes, and memory limits. Workers share or duplicate data differently.
Increasing parallelism can increase peak memory; it does not change how many
physical observations exist. A memory budget is a scheduling constraint rather
than a universal process-memory guarantee.

`read_trajectory` returns a complete list. Chunked readers and specific conversion
paths can stream; some analyses require multiple passes or a complete sequence
for bounds, topology, surfaces, or statistics. A function accepting a trajectory
must not automatically be assumed to run in constant memory.

For supported density, position, and coordination CLI paths,
`--trajectory-execution eager` is the default: read once and reuse frames.
Explicit `stream` limits input materialization but can reread each analysis
pass. Explicit `auto` selects streaming at the configured materialization
threshold, default `--stream-threshold-mib 256`. The default
`--chunk-target-mib 64` controls input chunks and file-backed output thresholds.
Raw text sources can be spooled into managed temporary stores; retain the
original input and use the command's temporary-directory controls if needed.

GUI preview and geometry caches share a byte-aware budget, default 512 MiB,
configurable through `LINAK_CACHE_BUDGET_MIB` or Studio's Advanced controls.
Clearing a preview cache releases cached representations rather than deleting
analysis files. Effective thread/memory choices are exposed in DEBUG logging;
see the execution policy below.

```{toctree}
:maxdepth: 1

../compute-parallelism
```

## Caches preserve definitions

Topology caching retains validated frame memberships, not stale molecular
coordinates. Surface caches retain geometry/reference settings and frame
diagnostics. Geometry caches reuse identical complete inputs such as cell,
origin, edges, and shift. Saved plot profiles contain presentation state, not
new scientific observations.

Cache invalidation must follow the actual dependency: a different cell,
coordinate fingerprint, cutoff, surface setting, or schema can require a
rebuild. Reusing an old derived center or one classifier result for a reactive
trajectory would change the science and is not the intended cache policy.

Studio loads view-required datasets when possible. Preview cancellation and
request replacement discard obsolete work/results. Image and data exports
retain the supported full numerical representation; preview responsiveness
must not be interpreted as a different scientific resolution.

## Reproducibility limits

Parallel floating reductions can differ at roundoff scale because addition is
not associative: $(a+b)+c$ need not equal $a+(b+c)$. Scientific comparisons
should use justified tolerances. Retain the package/dependency versions,
source revision, coordinates, precision policy, exact selection, and effective
settings. A random seed reproduces a resampling procedure, not independent
physical trajectories.

Development and documentation caches belong under repository `.tmp/` and can
be removed when commands are stopped. Analysis files, source trajectories,
CP2K backups, and user preferences are persistent data. See
[development](../development.md) for controlled builds and cleanup.

Implementation: [storage policy](../../src/linak/storage/policies.py),
[trajectory execution](../../src/linak/trajectory/execution.py),
[parallel scheduling](../../src/linak/parallel.py), and
[resource policy](../../src/linak/runtime_resources.py).
