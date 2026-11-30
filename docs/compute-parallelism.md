# Automatic compute parallelism

LiNaK selects workers automatically for supported computation stages. Normal
commands require no threading setup:

```bash
linak compute density run.traj.h5
linak compute orientation run.traj.h5
```

On a cluster, request the desired allocation as usual. LiNaK considers Slurm
CPUs per task, process affinity and cgroup CPU quotas. An allocation is an upper
bound; each stage uses only the workers its workload and memory budget support.
Python analysis calls also use automatic selection when `threads` is omitted
or `None`.

## Optional controls

Every compute command accepts `--threads N` and `--memory-budget-mib N`:

```bash
linak compute density run.traj.h5 --threads 1
linak compute coordination run.traj.h5 --species O H --cutoff 1.3 --threads 8 --memory-budget-mib 2048
```

`--threads 1` disables outer parallelism. Larger values override automatic
stage caps while remaining bounded by available CPUs, memory, task count and
stages that require serial execution. Python APIs accept `threads` and
`memory_budget_mib` for the same purpose. `LINAK_MEMORY_BUDGET_MIB` supplies a
working-memory budget when no explicit budget is given. RDF also supports
`LINAK_RDF_THREADS`; an explicit RDF `threads` argument takes precedence.

Use `--dry-run` to inspect resources and planned work. Normal logs show progress
and results; `--log-level DEBUG` exposes worker selection and execution details.

## Execution behavior

| Calculation | Automatically parallel work |
| --- | --- |
| Density | Frame selection, distance and histogram preparation, sparse-grid row preparation. |
| Orientation | Water geometry and angle preparation, spatial-bin preparation. |
| Coordination | Entity preparation and distance calculations with memory-bounded tiles. |
| RDF | Molecular frame batches and orthorhombic distance kernels use threads; the general backend uses processes where appropriate. |
| Potential | Independent source-file preparation; reference selection and final evaluation stay coordinated. |
| Position | Large nearest-substrate queries; coordinate copies and temporal tracking stay serial. |
| Temperature | Batched velocity calculations; existing temperature tables are loaded directly. |
| Shared surface geometry | Independent layered-surface fits after shared reference preparation. |

Automatic ceilings are four workers for frame preparation, RDF and potential
files, and eight for coordination distance kernels and large nearest-substrate
queries. Small workloads use fewer workers, often one. These limits balance
parallel work against scheduling, memory traffic and ordered accumulation.
They do not guarantee a speedup for every trajectory.

Trajectory reads and output writes remain coordinated. Tasks are submitted in
bounded batches, nested worker pools are suppressed, and results are consumed
in their original order. Global topology, surface-reference decisions and
temporal reconciliation retain their scientific definitions. Nearest-surface
frame work stays coordinated where its provider owns a mutable search cache.

Native BLAS/OpenMP pools are limited to one thread during managed computation
to avoid multiplying native threads by outer workers. CLI startup preserves
explicit backend environment values and supplies defaults for missing values;
the computation scope restores native limits afterward. `OMP_NUM_THREADS` does
not select LiNaK's outer workers. The expert `LINAK_DISABLE_THREAD_CAP` opt-out
remains available for deliberately managed native threading.

Implementation: [execution policies](../src/linak/parallel.py) and
[resource detection](../src/linak/runtime_resources.py).
