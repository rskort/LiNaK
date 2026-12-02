# Input preparation and file utilities

## Input families

| Source | Typical use | Information to verify |
| --- | --- | --- |
| ASE-supported trajectories, XYZ, LAMMPS dump | Atomic coordinates | Element identities, stable ordering, cell, PBC, and timing |
| `.traj.h5` | Repeated trajectory analysis | Stored preprocessing, cell matrices, frame selection, and topology |
| CP2K `.inp` / LAMMPS `.lmp` | Simulation metadata | Input expressions and output stride must describe this trajectory |
| CP2K Hartree `.cube` / `.cube.h5` | Potential analysis | Field kind, coordinate units, axis ordering, same-state Fermi energy |
| CP2K `.temp`, `.tregion`, velocity XYZ | Temperature | Column labels, regions, velocity units, and degrees of freedom |
| `.out.h5` | Packaged simulation output | Logical contained sources and their original provenance |
| Analysis `.h5` | Plotting and export | Analysis schema and required datasets for the selected view |

`apply convert` converts one supported source. It does not repair unknown
chemistry or reconstruct missing simulation metadata. Custom XYZ labels may need
`--atom-alias RAW=ELEMENT`; preserve raw labels when they distinguish atom kinds.

## Convert or combine

```bash
linak apply convert run.xyz --input input.inp -o working.traj.h5
linak apply convert field.cube --target-file-type cube.h5
linak apply combine -f part1.traj.h5 part2.traj.h5 -o joined.traj.h5
```

Combination preserves the supplied source order. Check that restart files do
not repeat the last frame of the preceding segment and that atom identities,
cells, and timing are compatible. Combination is not an ensemble average.
`--no-convert` requests a raw combined output where supported. Cube-family and
trajectory-family inputs have different combination rules; inspect `--help`
and the resulting provenance before using a logical contained source.

Conversion may also retain a frame selection and spatial filter. A spatial
filter removes entities from the working trajectory: subsequent coordination
or RDF computations cannot count neighbors that were removed. Prefer a
plot-time filter when the scientific calculation needs the complete environment.

## Periodic wrapping

```bash
linak apply pbc run.xyz --input input.inp -o wrapped.xyz
linak apply pbc run.xyz --cell 13.8593 10.7354 40.7792 --cell-angles 90 90 97.4176 --keep-molecules -o whole.xyz
```

Wrapping chooses periodic representatives. It does not remove physical motion,
identify a surface, or produce a continuous diffusion trajectory.
`--keep-molecules` reconstructs detected OH/H2O/H3O groups and wraps their
mass-weighted centers; some member atoms can lie outside the primary cell.
Other atoms wrap individually. See [geometry](../methods/geometry.md) and
[molecular centers](../methods/molecular-geometry.md).

Explicit cell arguments override input discovery. Without them, the PBC command
can read `--input` or discover a unique supported simulation input in its
output directory. Make the source explicit when several runs share a directory.
`--overwrite` deliberately replaces the input; `-o` keeps an independent result.

## Pack a simulation directory

```bash
linak apply pack simulation -o simulation.out.h5 --exclude "*.restart*"
```

Packing scans recursively and collects supported trajectories, cube fields,
CP2K single-point tables, metadata, and source provenance into one container.
`--include` and `--exclude` take filename or relative-path glob patterns. Quote
patterns so the shell does not expand them before LiNaK receives them. `--drop`
excludes named CP2K sections. A container does not imply that unrelated runs
have compatible atom orders or electrostatic gauges.

## Extract a CP2K text output

```bash
linak apply compress output.out
```

This command extracts structured tables and summaries, then **moves the original
text output into a backup directory**. The generated manifest records the
relationship. This is different from HDF5 dataset compression. Use `--backup-dir`
to choose a persistent backup destination; backups are user data, not temporary
development caches. Read the command help for section exclusions and output
collision behavior.

## Inspect and transform HDF5 tables

```bash
linak hdf5 info run.density.h5
linak hdf5 preview run.density.h5
linak hdf5 interactive run.density.h5
```

| Subcommand | Purpose |
| --- | --- |
| `info` / `preview` | Inspect available tables, profiles, columns, and initial rows |
| `interactive` | Guided terminal inspection and operations |
| `get` | Select/extract a column or requested values |
| `sort` | Sort tabular rows by selected keys |
| `filter` | Retain rows satisfying the supplied condition |
| `dedupe` | Remove duplicate rows under selected keys |
| `combine` | Combine compatible sources; analysis profiles retain separate identities |
| `plot` | Plot tabular columns with explicit X/Y choices |
| `plot-settings` | Inspect or edit persisted plot settings |

Use the [generated command reference](../reference/cli.md) for the actual
arguments of each operation. Inspect column names first. Generic table
manipulation does not recompute analysis statistics, validate equilibration,
or change the scientific normalization into a new estimator.

## Storage choices

The `--hdf5-compression` choices control compression and I/O; check the command
reference for availability. They do not select a different scientific formula.
The fixed `mixed-v1` precision policy can round bulk arrays to float32, even with
compression disabled. Preserve originals for higher-precision reanalysis.
See [precision and storage](../methods/numerics.md) and the
[HDF5 model](../hdf5-data-model.md).
