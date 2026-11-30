# LiNaK documentation

Start with the project [README](../README.md) for installation, a quick start,
and a CLI overview. Use `linak --help` or a subcommand's `--help` for its current
options. These guides describe the application, scientific methods, and storage
conventions implemented in this checkout.

## LiNaK Studio

- [Studio guide](studio.md): open trajectories and computed results, rename files,
  manage tabs and profiles, change preferences, export data, and build the
  portable Windows application.
- [Opening results and startup diagnostics](studio-startup.md): loading progress,
  cancellation, retry, and diagnostics.
- [Preview performance](studio-performance.md): rendering behavior, scientific
  resolution, and cache behavior.

## Analysis guides

| Analysis | Contents |
| --- | --- |
| [Density](density.md) | Density profiles, sparse grids, filtering, and normalization. |
| [Position](position.md) | Atomic and molecular trajectories, surface coordinates, and projections. |
| [RDF](rdf.md) | Atomic/molecular pair selections and observed/expected pair normalization. |
| [Coordination](coordination.md) | Continuous coordination, molecular centers, and RDF-derived cutoffs. |
| [Potential](potential.md) | Water-reference selection, Fermi association, diagnostics, and cSHE. |
| [Orientation](orientation.md) | Water orientation profiles and spatial maps. |
| [Temperature](temperature.md) | CP2K temperature tables and velocity-derived temperatures. |

## Shared methods

- [Surface estimation](surface-estimation.md): reference atoms, layered/rough
  estimators, and single/symmetric interface selection.
- [Nearest-atom surface distances](nearest_surface_distances.md): periodic
  substrate searches, inherited conversion preferences, and mass/number
  distributions with their units and supported views.
- [Interface alignment](interface-alignment.md): register symmetric interfaces
  for spatial plots.
- [Water detection and geometry](water-detection.md): per-frame O/H classification.
- [Error bars and uncertainty](error-bars.md): observation units, block statistics,
  estimators, and exports.
- [Automatic compute parallelism](compute-parallelism.md): worker selection,
  memory budgets, and execution controls.
- [HDF5 data model](hdf5-data-model.md): schemas, units, provenance, topology,
  surface caches, and saved plot settings.

## Workflow and file conventions

Convert raw text trajectories once for repeated analysis. Converted HDF5 keeps
resolved cell, timestep, fixed-atom, and surface-cache metadata when available:

```bash
linak apply convert /path/to/traj.xyz --input /path/to/input.inp
# Without a simulation input, supply the saved-frame interval in fs:
linak apply convert /path/to/traj.xyz --timestep 2.5
linak compute density /path/to/LiNaK_outputs/traj.traj.h5 --species O --axis z
linak plot /path/to/LiNaK_outputs/traj.density.h5
```

Generated HDF5 files default to `LiNaK_outputs` beside their source. Use
`--output` to choose another destination. Compound endings identify the file
kind: `.traj.h5`, `.density.h5`, `.position.h5`, `.rdf.h5`, and so on, with
`.hdf5` also supported. Qualifiers belong before the ending, for example
`traj-all.position.h5`. Collision counters go before the first dot:
`run.part.rdf.h5` becomes `run_1.part.rdf.h5`. Studio's rename dialog edits only
the base name and preserves the file-type ending automatically.

Repeated compatible position computations merge species/axis profiles into one
file and preserve saved plot settings. Recomputing a matching profile updates
it; incompatible sources, frame/time grids, cell geometry, or surface settings
produce a numbered file instead.

## Storage conventions

Distances use `Angstrom` unless stated otherwise. Time axes include `fs` and
`ps` when timing is available. Physical density can be volumetric or linear;
nearest-atom mass/number distributions instead normalize by coordinate bin
widths. See the method guides for the exact units.

An analysis file contains one or more profiles, each with its own metadata and
stable `profile_uid`. Combining files retains separate profiles rather than
merging their numerical arrays. Named plot profiles are separate presentation
settings stored in the result HDF5; opening a file does not rewrite them.
Saving a profile or exporting from Studio persists the current plot settings.

Current analysis schemas are v2 for density, position, coordination, and
orientation; v3 for potential; and v1 for RDF and temperature. These versions
are independent of the package version and trajectory format. Unsupported
schemas or missing required data produce a recomputation error. Files are not
automatically migrated or deleted. Optional plot capabilities may require
additional datasets even within a supported schema.
