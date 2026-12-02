# Output files and reproducibility

## File families and names

| Ending | Contents |
| --- | --- |
| `.traj.h5` | Prepared trajectory and available preprocessing metadata |
| `.cube.h5` | One or more cube fields with structure and provenance |
| `.out.h5` | Packaged simulation output sources |
| `.density.h5`, `.position.h5`, `.rdf.h5` | Corresponding computed profiles |
| `.coordination.h5`, `.orientation.h5` | Local coordination or water orientation results |
| `.potential.h5`, `.temperature.h5` | Potential records or temperature profiles |

The `.hdf5` variants are also recognized. Compound endings identify the file
kind; qualifiers belong before them, such as `production-oxygen.position.h5`.
Studio renaming edits only the base name and preserves the entire kind ending.
It renames the file in its current directory; no folder is being renamed.

Default analysis destinations are `LiNaK_outputs` beside the source. Collision
counters go before the first dot: `run.part.rdf.h5` becomes
`run_1.part.rdf.h5`. An explicit output path is best for scripts, but inspect
the reported final path and command-specific collision/append rules.

## Profiles are not observations

A result file can contain multiple scientific profiles with stable `profile_uid`
identities. Combining files generally retains profiles separately; their
numerical arrays are not automatically averaged. A saved **plot profile** is
a different object: named presentation settings stored in the same HDF5.

Compatible repeated position computations can merge requested species/axis
profiles, replacing matching computations while preserving plot settings.
Different sources, frame grids, timing, cells, or surface settings require a
separate compatible collection or a numbered output. Potential appending reuses
its saved reference plan and validates unchanged settings.

## Metadata to retain

For reproducible analysis preserve source identity, original selection/step
mapping, time units, cell matrices/origins/PBC, elemental/raw labels, surface
definition, molecular classifier/cutoff, bin geometry, normalization, effective
options, package version, and precision/compression policy. Export uncertainty
settings and transformation metadata along with processed plot data.

Opening a file does not establish that its provenance matches a separate text
input with the same basename. A profile identity is not a content hash of the
entire underlying simulation. Keep source provenance and data management
outside LiNaK as needed for the study.

## Schemas and missing capabilities

Analysis schema versions are independent of package versions. Unsupported
schemas produce a recomputation error; reading does not migrate or delete them.
Additional datasets can enable optional views within a schema, so an otherwise
readable file may still lack spatial normalization or bootstrap information.

Consult the [HDF5 data model](../hdf5-data-model.md) for dataset names, unit maps,
geometry, cache records, statistics, and storage policies. The generated
[Python reference](python.md) documents readers/writers for this source revision.
