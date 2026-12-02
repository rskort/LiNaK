# Documentation source guide

The **[online documentation](https://rskort.github.io/LiNaK/)** contains the
searchable user manual, rendered mathematical derivations, and generated CLI
and Python reference for the latest source on `main`.

When reading this repository directly, use these entrypoints:

- [Installation and first calculation](manual/getting-started.md)
- [Inputs and file utilities](manual/inputs.md)
- [Species, frames, time, and interfaces](manual/selections.md)
- [Analysis workflows](manual/workflows.md)
- [Plotting and export](manual/plotting.md)
- [LiNaK Studio](studio.md)
- [Checked worked examples](examples/index.md)
- [Mathematical conventions](methods/conventions.md)
- [Full-cell periodic geometry](methods/geometry.md)
- [Spatial operations](methods/spatial-operations.md)
- [Statistical methods](methods/statistics.md)
- [Plot mathematics](methods/plot-mathematics.md)
- [Python workflows](reference/python.md)
- [HDF5 data model](hdf5-data-model.md)
- [Scientific assumptions and limitations](reference/limitations.md)
- [Build, contribute, and publish](development.md)

The scientific chapters cover [density](density.md), [position](position.md),
[RDF](rdf.md), [coordination](coordination.md), [orientation](orientation.md),
[potential](potential.md), and [temperature](temperature.md). Shared surface and
molecular procedures are linked from those chapters.

`index.md` defines website navigation. Editable Markdown and configuration stay
here; generated references, examples, screenshots, and HTML stay in `.tmp/docs/`.
Source views on GitHub cannot render every MyST directive; use the built website
for equations, API details, and the complete generated command reference.
