# LiNaK documentation

LiNaK turns molecular dynamics trajectories and CP2K fields into reproducible
analysis files, plots, and exported data. This manual is for researchers who
already know MD and need to understand exactly what LiNaK measures.

Start with the **user manual** for an end-to-end calculation. Follow the links
from each workflow into **scientific methods** for definitions, derivations,
normalizations, and limitations. The reference gives the options and data model
of the same source revision used to build this site.

This is the latest documentation from `main`. The footer identifies the package
version and source revision; an installed release may have different options.

## Use LiNaK

Follow the [user manual](manual/index.md) from installation to a reproducible
calculation, or open a task directly:

- [Install and run your first analysis](manual/getting-started.md).
- [Prepare inputs](manual/inputs.md) and [choose entities, frames, and interfaces](manual/selections.md).
- [Choose an analysis](manual/workflows.md), [work in Studio](studio.md), and
  [export figures and data](manual/plotting.md).
- [Run the checked synthetic examples](examples/index.md) or
  [diagnose an unexpected result](manual/troubleshooting.md).

## Understand the calculation

The [scientific reference](methods/index.md) connects physical definitions to
the exact implemented estimators. Begin with [units and averaging](methods/conventions.md)
and [full-cell periodic geometry](methods/geometry.md).

| Observable | Method |
| --- | --- |
| Layering, mass, and population | [Density](density.md) |
| Tracked coordinates and surface distance | [Position](position.md) |
| Pair structure and local environment | [RDF](rdf.md), [coordination](coordination.md) |
| Water alignment | [Orientation](orientation.md) |
| Electronic water reference | [Potential](potential.md) |
| Kinetic temperature | [Temperature](temperature.md) |

Shared chapters explain [spatial operations](methods/spatial-operations.md),
[uncertainty](methods/statistics.md), and [plot mathematics](methods/plot-mathematics.md).
Read the [assumptions and limitations](reference/limitations.md) before comparing
an interface result with homogeneous bulk theory.

## Look up details or contribute

The [reference](reference/index.md) provides generated commands and Python APIs,
the HDF5 model, output conventions, and citations. See
[development and publishing](development.md) to build the manual or contribute.

```{toctree}
:hidden:
:maxdepth: 2

User manual <manual/index>
Scientific methods <methods/index>
Reference <reference/index>
Development <development>
```
