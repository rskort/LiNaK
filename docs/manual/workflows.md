# Analysis workflows

Start from a checked `.traj.h5`, retaining the complete environment when pair
counts or surfaces require it. Each command writes an analysis-specific HDF5
file. Use explicit `--output` paths in scripts; defaults live in `LiNaK_outputs`
beside the input and existing destinations can acquire collision counters.

## Density: layering and distributions

```bash
linak compute density run.traj.h5 --species O --axis z --bin-width 0.1 --output oxygen.density.h5
linak plot oxygen.density.h5
```

Choose atoms for elemental density or water COMs for molecular density. Confirm
whether the coordinate is laboratory Z, surface distance, or nearest-atom
distance, and inspect mass versus number units. Compare bin widths and sides
before drawing conclusions about layering. For spatial maps and masks, retain
the required grid data and use the supported Studio view. See [density](../density.md).

## Position: track identities over time

```bash
linak compute position run.traj.h5 --species Na --axis z --output sodium.position.h5
linak plot sodium.position.h5
```

Track atomic indices or molecular anchor identities, with missing molecular
states represented as unavailable samples. Inspect continuous components and
surface distances separately; wrapped coordinates can jump at boundaries.
Position maps are projections of tracked points, not probability densities or
diffusion coefficients. See [position](../position.md).

## RDF: pair structure

```bash
linak compute rdf run.traj.h5 --species O O --species O H --r-max 5.0 --bin-width 0.05 --output water.rdf.h5
linak plot water.rdf.h5
```

The radius shown is an example, not a safe value for every cell. Establish the
shortest periodic lattice translation over all frames first. The global RDF
normalization assumes a uniform reference; an interfacial or solid-only RDF need
not approach one. Avoid requesting every pair when only one physical question
is relevant. See [RDF](../rdf.md) and [geometry](../methods/geometry.md).

## Coordination: a local environment per center

```bash
linak compute coordination run.traj.h5 --species Na mol:H2O --cutoff 3.2 --output sodium-water.coordination.h5
linak plot sodium-water.coordination.h5
```

The 3.2 Å cutoff is illustrative; justify it from the shell structure of the
system. A finite taper width yields continuous coordination numbers. Alternatively
use `--cutoff-from-rdf` or `--cutoff-rdf` with inspected RDF provenance. A noisy
first minimum is not automatically a chemically meaningful shell boundary.
See [coordination](../coordination.md).

## Orientation: water alignment

```bash
linak compute orientation run.traj.h5 --axis z --reference-axis z --surface-elements Pt --output water.orientation.h5
linak plot water.orientation.h5
```

Mean cosine, cosine distribution, density-weighted cosine, and spatial maps
answer different questions. Check the reference axis and interface sign.
A zero mean can represent isotropic water or cancelling populations; inspect
the distribution before interpreting it. See [orientation](../orientation.md).

## Potential: a consistent water reference

```bash
linak compute potential -f snapshot0.cube snapshot1.cube --surface-elements Pt --water-padding-ang 5 --fermi-map fermi.csv --output electrode.potential.h5
linak plot electrode.potential.h5
```

Use CP2K Hartree fields and source-matched Fermi energies. Geometry defines the
water-reference plan before electrostatic validation. Inspect diagnostic figures,
rejected records, padding sensitivity, and the calibration convention. A
reference without enough liquid or with a substantial field is unavailable;
discarding such records can bias an apparent trajectory. See [potential](../potential.md).

## Temperature: kinetic fluctuations and equilibration

```bash
linak compute temperature run-1.temp --input input.inp --output kinds.temperature.h5
linak compute temperature run-vel-1.xyz --input input.inp --output kinetic.temperature.h5
linak plot kinetic.temperature.h5
```

Tables preserve supplied temperatures; velocity analysis recomputes them.
Check velocity units, grouping, and COM removal before comparing. A thermostat
target differs from instantaneous kinetic temperature. See [temperature](../temperature.md).

## Add uncertainty after choosing the estimator

```bash
linak plot water.rdf.h5 --uncertainty estimate
linak plot kinetic.temperature.h5 --uncertainty variability
```

An estimate interval measures sampling precision; variability measures spread.
They are not interchangeable. Time-window uncertainties need enough temporal
observations; atoms in a frame are not independent trajectory samples. Use the
[uncertainty controls](../error-bars.md) and [statistical derivation](../methods/statistics.md).
