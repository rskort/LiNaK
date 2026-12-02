# Python workflows and API

Use Python for notebooks, parameter sweeps, and comparisons with other analysis
packages. Functions live in their defining modules: there is no umbrella
`linak.compute` API. The generated reference below covers selected callable
entrypoints and data containers, not a stability promise for internal helpers.

## Read, compute, inspect, save

```python
from linak.trajectory.io import read_trajectory
from linak.analysis.density import compute_density_profile, save_density_profile

frames = read_trajectory("run.traj.h5")
profile = compute_density_profile(frames, species="O", axis="z", bin_width=0.1)
print(profile.coordinate_mode, profile.units, profile.n_frames)
save_density_profile(profile, "oxygen.density.h5")
```

The input is a sequence of ASE `Atoms`, with each frame's actual cell, PBC,
atomic identities, and coordinates. `read_trajectory` is eager: the returned
list occupies memory. `read_trajectory_chunks` supplies bounded chunks for
custom workflows; individual compute entrypoints may still require the complete
sequence and must not be assumed to implement an online estimator.

## Pair analyses

```python
from linak.analysis.rdf import compute_rdf, save_rdf_profiles

profile = compute_rdf(frames, species_a="O", species_b="H", r_max=5.0,
                      bin_width=0.05, threads=1)
save_rdf_profiles([profile], "oxygen-hydrogen.rdf.h5")
```

Choose a radius justified by **every** frame's lattice; see [RDF](../rdf.md).
Saving several profiles together retains separate curves, not a numerical
average. Read `profile` metadata and array fields rather than assuming a common
shape across analyses. `save_*_profiles` and `load_*_profiles` use collections;
single-profile helpers can reject an ambiguous multi-profile source.

## Surfaces, timing, and reproducibility

Python functions expose explicit surface options and, where applicable, a
precomputed reference. Reusing one avoids different analyses detecting different
interfaces independently. Supply the actual saved-frame interval to time-based
functions; their Python default is not evidence about the trajectory.

The CLI also resolves simulation input, atom aliases, output naming, and saved
metadata. Calling a low-level Python function does not necessarily perform all
of that orchestration. Inspect generated signatures and reproduce those choices
explicitly in a notebook. Do not equate array indices with simulation step IDs.

## Potential batches

`compute_potential_records(sources, config=PotentialConfig(...))` returns
`(records, failures)`. Inspect both and record invalid reference rows rather than
reporting only accepted snapshots. The configuration carries reference windows,
validation thresholds, source-specific Fermi association, and calibration.
See the [potential method](../potential.md) before selecting them.

```{toctree}
:maxdepth: 1

api/details
```
