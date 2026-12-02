# Radial Distribution Function

`linak compute rdf` computes the radial distribution function `g(r)` for a pair
of species, averaged over all frames.

Select pairs with repeatable `--species A B` arguments:

```bash
linak compute rdf trajectory.traj.h5 --species O H --species Pt O
linak plot trajectory.rdf.h5 --species O H --species Pt O
```

Each occurrence requires two selectors. Omitting `--species` computes all unique
element/raw-species pairs. Repeated or reversed RDF pairs are computed once;
`O H` and `H O` describe the same RDF. All requested pairs share one loaded
trajectory and are stored in one RDF collection.

Selectors support element symbols, `element:O`, stored raw labels such as
`species:Ow`, and `all` (all atoms). Fixed atom selections can be mixed with
species selections, for example `--species 'atoms[0,2..4]' Pt`. The separate
`--atoms-a`/`--atoms-b` options remain available for an atom-index pair and cannot
be combined with `--species`.

Molecular selectors `mol:H`, `mol:O`, `mol:OH`, `mol:H2O`, and `mol:H3O`
select entities dynamically in every frame. Aliases `OH`, `HO`, `H2O`, `H3O`,
and `mol:HO` are accepted. Unprefixed `H` and `O` still select all atoms of
those elements; `mol:H` and `mol:O` select only free H and O.

```bash
linak compute rdf trajectory.traj.h5 --species Na mol:OH
linak compute rdf trajectory.traj.h5 --species Na mol:H2O --oh-cutoff 1.27
```

Distances use mass-weighted molecular centers of mass, unwrapped relative to
the anchor atom before applying minimum-image distances. `--oh-cutoff` controls
classification (default 1.27 Angstrom); `--oh-topology-backend auto|ckdtree|ase` selects
the existing exact per-frame classifier backend. There is no lifetime filter.
Pairs sharing any member atom are excluded from both observed counts and
ideal-gas normalization, including a molecule paired with its own O or H.

Frames without selected entities or eligible pairs contribute zero observed
and expected counts and do not contribute per-frame statistical samples.
The calculation fails if no eligible pairs exist anywhere in the trajectory.
Molecular selections can be mixed with elements, raw labels, `all`, or fixed
atom indices. `species:OH` selects a stored atom label rather than detected OH.
Default pair enumeration still covers elements and stored raw labels only.

## What Is Being Computed

LiNaK estimates how often species `B` appears at distance `r` from species `A`,
relative to the distance distribution expected for an ideal spatially uniform
reference state.

For bin `k`, LiNaK stores:

`g_k = C_k / E_k`

where:

- `C_k` is the accumulated observed pair count in bin `k`
- `E_k` is the accumulated expected ideal-gas count in bin `k`

LiNaK accumulates `C_k` and `E_k` over frames first, then divides once at the
end. It does not normalize each frame independently and average the resulting
curves.

## Pair-Counting Convention

LiNaK uses an **ordered-pair** counting convention internally.

That means the pair `i -> j` is counted separately from `j -> i` whenever both
belong to the selected center/neighbor relation.

For ordinary species-resolved RDFs this matches the standard interpretation,
because the expected ideal-gas count is built with the same convention.

If `species_a == species_b`, LiNaK excludes self-pairs, but still counts the
ordered non-self pairs:

- `i -> j`
- `j -> i`

So same-species RDFs are self-excluded ordered-pair RDFs.

## Species Selection

LiNaK selects:

- centers of species `A`
- neighbors of species `B`

For frame `t`, let:

- `N_A^(t)` be the number of selected center atoms
- `N_B^(t)` be the number of selected neighbor atoms
- `V^(t)` be the frame volume

Selections are resolved per frame. If atom identities or counts vary across the
trajectory, the RDF normalization follows those per-frame values.

## Cell Requirement

RDF requires:

- a valid `3 x 3` cell
- fully periodic boundary conditions in all three directions
- non-zero volume

LiNaK fails explicitly if any frame does not satisfy those requirements.

## Automatic `r_max`

If `r_max` is not provided, LiNaK derives a conservative geometric bound from
the periodic cells, then resolves the endpoint to the requested bin width.

For each frame it computes the three perpendicular cell heights:

- `h_a = V / ||b x c||`
- `h_b = V / ||c x a||`
- `h_c = V / ||a x b||`

It then uses:

`r_max = 0.5 * min(h_a, h_b, h_c)`

across all frames.

For orthorhombic cells this reduces to half of the shortest box length. For
skewed cells it is conservative and can be smaller than half the shortest
lattice translation, the largest complete conventional MIC-shell radius.

The endpoint is then `max(1, floor(bound / bin_width)) * bin_width`.
**Known limitation:** if the requested width exceeds the geometric bound, this
minimum-one-bin rule can exceed it. Choose a sufficiently small width and inspect
the resolved radius. Explicit `--r-max` values are checked for positivity but
are not currently checked against the lattice-safe bound. Choosing an unsafe
radius invalidates ordinary full-spherical-shell normalization and can make
distance-search paths unsuitable for that request.

For the 13.8593 × 10.7354 × 40.7792 Å cell with angles 90°, 90°, 97.4176°,
the shortest translation is 10.7354 Å and its half is 5.3677 Å. The implemented
height bound is about 5.32278068 Å, giving an automatic endpoint of 5.30 Å
at 0.05 Å bins. See [the full derivation](methods/geometry.md).

## Bin Construction

LiNaK constructs uniform bins from `0` to `r_max`.

If the requested bin width does not divide `r_max` exactly, LiNaK chooses the
nearest integer bin count and then rebuilds a uniform grid so that:

- all bins have the same width
- the final edge lands exactly at `r_max`

This keeps the stored grid deterministic and avoids an irregular final bin.

## Shell Volumes

LiNaK uses the exact spherical-shell volume for each RDF bin:

`V_k = 4/3 pi (r_outer^3 - r_inner^3)`

No thin-shell approximation is used.

## Per-Frame Pair Sampling

For each frame, LiNaK resolves the selected atoms and then collects pair
distances up to `r_max`.

The implementation can choose among three internal strategies:

- cutoff neighbor list
- selected-distance submatrix
- full minimum-image distance matrix

These are performance choices only. They are intended to produce the same
physical pair distances under periodic boundary conditions.

The cutoff neighbor-list path uses a cutoff at least as large as the next
floating-point number above `r_max`, so pairs exactly at `r_max` are not missed
by the search radius itself.

## Histogram Edge Semantics

LiNaK uses NumPy histogram semantics for RDF bins:

- bins are left-inclusive and right-exclusive
- the final bin includes its right edge

So:

- `r = 0` is assigned to the first bin
- distances exactly on interior bin edges go to the higher bin
- `r = r_max` is assigned to the final bin

## Per-Frame Normalization

For frame `t`, the expected count in shell `k` is:

`E_k^(t) = N_A^(t) * rho_B^(t) * V_k`

with:

- cross-species RDF: `rho_B^(t) = N_B^(t) / V^(t)`
- same-species RDF: `rho_B^(t) = (N_B^(t) - 1) / V^(t)`

The same-species form matches the observed self-excluded ordered-pair counting.
For overlapping atom or molecular selections, the expected count instead uses
the number of eligible ordered pairs divided by the cell volume, multiplied by
the shell volume. Shared-member pairs are excluded from that count.

LiNaK accumulates:

- `C_k = sum_t C_k^(t)`
- `E_k = sum_t E_k^(t)`

and then stores:

`g_k = C_k / E_k`

for bins where `E_k > 0`.

If a bin has zero expected count, LiNaK stores `NaN` rather than silently
writing `0`.

## Parallel Execution

When beneficial, LiNaK splits frames into bounded batches. Molecular batches
and supported orthorhombic distance kernels use threads; the general backend
uses processes where appropriate. Worker selection follows the shared
[compute parallelism policy](compute-parallelism.md).

Parallel execution changes throughput only. The stored RDF remains the same sum
over frame-level observed and expected contributions.

## What Gets Stored

The RDF HDF5 profile stores:

- `bin_centers_A`
- `g_r`

and metadata such as:

- `analysis = rdf`
- `species_a`
- `species_b`
- `n_frames`
- effective `bin_width_A`
- `units_map`

Current v1 RDF files store `bin_centers_A` plus metadata `bin_width_A`; LiNaK
reconstructs uniform bin edges from those fields on load. Files that only carry
older bin-edge-style metadata are rejected and should be recomputed with the
current package.

## Important Assumptions And Limitations

- RDF requires fully periodic cells with non-zero volume.
- The chosen `bin_width` affects smoothness and noise.
- The chosen `r_max` limits the physically interpreted range.
- Small selections or short trajectories can produce noisy RDFs.
- Molecular and overlapping selections exclude shared-member pairs from both
  observed counts and ideal-gas normalization.

## Why RDF Matters Elsewhere In LiNaK

The coordination workflow can use RDF output to determine a physically
motivated coordination cutoff by locating the first minimum after the first RDF
peak. That logic is documented in [Coordination](coordination.md).

## Related Documentation

- [Coordination](coordination.md)
- [HDF5 Data Model And Metadata Conventions](hdf5-data-model.md)

## Mathematical estimator and homogeneous reference

With eligible ordered pairs $\chi_{ij,t}$, MIC distances $r_{ij,t}$, and exact
shell volume $\Delta V_k$, define

```{math}
:label: rdf-formal
C_{kt}=\sum_{i\in A_t}\sum_{j\in B_t}\chi_{ij,t}I_k(r_{ij,t}),\quad
P_t=\sum_{i,j}\chi_{ij,t},\quad
E_{kt}=P_t\frac{\Delta V_k}{V_t},\quad
g_k=\frac{\sum_t C_{kt}}{\sum_t E_{kt}}.
```

For disjoint species $P_t=N_A N_B$. For identical atomic selections
$P_t=N(N-1)$, not $N^2$. General overlap and molecular selections use the
actual shared-member exclusions. Both numerator and denominator count the same
ordered relation, so identical-species ordering does not introduce a factor-of-two
error. Framewise normalization followed by equal-frame averaging would generally
produce a different estimator when $P_t/V_t$ changes.

For four same-species atoms in a 1000 Å³ cell and a shell of volume 10 Å³,
the expected ordered count is $4(3)(10)/1000=0.12$ per frame. The RDF is
dimensionless; pair populations and expected weights are not independent
temporal samples for uncertainty.

General pair paths use full-cell ASE MIC geometry. A minimum image is not
obtained by taking absolute Cartesian differences modulo three cell lengths
in a skew cell. Orthorhombic optimizations are conditional on compatible cells.

## Heterogeneous solid–liquid interfaces

The denominator above represents a spatially uniform periodic reference over
the **whole cell volume**. It does not divide by solvent-accessible volume,
metal occupancy, or a local density profile. A Pt–Pt RDF of a slab includes
empty/solvent regions in that reference. An interfacial O–O RDF samples an
anisotropic, layered population. Neither must tend to one on the accessible
range; peaks and amplitudes include that geometry and global-density choice.

For an inhomogeneous independent reference with one-body densities $\rho_A$
and $\rho_B$, the corresponding expected shell count would involve

```{math}
:label: rdf-inhomogeneous-reference
E_k^{\rm inh}=\int_C d\mathbf r\int_C d\mathbf r'\,
\rho_A(\mathbf r)\rho_B(\mathbf r')\,
I_k\!\left(\|\operatorname{MIC}(\mathbf r'-\mathbf r)\|\right),
```

with finite-population/shared-member corrections and any selected domain
defined consistently. This equation describes a different reference, not a
correction LiNaK silently applies. Layer-conditioned, lateral 2D, accessible-volume,
or local-density RDFs would need explicitly specified estimators and geometry.
Post-scaling the tail to one is not equivalent to implementing them.

Inspect same-side/cross-side mixing and finite-size constraints before relating
an interface RDF to bulk liquid theory or inferring coordination by radial
integration. Uncertainty measures sampling precision of the implemented ratio,
not the validity of the homogeneous reference. See
[geometry](methods/geometry.md), [statistics](methods/statistics.md), and
[worked examples](examples/index.md).

Implementation: [RDF kernels and normalization](../src/linak/analysis/rdf.py) and
[molecular eligibility](../src/linak/analysis/entities.py).
