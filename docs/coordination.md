# Coordination

## Symmetric Cells

Coordination v2 carries the same folded/top/bottom distance matrices and
`interface_side` values as position. Coordination is computed once;
side-specific views mask the atom-resolved result rather than duplicating or
recomputing the trajectory.

`interface_view=all` overlays folded, top, and bottom line series with explicit
legend suffixes; a side view masks both distance and coordination values.
`interface_view=full` uses the additive `axis_coordinate_A` matrix and retains
all atoms. Files created before this dataset was introduced remain readable,
but the Studio disables **Full cell (unfolded)** and asks for recomputation.
The remaining Studio choices are **Positive-axis interface**,
**Negative-axis interface**, **Combined interfaces (folded mean)**, and
**Compare interface curves**.

`linak compute coordination` computes a continuous coordination number for each
selected center atom as a function of time and, when surface alignment is
available, distance to a surface.

Select center/neighbor pairs with repeatable `--species A B` arguments:

```bash
linak compute cn trajectory.traj.h5 --species O H --species H O --cutoff 1.3
linak plot trajectory.coordination.h5 --species O H --species H O
```

At least one pair is required for computation. Each occurrence takes exactly
two selectors: center `A`, then neighbor `B`. Unlike RDF, `O H` and `H O` are
distinct coordination profiles. Duplicate ordered pairs are computed once, and
the requested profiles share one trajectory load and output collection.
Selectors support elements, `element:<symbol>`, `species:<stored raw label>`, and
`all`, and dynamic O/H molecule selectors (`mol:H`, `mol:O`, `mol:OH`,
`mol:H2O`, `mol:H3O`).
An explicit `--cutoff` applies to every requested pair. RDF-derived cutoffs are
resolved separately for each physical pair.

## What Is Being Computed

For every frame and every selected center atom of species `A`, LiNaK computes a
continuous coordination number with respect to neighbor atoms of species `B`.

The stored result is atom-resolved and time-resolved:

- `coordination_number[T, N_center]`
- `distance_to_surface_A[T, N_center]`
- `axis_coordinate_A[T, N_center]`

This is not just one average CN per frame. Each tracked center atom keeps its
own coordination trajectory.


## Molecular Coordination

```bash
linak compute cn trajectory.traj.h5 --species Na mol:OH --cutoff 3.5
linak compute cn trajectory.traj.h5 --species mol:OH Na --cutoff 3.5
```

Molecular distances and surface coordinates use periodic-boundary-aware centers
of mass. Classification is exact in every frame, using `--oh-cutoff` (default
1.27 Angstrom) and `--oh-topology-backend auto|ckdtree|ase`. Existing molecule aliases
are accepted. Pairs sharing member atoms are excluded, including constituent
atoms of the selected molecule. The usual continuous cutoff function applies.
Both saved-RDF and computed-RDF cutoff modes use these same selection semantics;
saved molecular RDFs must have compatible classification and exclusion metadata.

For molecular centers, each column tracks an oxygen anchor (a hydrogen anchor
for `mol:H`), using the sorted union of anchors selected at any time. Coordinates
and coordination values are `NaN` while that anchor is outside the selected
class. Changing hydrogen membership keeps the same oxygen column. An active
center with no eligible neighbors has coordination zero. No selected centers
anywhere produces an error. Surface views retain the same column alignment.

In molecular-center files, `atom_indices` contains anchor atom indices and
`n_atoms` counts tracked molecular columns. Additive selection and entity
metadata identifies this interpretation and records center-of-mass mode,
classifier version, cutoff, backend, and shared-member exclusion. Atom-only
files keep their existing interpretation.

## Step 1: Reuse Position Tracking For Species `A`

LiNaK begins by computing a position profile for species `A`. This provides:

- the tracked center-atom indices
- `frame_index`
- `step`
- `time_fs`
- `time_ps`
- `distance_to_surface_A`

As a result, coordination inherits the same:

- atom-identity assumptions
- timestep handling
- surface-distance logic

The coordination matrix columns are aligned to that tracked center-atom order.
If LiNaK stores:

- `coordination_number[T, N_center]`
- `distance_to_surface_A[T, N_center]`

then column `j` in both arrays refers to the same `species_a` atom at every
frame.

These conventions are documented in [Position](position.md) and
[Surface Estimation](surface-estimation.md).

## Step 2: Resolve Neighbor Atoms

LiNaK identifies the neighbor selection for species `B`, the second token in
`--species A B`. For same-species coordination, provide both tokens explicitly,
for example `--species O O`.

If `A == B`, self-pairs are excluded when computing neighbor contributions for a
given center atom.

Same-species coordination is therefore self-excluded, but still atom-resolved:
each center atom receives its own continuous CN trajectory.

## Step 3: Resolve The Coordination Cutoff

The coordination cutoff can be resolved in three ways.

### Direct User Cutoff

If `--cutoff` is given, LiNaK uses that value directly.

### From An Existing RDF File

If `--cutoff-rdf <file>` is used, LiNaK loads the RDF and determines the
cutoff from that curve.

### From A Sampled RDF Of The Current Trajectory

If `--cutoff-from-rdf` is used, LiNaK computes a reference RDF from sampled
trajectory frames and resolves the cutoff from that result.

## How RDF-Based Cutoff Resolution Works

For RDF-based cutoff resolution, LiNaK:

1. computes or loads an RDF curve
2. smooths it with a Gaussian kernel
3. identifies the first RDF peak
4. finds the first minimum after that peak
5. locally refines the minimum position with a quadratic fit

That refined first minimum becomes the coordination cutoff.

If requested, LiNaK also writes a diagnostic figure showing:

- raw RDF
- smoothed RDF
- resolved peak
- selected cutoff

When RDF provenance exists, LiNaK stores it in the coordination HDF5 so the
origin of the cutoff remains inspectable.

### Smoothing And Peak/Minimum Logic

LiNaK smooths the RDF with a Gaussian kernel. In bin units, the kernel is:

`K(n) = exp(-0.5 * (n / sigma_bins)^2)`

normalized so that the kernel sum is `1`.

The smoothing width in bins is computed from:

`sigma_bins = smoothing_sigma_A / mean_bin_width`

If `sigma_bins` is effectively zero, LiNaK skips Gaussian blurring instead of
forcing a minimum one-bin smoothing width.

LiNaK then:

1. finds the first local peak in the smoothed RDF
2. finds the first local minimum after that peak
3. fits a quadratic polynomial locally around that minimum
4. uses the vertex of that quadratic, clipped to the local fit window, as the
   refined cutoff

LiNaK requires the resolved cutoff to be:

- finite
- positive
- inside the finite RDF range
- strictly after the first peak

If no valid post-peak minimum can be resolved, LiNaK fails explicitly instead of
silently accepting an endpoint artifact.

## Step 4: Convert Pair Distances To Continuous Weights

LiNaK does not use a hard integer cutoff by default. Instead, each pair
distance `r` contributes a smooth weight controlled by:

- `cutoff_A`
- `cutoff_smoothing_width_A`

With:

- `r_c = cutoff_A`
- `Delta = cutoff_smoothing_width_A`

LiNaK uses the cosine-taper weight:

- `w(r) = 1` for `r <= r_c - Delta/2`
- `w(r) = 0.5 * (1 + cos(pi * (r - (r_c - Delta/2)) / Delta))`
  for `r_c - Delta/2 < r < r_c + Delta/2`
- `w(r) = 0` for `r >= r_c + Delta/2`

If `Delta = 0`, LiNaK uses the hard-cutoff limit:

- `w(r) = 1` for `r <= r_c`
- `w(r) = 0` for `r > r_c`

The coordination number for one center atom in one frame is the sum of those
weights over all selected neighbors.

If the pair weights are written as `w(r_ij)`, then for center atom `i`:

`CN_i = sum_j w(r_ij)`

This means the stored coordination number is continuous rather than strictly
integer-valued.

## Execution Modes

LiNaK uses one of two internal kernels.

### Framewise Kernel

For smaller or less favorable workloads, LiNaK computes one frame at a time.
When a usable periodic cell exists, it uses a neighbor-list-based distance
search up to the full support cutoff `r_c + Delta/2`. Otherwise it falls back
to direct Cartesian distances.

### Chunked Vectorized Kernel

For larger but still vectorizable workloads, LiNaK stacks multiple frames,
builds center-neighbor distance blocks, and evaluates the continuous weights in
chunks.

This chunked kernel is only used when its distance logic is mathematically safe
for the frame set. In particular, general triclinic periodic cells fall back to
the framewise kernel so LiNaK does not apply an invalid component-wise wrapping
approximation.

Both kernels target the same quantity. The difference is computational strategy,
not method definition.

## Surface Distance Storage

Because coordination reuses the position workflow for the center atoms,
`distance_to_surface_A` follows the same interpretation rules:

- `coordinate_mode = "distance"` means genuine frame-wise distance to surface
- `coordinate_mode = "axis"` means raw axis coordinate fallback

## What Gets Stored

The coordination HDF5 profile stores:

- `atom_indices`
- `frame_index`
- `step`
- `time_fs`
- `time_ps`
- `distance_to_surface_A`
- `coordination_number`
- optionally `surface_position_per_frame_A`

It may also store RDF provenance for cutoff resolution:

- sampled or loaded RDF bin centers
- raw `g(r)`
- smoothed `g(r)`
- resolved RDF peak position
- resolved RDF minimum position
- RDF source path
- diagnostic plot path

Metadata includes:

- `analysis = coordination`
- `species_a`
- `species_b`
- `axis`
- `n_frames`
- `n_atoms`
- `cutoff_A`
- `cutoff_smoothing_width_A`
- `cutoff_mode`
- `coordinate_mode`
- optional surface summary metadata
- `units_map`

## Important Assumptions And Limitations

- Atom identity must remain stable across frames for the center selection.
- Coordination values depend strongly on the cutoff strategy.
- RDF-derived cutoffs are only as reliable as the RDF quality.
- Continuous coordination numbers are not directly comparable to a hard integer
  CN unless the smoothing model is taken into account.
- Large systems can produce large atom-resolved matrices.

## Related Documentation

- [Position](position.md)
- [RDF](rdf.md)
- [Surface Estimation](surface-estimation.md)
- [HDF5 Data Model And Metadata Conventions](hdf5-data-model.md)

## Mathematical relation to RDF and smoothing

For eligible center-neighbor pairs, continuous coordination is

```{math}
:label: coordination-sum
\mathrm{CN}_i(t)=\sum_j\chi_{ij,t}\,w(r_{ij,t}),\qquad
r_{ij,t}=\|\operatorname{MIC}(\mathbf R_{jt}-\mathbf R_{it})\|.
```

The taper above has $w(r_c)=1/2$ for a nonzero width. For example, with
$r_c=3$ Å and width 1 Å, distances 2, 3, 4 Å contribute 1, 0.5, 0, giving
CN = 1.5. The hard-cutoff limit counts neighbors at $r\leq r_c$.
Molecular centers and shared-member exclusions follow the
[entity rules](methods/molecular-geometry.md).

For a homogeneous isotropic reference with number density $\rho_B$,

```{math}
:label: coordination-rdf-relation
\langle\mathrm{CN}\rangle=4\pi\rho_B\int_0^\infty
r^2g_{AB}(r)w(r)\,dr.
```

This relation requires matching pair definitions, exclusions, density, and
sampling weights. A whole-cell interfacial RDF does not justify replacing the
actual local neighbor count by a bulk radial integral. Direct LiNaK coordination
uses MIC neighbor distances, not integration of a displayed RDF.

RDF-derived cutoffs use a discrete Gaussian convolution
$\widetilde g_k=\sum_n K_n g_{k-n}$ with
$K_n\propto\exp[-n^2/(2\sigma_{\rm bins}^2)]$ normalized to unit sum.
After selecting the first valid post-peak minimum, a local quadratic
$ar^2+br+c$ refines its vertex to $-b/(2a)$ within the fit window.
The implementation validates peak/minimum ordering and range instead of treating
an endpoint as a reliable shell boundary. The smoothing and sampled frames
are part of cutoff provenance; they do not smooth the resulting coordination
trajectory in time.

Distance-bin ensemble summaries use their valid tracked centers/frames;
uncertainty is based on temporal observations. Dense and neighbor-list execution
paths implement the same requested cutoff/taper observable, subject to numerical
tolerances. See [RDF](rdf.md), [statistics](methods/statistics.md), and
[worked examples](examples/index.md).

Implementation: [coordination and cutoff resolution](../src/linak/analysis/coordination.py).
