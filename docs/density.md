# Density

The plane-based and Cartesian physical-density methods are described below.
With `--surface-distance-mode nearest-atom`, LiNaK instead computes mass or
number **distance distributions**, in amu/Å or atoms/molecules per Å. Supported
maps combine nearest distance with X or Y and use squared-coordinate units.
They do not use physical bin volumes or full-cell Cartesian views. See
[nearest-atom surface distances](nearest_surface_distances.md) for definitions,
units, supported views, Studio controls, and compatibility rules.

## Density Masks in Studio

New plotting profiles and files without saved plotting settings default to
surface distance for 1D plots. Reopening a saved profile restores its chosen
coordinate. The 1D and 2D views retain their own visibility and styling.
Each source profile appears as its own layer under **Layers**, including
separate layers of the same species from different files. Species checkboxes
control their member layers; individual layers retain their own visibility
and appearance. There is no separate species visibility filter in Data.
Exporting multiple masks includes their species and layer identifiers and
numerical values before color clipping. See the [Studio guide](studio.md#species-and-density-rendering)
for species masks and colormap backgrounds.

## Symmetric Cells

Mirrored steps and lateral lattice offsets can be registered in Studio using
**Surface representation → Align interfaces…**. This optional spatial-map
feature requires a newly computed result containing a side-resolved sparse
grid. See [Interface alignment](interface-alignment.md) for the workflow,
geometry checks, and source-bin resolution limits.

With `surface_layout=symmetric`, density stores folded, top, and bottom
outward-distance profiles. Each side is normalized using its own per-frame
slice volume. Folded density is the equal arithmetic mean of the two normalized
profiles, so identical interfaces retain one-interface magnitude instead of
doubled density. Side-resolved mass and entity accumulators are retained in the
sparse grid without duplicating Cartesian coordinates. Raw X/Y/Z profiles
remain available.

Plotting defaults to `interface_view=folded`; `top` and `bottom` select the
positive- and negative-axis normalized sides, while `all` overlays the three
labeled 1D interface curves. `interface_view=full` loads the existing raw
surface-axis profile and shows the entire periodic cell, including both liquid
regions and the slab, without folding or side masking. In the Studio these are
named **Combined interfaces (folded mean)**, **Positive-axis interface**,
**Negative-axis interface**, **Compare interface curves**, and **Full cell
(unfolded)**. Full-cell and default 1D previews use stored profiles and do not
require a sparse-grid read.

The Studio shows **Surface representation** only for profiles resolved as
`symmetric`. Single-top, single-bottom, and raw-axis profiles have no
two-interface selector. In **Full cell (unfolded)**, the raw surface-axis
coordinate is enforced in the mapping controls; folded distance cannot be
selected until an interface-relative view is restored.

`linak compute density` computes a one-dimensional density profile along one
Cartesian axis. Depending on available cell information, LiNaK stores both mass
density and `number_density`. The latter is an entity density:

- atoms for atomic selections
- molecules for `H2O`

Depending on available cell information, those outputs are stored either as
volumetric densities or as linear 1D densities.

## What Is Being Computed

For each selected species or molecule, LiNaK bins positions along one axis:

- `x`
- `y`
- `z`

The result is a histogram-based profile over 1D bins. LiNaK stores:

- `density`: mass density
- `number_density`: number density

The stored profile is a time average over frame-wise histograms, so it
represents the mean sampled distribution rather than a single-frame snapshot.

## Supported Selections

### Atomic Selections

If a chemical symbol such as `O`, `H`, `Li`, or `Pt` is selected, LiNaK bins
the axis coordinate of each matching atom. `element:O` explicitly selects an
element; `species:Ow` selects a stored raw atom label.

### Water Selection

If `H2O` is selected, LiNaK first identifies genuine water molecules and then
uses the water center of mass, not the individual O or H coordinates. Water
detection and geometry handling are described in
[Water Detection And Water Geometry](water-detection.md).

### `all` Selection

`--species all` includes elemental profiles, grouped raw-label profiles where
elements have distinct stored labels, and active O/H molecular profiles in one
file. `--species elements` and `--species molecules` restrict the group.

Explicit molecular selectors are `mol:H`, `mol:O`, `mol:OH`, `mol:H2O`, and
`mol:H3O`. Their positions are PBC-aware molecular centers of mass, carrying
the complete molecular mass. Unprefixed `H` and `O` select all atoms of those
elements; `mol:H` and `mol:O` select free atoms only. Group selection uses
`--min-molecule-frames` (default 5) for non-water molecular classes; explicit
molecular selections are honored independently of this threshold.

## Coordinate System Used For Binning

LiNaK first resolves the coordinate values to bin:

- for atomic selections: the selected atomic coordinate along the chosen axis
- for `H2O`: the water center-of-mass coordinate along that axis

LiNaK then decides whether those coordinates should be binned as:

- raw axis coordinates
- surface-relative coordinates

If the shared surface estimator returns a complete and sufficiently trustworthy
frame-wise surface reference, LiNaK shifts the selected coordinates frame by
frame:

`d_t = x_t - s_t`

where `x_t` is the selected axis coordinate and `s_t` is the scalar surface
reference coordinate for frame `t`.

If the surface estimate is incomplete or below the trust threshold, LiNaK does
not silently use it anyway. It falls back to raw axis coordinates and stores

`coordinate_mode = "axis"`

So density uses `coordinate_mode = "distance"` only when the selected surface
estimate is complete and trusted, not merely because some scalar surface summary
exists.

Surface estimation is described in
[Surface Estimation](surface-estimation.md).

## Histogram Range

LiNaK supports two conceptual histogram-range modes.

### `observed`

The histogram spans the minimum and maximum values actually observed in the
selected coordinates for that one profile.

For `compute_density_profiles(..., species="all")`, this means each element
profile uses its own observed-range grid. LiNaK does not currently force a
shared observed-range grid across species in the same analysis call.

### `cell`

If a usable periodic cell is available, LiNaK can instead span the geometric
extent of the simulation cell along the chosen axis. Symmetric layouts use the
paired folded bounds. A single-interface layout spans one signed slab interval
and the complete positive outward fluid/vacuum arc, including any crossing of
the raw periodic boundary.

If the cell is unusable or unavailable, LiNaK falls back to observed bounds.

## Histogram Construction

After the bounds are known, LiNaK:

1. computes the number of bins from `bin_width`
2. constructs uniform bin edges
3. bins every frame independently
4. accumulates mass and entity counts across frames

For each frame and selected entity, LiNaK contributes:

- its mass to the mass histogram
- `1` to the entity-count histogram

If `M_k^(t)` is the mass accumulated in bin `k` for frame `t`, and `N_k^(t)` is
the entity count, then the stored profile is built from the frame-wise sums of
those quantities.

Bin edges are fixed once per profile before any frame histogram is computed.
They are not recomputed per frame.

LiNaK uses NumPy histogram semantics:

- bins are left-inclusive and right-exclusive
- the final bin includes its right edge

## Volumetric vs Linear Density

LiNaK chooses between two normalization modes.

### Volumetric Mode

If every frame has usable periodic geometry, the normalization uses the physical
volume intersecting each Cartesian bin in that frame. A complete slab of a
Cartesian prism has `V_slab^(t) = cross_section^(t) * bin_width`. For tilted
geometry coupled to the selected Cartesian axis, LiNaK uses full-cell/bin
intersections; `cell_volume / ||a_axis||` is not a general Cartesian area formula.
Boundary bins can be only partially covered. See
[volume geometry](methods/spatial-operations.md).

Mass density is then:

`rho_mass(k) = mean_t(M_k^(t) / V_slab^(t))`

Entity density is:

`rho_number(k) = mean_t(N_k^(t) / V_slab^(t))`

When the slab volume is constant across frames, this reduces to:

- `rho_mass(k) = M_k / (n_frames * V_slab)`
- `rho_number(k) = N_k / (n_frames * V_slab)`

Stored units are:

- mass density: `g/cm^3`
- entity density: `atom/nm^3` for atomic selections, `molecule/nm^3` for `H2O`

If slab volume changes between frames, LiNaK normalizes frame by frame before
averaging rather than assuming a fixed cell. If slab volume is constant across
frames, LiNaK can safely accumulate raw histograms first and normalize once at
the end.

### Linear Fallback Mode

If a usable periodic cell is not available in all frames, LiNaK falls back to a
one-dimensional normalization:

- mass density is divided by bin width only
- entity density is divided by bin width only

Stored units are:

- mass density: `g/Angstrom`
- entity density: `atom/Angstrom` for atomic selections, `molecule/Angstrom`
  for `H2O`

This preserves a meaningful 1D mass-per-length or entity-per-length profile
even when volumetric normalization would be physically underdefined. It is not
a volumetric density.

## Surface-Aware Interpretation

When `coordinate_mode = "distance"`, the stored bin centers are already
distance-to-surface values. The stored `surface_position` is only a summary over
the frame-wise surface reference array. It is not the one single value used for
all frames.

When `coordinate_mode = "axis"`, the stored bins should be interpreted as raw
axis coordinates, even though the file may still carry surface summary metadata
or full surface diagnostics.

## What Gets Stored

The density HDF5 profile normally stores:

- `bin_centers_A`
- `density`
- `number_density`

It also stores metadata such as:

- `analysis = density`
- `species`
- `axis`
- `n_frames`
- `coordinate_mode`
- optional nested `surface` metadata
- `units_map`

When a surface estimate exists, density may additionally persist the shared
surface datasets:

- `surface_position_per_frame_A`
- `surface_valid_mask`
- `surface_confidence`
- `surface_provenance`
- `surface_candidate_count`
- `surface_top_layer_size`
- `surface_largest_gap_A`
- `surface_baseline_gap_A`
- `surface_reference_spread_A`
- `surface_jump_rejection_mask`
- `surface_rejection_reason`

and shared surface metadata under `surface`, such as:

- `surface.position`
- `surface.position_std`
- `surface.mode`
- `surface.side`
- `surface.selected_elements`
- `surface.candidate_indices`
- `surface.method_label`
- `surface.valid_fraction`
- `surface.median_confidence`
- `surface.composite_score`
- `surface.low_confidence_threshold`
- `surface.effective_options`

### Stored Bin Geometry

Current v2 density HDF5 profiles store uniform bin geometry as:

- `bin_centers_A`
- metadata `bin_width_A`

LiNaK reconstructs uniform bin edges from these fields when loading.
Files that only provide older bin-edge-style metadata are rejected and should be
recomputed with the current package.

Density files may also include optional current-schema arrays such as:

- `counts_per_frame`
- `entities_per_frame`

## Important Assumptions And Limitations

- The method is histogram-based and therefore depends on the chosen `bin_width`.
- Water density depends on the internal water-detection logic and cutoff.
- Surface-aware density depends on the completeness and confidence of the shared
  surface estimator, not merely on whether some scalar surface summary exists.
- Linear fallback should not be interpreted as a volumetric density.
- The method averages over frames and therefore removes time ordering.

## Preview Performance And Diagnostics

Density GUI setup reads HDF5 profile headers only. Sparse coordinate and value
datasets are loaded lazily for enabled species when a line or heatmap is first
rendered, and the resulting slice is reused for style-only preview updates. An
INFO message identifies the active species, projected axes, sparse nonzero-bin
count, geometry-group count, and elapsed preparation time. Cache hits are
DEBUG-only so ordinary plotting remains concise.

Range fields are blank when the complete dataset range is active; their
placeholders show the available limits. Only an explicitly narrowed bound
activates sparse-grid filtering. This keeps the default 1D preview on the
stored line profiles, while filtered and 2D views continue to use the exact
sparse-grid projection.

For a tilted prism whose selected surface-normal Cartesian axis is decoupled
from the in-plane lattice vectors, normalization is still exact: LiNaK clips
the in-plane polygon once per unique geometry and combines it with vectorized
normal-interval overlaps. General rotated/triclinic cells retain exact
polyhedral clipping with extent prefiltering. Neither path uses sampling or a
rectangular-cell approximation.

New symmetric sparse grids store aligned per-geometry top/bottom mass and
entity sums plus both surface offsets. Folded distance density is the arithmetic
mean of the two independently volume-normalized sides. A legacy symmetric grid
without this paired normalization data cannot safely reconstruct a distance
view; LiNaK asks for recomputation instead of silently applying one side's
offset.

## Related Documentation

- [Surface Estimation](surface-estimation.md)
- [Water Detection And Water Geometry](water-detection.md)
- [HDF5 Data Model And Metadata Conventions](hdf5-data-model.md)

## Derivation, units, and a numerical check

Integrating the microscopic mass field over bin $B_k$ gives
$M_{kt}=\sum_{i\in B_k}m_i$. Dividing by the bin's physical intersection volume
$v_{kt}$ and averaging valid frames gives

```{math}
:label: density-mass-formal
\rho_{m,k}=1.66053906660\,\left\langle\frac{M_{kt}\ [\mathrm{amu}]}{v_{kt}\ [\mathrm{Å^3}]}\right\rangle_t
\quad[\mathrm{g\,cm^{-3}}].
```

The factor follows from amu-to-grams and Å³-to-cm³. Number density in entities/nm³
is $1000\langle N_{kt}/v_{kt}\rangle_t$. A 100 Å³ bin containing two O atoms
of nominal mass 16 amu has approximately 0.53137 g/cm³ and 20 atoms/nm³.
A water COM contributes one molecule and the entire molecule's mass, not one
oxygen atom's mass.

For frames with one particle in volumes 100 and 200 Å³, the equal-frame mean
is 0.0075 particles/Å³, whereas dividing total counts by total volumes gives
0.0066667 particles/Å³. This is why variable geometry must be normalized before
the corresponding frame averaging. See [estimators](methods/conventions.md).

Without volume geometry, linear profiles divide by bin width instead. In
nearest-atom mode, the observable is explicitly a coordinate distribution with
mass in amu/Å rather than a volumetric density. These modes must not be relabeled
to compare magnitudes on the same axis.

For symmetric layouts, derive each side with its own normalization and form
the equal-interface mean. Raw sparse contributions support later filtering and
projection; a colored grid is not a sufficient replacement for those moments.
Uncertainty uses frame/block information, not Poisson errors from treating all
particles as independent. See [worked examples](examples/index.md),
[spatial mathematics](methods/spatial-operations.md), and
[statistical methods](methods/statistics.md).

Implementation: [density](../src/linak/analysis/density.py),
[sparse accumulators](../src/linak/analysis/density_sparse.py), and
[bin geometry](../src/linak/cell_geometry.py).
