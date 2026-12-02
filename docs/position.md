# Position

## Symmetric Cells

Studio's **Surface representation → Align interfaces…** can register the
negative interface's lateral coordinates against the positive interface in
spatial projections. The feature requires newly computed results and preserves
the original coordinates. See [Interface alignment](interface-alignment.md).

Position v2 keeps `distance_to_surface_A` as folded outward distance and adds
`distance_to_top_surface_A`, `distance_to_bottom_surface_A`, and
`interface_side` (`-1` bottom, `0` tie, `+1` top). Plotting and filtering use
side masks; the trajectory is not duplicated.

`interface_view=all` overlays folded, top, and bottom line series. Side views
mask every opposing-side coordinate, not only the distance column.
`interface_view=full` maps the distance role to the stored raw coordinate on
the selected surface axis and leaves both sides and the slab region unmasked.
The Studio labels these representations **Full cell (unfolded)**,
**Positive-axis interface**, **Negative-axis interface**, **Combined interfaces
(folded mean)**, and **Compare interface curves**.

`linak compute position` stores atom-resolved trajectories for selected species.
Unlike density or RDF, this analysis preserves per-atom and per-frame structure.

Position output filenames always end in `.position.h5` (or
`.position.hdf5`). Any qualifier belongs before that compound ending, for
example `Pt111_Cs1_Z10-all.position.h5`.

## What Is Being Computed

For each selected atom and each frame, LiNaK stores:

- `x_A`
- `y_A`
- `z_A`
- `distance_to_surface_A`

The arrays are shaped as:

- rows: frames
- columns: tracked atoms

This is therefore an atom-resolved time series, not an averaged profile.

## Atom Identity Requirements

Position tracking assumes a stable atom layout across the trajectory:

- same number of atoms in every frame
- same atom ordering in every frame
- same chemical-symbol layout in every frame

LiNaK validates this before computing the result. If the trajectory changes atom
count or atom ordering, the analysis stops with an error rather than silently
mixing atom identities.

## Species Selection

If a specific species is requested, LiNaK identifies the indices of that
species in the reference layout and tracks those exact columns throughout the
trajectory.

Use `--species all` (the default when omitted) to store elemental, grouped raw-label,
and active O/H molecular selections together in one position file.
`--species elements` restricts this to elements; `--species molecules` selects molecular
profiles. Explicit selectors include `element:O`, `species:Ow`, and `mol:H2O`.

Molecular profiles track PBC-aware centers of mass using oxygen anchors
(hydrogen anchors for `mol:H`). A column is `NaN` while its anchor is outside
the selected molecular class. `atom_indices` identifies anchors in these files.
The O/H classifier runs per frame; `--oh-cutoff` and `--oh-topology-backend`
control its definition.

Compatible repeated computations merge species/axis profiles into the same
`.position.h5` file and update matching profiles while preserving saved plot
settings. Incompatible sources, frame/time grids, cell geometry, or surface
settings produce a numbered file instead.

## Coordinate Handling

When a usable periodic cell is available, LiNaK stores PBC-corrected
(wrapped) Cartesian coordinates. The source trajectory files are not modified.
When no usable cell is available, LiNaK stores the raw Cartesian coordinates
directly from the trajectory. In both cases the stored arrays are:

- `x_A`
- `y_A`
- `z_A`

It also computes a fourth coordinate-like quantity,
`distance_to_surface_A`, based on the selected analysis axis.

## Surface Distance Logic

In plane mode, LiNaK estimates a frame-wise reference using the same machinery
as density and coordination. Distances use the canonical periodic slab image:
`q - q_top` for the positive interface and `q_bottom - q` for the negative
interface. Symmetric folded views retain outward distances and side assignments.
See [Surface Estimation](surface-estimation.md).

With `--surface-distance-mode nearest-atom`, the stored distance is instead the
nonnegative minimum-image distance to an eligible substrate atom. Molecular
selections use their centers of mass. See [Nearest-atom surface distances](nearest_surface_distances.md).

If frame-wise alignment is not available, LiNaK still fills
`distance_to_surface_A`, but with the raw axis coordinate instead. In that case
it marks the profile as:

- `coordinate_mode = "axis"`

When the true frame-wise surface distance is available, LiNaK sets:

- `coordinate_mode = "distance"`

This distinction matters. The dataset name `distance_to_surface_A` remains the
same in both cases, but its semantics depend on `coordinate_mode`.

## Time Axes

LiNaK stores four time-like axes:

- `frame_index`
- `step`
- `time_fs`
- `time_ps`

`step` is taken from frame metadata when available. If no usable step metadata
is found, LiNaK falls back to the frame index.

`time_fs` and `time_ps` are generated from the resolved timestep.

In the current implementation:

- `time_fs(frame) = frame_index * timestep_fs`
- `time_ps(frame) = time_fs / 1000`

## What Gets Stored

The position HDF5 profile stores:

- `atom_indices`
- `frame_index`
- `step`
- `time_fs`
- `time_ps`
- `x_A`
- `y_A`
- `z_A`
- `distance_to_surface_A`
- optionally `surface_position_per_frame_A`

and metadata such as:

- `analysis = position`
- `species`
- `axis`
- `n_frames`
- `n_atoms`
- `coordinate_mode`
- optional `surface_position`
- optional `surface_position_std`
- optional `cell_lengths_angstrom`

## Why This Analysis Exists

The position analysis is the shared atom-tracking backbone for several other
features:

- direct time-vs-position plotting
- configurable 2D trajectory projection plotting
- coordination as a function of time and distance to surface

In particular, the coordination workflow reuses the atom tracking and
surface-distance logic produced here.

## Important Assumptions And Limitations

- Atom identity must remain stable across the entire trajectory.
- The result stores per-atom matrices, so file sizes can grow quickly for large
  systems or long trajectories.
- `distance_to_surface_A` must be interpreted together with `coordinate_mode`.
- Surface-aware output quality depends on the success of the surface estimator.

## Plotting Notes

The stored position profile can be plotted in two broad ways:

- 1D time-based components such as `distance`, `x`, `y`, and `z`
- `--view-type 2d-heatmap` for a configurable trajectory projection

The 2D projection plot is a plot-only view built from the stored matrices. It
does not change the HDF5 data model. The projection view lets the user choose:

- which stored quantity is used on the X axis
- which stored quantity is used on the Y axis
- which quantity drives the colormap or value filter
- whether rendering uses one colormap-driven overlay (`color-scale`) or one
  normal layer per tracked atom (`source-colors`)

Projection value filters are pointwise masks on the chosen value quantity.
Hidden points do not get bridged by artificial connector lines.

In the interactive plotting GUI, select `2D Heatmap` as the view type and then
choose the X-axis and Y-axis quantities. The color mode controls how trajectories
are distinguished:

- `Continuous quantity` colors trajectory segments by any stored coordinate or
  time quantity, including distance to the surface and time.
- `Species / layer` assigns editable categorical colors to tracked trajectories
  under species headings.
  Colors, visibility, labels, and legend participation can then be edited in the
  Layers panel.

The Figure panel exposes colormap, color limits, logarithmic scaling, colorbar
controls, and a uniform `Trajectory line width` under Heatmap rendering for
continuous-color views. These settings are saved with the position plot
profile. Continuous trajectories are rendered as strokes; point markers appear
only for isolated samples that cannot form a line segment.

In categorical mode, the Layers list groups trajectories by species. Search by
species, atom ID, or source with **Filter list**. **Show matches** isolates the
matches; **Hide matches** hides them. **Isolate** shows one selected trajectory,
and **Apply this style to species** copies its appearance to its species without
changing labels or visibility. These changes support Undo.

A file computed with `--species Cs` contains only the Cs profile. To compare
categorical colors for several species in one GUI session, compute a position
file containing those species (for example with `--species all`) or plot
compatible position HDF5 sources together.

## Related Documentation

- [Surface Estimation](surface-estimation.md)
- [HDF5 Data Model And Metadata Conventions](hdf5-data-model.md)

## Mathematical coordinate definitions

The output matrices have one row per retained frame and one column per tracked
identity. Cartesian components are selected from the appropriate periodic
representatives. A trusted positive-side scalar plane gives
$d_{it}=x_{it}-s_t$; a negative-side outward convention reverses the signed
normal direction. Periodic layout logic determines the canonical slab/fluid
image, so naive subtraction of a wrapped coordinate and a mean plane can be
wrong at the cell cut.

Nearest-atom distance instead uses

```{math}
:label: position-nearest
d_{it}=\min_{j\in\mathrm{substrate}_t}
\|\operatorname{MIC}(\mathbf R_{it}-\mathbf r_{jt})\|.
```

This is nonnegative, three-dimensional, and includes all eligible substrate
atoms rather than only an exposed atomic plane. A molecular $\mathbf R$ is a
mass-weighted periodic COM. Missing class membership remains NaN under that
anchor's identity, not a zero-valued point.

For a regular sequence with 2.5 fs between saved frames, frame indices 0, 1, 2
map to 0, 2.5, 5 fs, or 0, 0.0025, 0.005 ps on a newly indexed time axis.
These are not necessarily original MD step numbers. A wrapped X sequence
9.9, 0.1 in a 10 Å period has a short MIC displacement of +0.2 Å but a raw
coordinate difference of -9.8 Å. A time-coordinate plot is not automatically
an unwrapped displacement trajectory or an MSD calculation.

Projections reuse stored/derived coordinates and pointwise filters. They do
not estimate an occupation probability merely by drawing more densely sampled
paths. Averaging an entity over a time window is a separate estimator whose
uncertainty must retain temporal dependence. See
[geometry](methods/geometry.md), [selections and time](manual/selections.md),
and [worked examples](examples/index.md).

Implementation: [position tracking](../src/linak/analysis/position.py).
