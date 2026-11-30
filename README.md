# LiNaK

**LiNaK is currently still under active development. Any bugs, feedback, or feature requests are very welcome!**

LiNaK is a lightweight Python toolkit for molecular dynamics trajectory analysis. The package is designed for electrochemical systems (e.g. a Pt(111)-surface with an electrolyte of water and cations), but many features are general-purpose and applicable to other MD contexts as well. It combines trajectory analysis, HDF5-based data storage, plotting, and a few practical CP2K/LAMMPS utilities through a CLI and the LiNaK Studio desktop application.

<img src="assets/linak_gui_banner.svg" alt="LiNaK GUI banner" width="200">

Run `linak` to open **LiNaK Studio**, a tabbed application for inspecting trajectories and viewing computed results.
Open HDF5 files directly, keep recent-file paths, and save plot profiles in the results.
A portable Windows **LiNaK.exe** is also available through the [Windows build](docs/studio.md#portable-windows-application).

Use the command line for computation, conversion, and automated plotting:
- `linak compute`: generate LiNaK HDF5 analysis files
- `linak plot`: plot LiNaK density, RDF, position, coordination, potential, orientation, and temperature HDF5 files by auto-detecting the analysis from the HDF5 metadata
- `linak apply`: convert trajectories, apply PBC, or compress CP2K output files
- `linak hdf5` (`linak hd`, `linak h5`): inspect, combine, transform, and plot generic tabular HDF5 data

See the [Studio guide](docs/studio.md) for file opening, tabs, preferences, and Windows packaging.

Surface-aware analyses also support `--surface-distance-mode nearest-atom`: the
shortest three-dimensional periodic distance to an eligible substrate atom,
without selecting an exposed layer. Conversion can store this preference for
later analyses. Distance density views use mass/particle distributions per
angstrom rather than planar shell volumes. See the
[nearest-atom surface distance guide](docs/nearest_surface_distances.md) for
candidate selection, interface behavior, periodic geometry, and examples.

Supported inputs include:
- ASE-supported trajectory files (e.g. CP2K's `.xyz`, LAMMPS's `.dump`, etc.)
- LAMMPS and CP2K input scripts (`.lmp`, and `.inp`, respectively)
- CP2K Hartree cube files for potential analysis

LiNaK targets stable CPython **3.9 through 3.14**, including Python 3.9. GitHub CI
checks the supported versions on Linux, Windows and macOS. Future versions and
prereleases are not advertised as supported. LiNaK is licensed under **Apache-2.0**.

## Installation

Clone the repository:

```bash
git clone https://github.com/rskort/LiNaK.git
cd LiNaK
```

From the project root:

```bash
pip install .
```

Install development tools:

```bash
pip install -e .[dev]
```

## Quick Start

The recommended workflow for repeated analysis is to convert a raw trajectory
first. `linak apply convert` writes a `*.traj.h5` file that embeds cell,
timestep, fixed-atom, and surface-cache metadata so all later `linak compute`
commands can run faster and without re-reading the original text file.

Conversion reports elapsed times for reading, cell/selection preparation, surface-cache
construction, and HDF5 writing. Interactive terminals show byte/frame reading progress
and chunk-by-chunk writing progress; redirected logs contain plain stage messages.
Only the final output path goes to stdout. Surface caching remains enabled by default.

When working on **an HPC cluster**, it is recommended to convert the trajectory
on the cluster first and then copy the much smaller HDF5 file back to the local
machine for fast iteration with `linak compute` and `linak plot`.

```bash
linak apply convert traj.xyz
linak compute density LiNaK_outputs/traj.traj.h5
linak compute rdf LiNaK_outputs/traj.traj.h5 --species O H
linak compute coordination LiNaK_outputs/traj.traj.h5 --species O H --cutoff-from-rdf
linak compute position LiNaK_outputs/traj.traj.h5 --species O
linak compute orientation LiNaK_outputs/traj.traj.h5
linak plot LiNaK_outputs/traj.density.h5
linak plot LiNaK_outputs/traj.rdf.h5
```

You can also run `linak compute` directly on a raw trajectory without converting first:

```bash
linak compute density traj.xyz
linak plot LiNaK_outputs/traj.density.h5

linak compute density traj.xyz --species H2O --output water.density.h5
linak plot water.density.h5

linak compute position traj.xyz --species O
linak plot LiNaK_outputs/traj.position.h5
linak compute rdf traj.xyz --species O H
linak plot LiNaK_outputs/traj.rdf.h5
linak compute coordination traj.xyz --species O H --cutoff-from-rdf
linak plot LiNaK_outputs/traj.coordination.h5
linak compute orientation traj.xyz
linak plot LiNaK_outputs/traj.orientation.h5
```

Run `linak` to open Studio or `linak --help` for the full CLI overview.

Method documentation for the compute analyses lives under
[`docs/`](docs/README.md). Those notes explain
what each analysis actually computes, which assumptions are made, and what is
written into the HDF5 output.

Internally, the analysis layer now uses shared helper modules for common
analysis plumbing and surface estimation:
- `src/linak/analysis/common.py` for reusable species, cell, and HDF5 helpers
- `src/linak/analysis/surface.py` for the shared surface-reference estimator


Python API example:

```python
from linak.trajectory.io import read_trajectory
from linak.analysis.density import compute_density_profile

frames = read_trajectory("traj.xyz")
density = compute_density_profile(frames, species="O", axis="z", bin_width=0.1)

print(density.species, density.units, density.n_frames)
```

## CLI Overview

### `linak compute`

`compute` commands read trajectories or CP2K Hartree cube files and write
LiNaK HDF5 outputs.

Available analyses:
- `density`: 1D density profiles
- `position`: atom-resolved trajectories (`x`, `y`, `z`, and distance to surface) vs time
- `rdf`: radial distribution function
- `coordination`: continuous coordination number vs time and/or distance to surface
- `potential`: CP2K cSHE-related quantities from Hartree cube files
- `orientation`: H2O polar and azimuthal orientation profiles vs distance to surface
- `temperature`: CP2K kind/thermal-region temperatures or kinetic temperatures from velocity XYZ

Examples:

```bash
linak compute density traj.xyz
linak compute density traj.xyz --species H2O --axis z --bin-width 0.1
linak compute position traj.xyz --species O --axis z
linak compute rdf traj.xyz --species O H --bin-width 0.05
linak compute coordination traj.xyz --species O H --cutoff-from-rdf
linak compute orientation traj.xyz
linak compute temperature run-1.temp
linak compute temperature run-vel-1.xyz --input input.inp
linak compute potential -f run1/*-v_hartree-1_0.cube run2/*-v_hartree-1_0.cube --output potentials.potential.h5
```

### `linak plot`

The `plot` command reads LiNaK analysis HDF5 files and auto-detects whether the
file contains density, RDF, position, coordination, potential, orientation, or temperature data.

Examples:

```bash
linak plot traj.density.h5
linak plot -f run1.density.h5 run2.density.h5
linak plot traj.position.h5
linak plot traj.rdf.h5
linak plot traj.coordination.h5
linak plot traj.orientation.h5
linak plot potentials.h5
linak plot run.temperature.h5
```

When `linak plot` cannot detect a supported LiNaK analysis in the HDF5 file, it
falls back to generic HDF5 plotting via `linak hdf5 plot`.

When interactive plotting is available, `linak plot` opens the LiNaK Studio GUI
by default. The GUI provides a live preview plus analysis-aware controls,
allowing you to control options for analysis alongside the usual figure, axis,
legend, series, and export settings.

Studio opens before loading plot arrays or preparing combined files. Its loading
area shows progress, elapsed time, and cancellation; preparation errors offer
Retry and Details. See [Studio startup and diagnostics](docs/studio-startup.md).

Potential HDF5 files open in the same Studio. The default potential plot shows
the stored `Water bulk`, `Fermi`, and `cSHE` series against `Record ID`, and
each series can optionally add a linear-fit overlay from `Layers > Plot Layers`.

The current Studio layout is organized as:
- `Profiles`
- `Data`
- `Layers`
- `Figure`
- `Advanced`

Named plot profiles are stored inside the HDF5 file. The `Profiles` page is
used to select, save, duplicate, rename, delete, import, and export those
profiles. Figure export lives with the preview controls.

`Layers` controls the plotted series themselves: visibility, labels, copies,
normalization, uncertainty, fits, cumulative averages, integration, and
other per-layer display settings. Species checkboxes control the visibility of
their member trajectories. Custom aggregation groups are not supported.

`Layers > Annotations` controls figure-level overlays such as text labels, guide lines,
and arrows. These are stored in the plot profile, rendered in the live preview,
and exported with the figure.

The preview pane can also be detached into a separate live-updating window when
you want to move the figure to another monitor while keeping the editor open.

For RDF and coordination HDF5 files, `Data > Profile Selection` filters which
stored profile(s) are loaded from the HDF5. When multiple stored species
combinations exist, the GUI offers dropdowns built from the available metadata
instead of requiring free-text entry.

<img src="assets/screenshot_gui.png" alt="LiNaK Studio GUI screenshot" width="1000">

### `linak apply`

Available apply commands:
- `convert`: convert a trajectory into LiNaK trajectory HDF5 (`*.traj.h5`)
- `pbc`: wrap atom positions into a periodic cell, including tilted triclinic cells
- `compress`: extract structured files from one CP2K `.out` file

Examples:

```bash
linak apply convert traj.xyz
linak apply convert traj.xyz --input input.inp
linak apply pbc pos.xyz --cell 17.887 15.491 59.671
linak apply pbc pos.xyz --cell 13.859251 10.7354 40.7792 --cell-angles 90 90 97.4176
linak apply compress /path/to/output.out
```

Converted `*.traj.h5` files are LiNaK's canonical preprocessed trajectory
format. They store exact frame counts plus any simulation metadata LiNaK can
resolve at conversion time, including the full cell matrix, lengths, angles,
origin, periodic boundary flags, timestep/stride, and
fixed-atom constraints when the input declares them. When a valid cell is
available, conversion also writes PBC-wrapped coordinates and marks that
preprocessing in the trajectory metadata. Conversion always attempts to cache
the default frame-wise surface reference (`z`, `auto`, automatic surface
elements); later surface-aware `compute` commands reuse that cache when their
surface settings match and recompute only when the user requests different
settings.

Later `compute` commands prefer explicit CLI overrides first, then stored
trajectory-HDF5 metadata, then explicit/auto-detected simulation inputs.

LiNaK validates each analysis's current HDF5 schema: v2 for density, position,
coordination and orientation; v3 for potential tables; v1 for RDF and temperature. Unsupported schemas
or missing required metadata produce a recomputation error before payload
loading. Existing files are never automatically rewritten or deleted.

### `linak hdf5`

The `hdf5` command group works with generic tabular HDF5 data. It supports:
- `info`, `preview`, `get`
- `sort`, `filter`, `dedupe`
- `combine` for LiNaK density/RDF/position/coordination/temperature HDF5 files
- `plot` for generic column-based plotting
- `plot-settings` for persisted plot profiles stored inside HDF5 files

Examples:

```bash
linak hdf5 info density.h5
linak hdf5 combine -f run1.density.h5 run2.density.h5
linak hdf5 plot table.h5 --kind line --x time_ps --y temperature_K
```

Many `linak hdf5` commands are semi-interactive: if required columns or options
are omitted, LiNaK can prompt with available choices.

## Analysis Notes

LiNaK supports both slab/vacuum trajectories and periodic two-interface cells
with liquid on both metal faces. Use
`--surface-layout auto|single-top|single-bottom|symmetric`; `auto` is the CLI
and Studio default. Symmetric plots default to the equal-weight folded mean.
Automatic selection uses persistent water contact within 6 Å of each complete
substrate face, including fixed layers for layout geometry; it does not classify
distant water by which side of a periodic coordinate cut it occupies. See the
[surface estimation guide](docs/surface-estimation.md) for thresholds and cache behavior.
Use `--interface-view full|top|bottom|folded|all` to select the complete
unfolded cell, the positive-axis interface, the negative-axis interface, the
combined interfaces, or a three-curve interface comparison. The Studio exposes
the same choices as **Full cell (unfolded)**, **Positive-axis interface (+Z)**,
**Negative-axis interface (−Z)**, **Combined interfaces (folded mean)**, and
**Compare interface curves**; the axis letter follows the selected surface
axis. Comparison is a 1D-only view. The independent
`--surface-mode auto|layered|rough` option still selects the plane estimator.
The Studio presents this Surface representation selector only for a resolved
symmetric layout. For a single interface, the slab interior is signed negative
while the complete outward liquid/vacuum region remains positive across the
periodic cell boundary.

Detailed method notes:

- [Density](docs/density.md)
- [Position](docs/position.md)
- [RDF](docs/rdf.md)
- [Coordination](docs/coordination.md)
- [Potential](docs/potential.md)
- [Orientation](docs/orientation.md)
- [Temperature](docs/temperature.md)
- [Surface Estimation](docs/surface-estimation.md)
- [Water Detection And Water Geometry](docs/water-detection.md)
- [HDF5 Data Model And Metadata Conventions](docs/hdf5-data-model.md)

### Performance and storage controls

All compute commands choose worker counts automatically from the available
CPUs, workload and memory budget. Use `--threads 1` for serial execution or
`--threads N` to set an explicit worker limit; `--memory-budget-mib N` controls
working memory. Routine worker details appear only at `--log-level DEBUG`.
See [Automatic compute parallelism](docs/compute-parallelism.md).

Analysis and conversion HDF5 output defaults to `--hdf5-compression fast`
(LZF + shuffle). Use `balanced` for gzip level 4 or `none` when local I/O speed
matters more than file size. Files record both the compression choice and the
fixed `mixed-v1` precision policy.

Density, position, and coordination CLI commands support
`--trajectory-execution {auto,eager,stream}`. The default, `eager`, loads the
trajectory once and reuses it in memory across analysis passes. Explicit `stream`
limits input memory but rereads trajectory data on each pass. Explicit `auto`
selects this multi-pass streaming when estimated trajectory materialization
reaches `--stream-threshold-mib 256`. `--chunk-target-mib 64` controls input chunks and the threshold for
file-backed output matrices. Raw text/LAMMPS sources are incrementally spooled
under `--temporary-directory` (or `LINAK_TEMP_DIR`) and cleaned after the run;
only marked, current-user stale stores with dead owner processes are recovered.

`--memory-budget-mib` (or `LINAK_MEMORY_BUDGET_MIB`) overrides automatic
resource budgeting for RDF, potential, and orientation. GUI preview and exact
geometry caches share a byte-aware 512 MiB budget, configurable through the GUI
Advanced page or `LINAK_CACHE_BUDGET_MIB`; **Clear preview cache** releases only
in-memory caches and never removes analysis or conversion files.

O/H-aware density, position, and orientation calculations accept
`--oh-topology-backend {auto,ckdtree,ase}`. `auto` uses exact-distance-checked
cKDTree paths for supported orthorhombic/triclinic geometry and otherwise falls
back to ASE.

### Density

`linak compute density` supports:
- `--species O`: one element
- `--species H2O`: molecular water density
- `--species all`: elemental, grouped raw-label, and active O/H molecular profiles in one HDF5 file
- `--species mol:OH` (or `mol:H2O`, `mol:H3O`, `mol:H`, `mol:O`): a molecular selection

Cell handling for density:
- first use `--cell A B C` if provided
- then use metadata embedded in a converted `*.traj.h5` when available
- then use `--input` / `--cp2k-input` / `--lammps-input` if provided
- otherwise auto-detect a single `.inp` or `.lmp` next to the trajectory
- if no periodic cell can be resolved, LiNaK falls back to a linear density profile

Density units depend on whether a usable periodic cell is available:
- mass density: `g/Angstrom` (linear) or `g/cm^3` (volumetric)
- number density: `atom/Angstrom` (linear) or `atom/nm^3` (volumetric)

Surface-aware density profiles support `--surface-mode {auto,layered,rough}`:
- `auto` (recommended default): LiNaK inspects the structure and chooses a suitable surface reference automatically.
- `layered` (recommended for flat crystalline slabs, especially metal surfaces): LiNaK identifies the top surface layer and uses its mean height as the reference plane.
- `rough` (recommended for non-flat, reconstructed, or disordered surfaces): LiNaK tracks low-mobility surface atoms frame by frame and uses their mean position as a rough surface reference.

In all surface-aware modes, the atom-surface distance used for the density profile is computed frame by frame: LiNaK finds the surface position in one frame, shifts the atoms in that frame relative to it, and then repeats this for the next frame. The single stored `surface_position` in the HDF5 output is only a summary over those frame-wise references, not the one value used for all frames.

Use `--surface-elements` when LiNaK should only use specific atoms for surface detection, for example the metal atoms of a slab and not mobile water or ions near the interface. Generally, the automatic detection should do this correctly, but `--surface-elements` can be used to override that if needed.

### RDF

`linak compute rdf` supports repeatable `--species A B`, `--r-max`,
`--bin-width`, and `--threads`. For example, `--species O H --species Pt O`
computes two pairs in one run. Reversed RDF pairs are deduplicated. Dynamic
molecular selectors include `mol:H`, `mol:O`, `mol:OH`, `mol:H2O`, and
`mol:H3O`; distances use molecular centers of mass and exclude pairs sharing
member atoms. See [RDF selection](docs/rdf.md).
RDF requires a usable cell volume, taken from
explicit `--cell` first, then converted trajectory-HDF5 metadata, then
simulation-input resolution, then any usable cell already embedded in the
loaded trajectory frames.

### Coordination

`linak compute coordination` stores one continuous coordination-number value per
selected species-`a` atom and frame together with that atom's distance to the
surface:
- `distance_to_surface_A[T, N_a]`
- `coordination_number[T, N_a]`
- time axes (`frame`, `step`, `time_fs`, `time_ps`)

Cutoff selection for coordination supports:
- `--cutoff 3.2`: explicit cutoff in Angstrom
- `--cutoff-rdf ref_rdf.h5`: determine the cutoff from an existing RDF HDF5
- `--cutoff-from-rdf`: determine the cutoff automatically from a sampled RDF

Continuous CN uses a cosine taper around the cutoff controlled by
`--cutoff-smoothing-width` so atoms just outside the cutoff contribute less
instead of causing hard integer jumps.

When the cutoff is derived from RDF data, LiNaK samples random frame batches and
accumulates them into one convergence RDF. LiNaK then determines the first
minimum after the first RDF peak from the smoothed curve. The sampled reference
RDF is stored inside the coordination HDF5, and LiNaK also writes a diagnostic
PNG showing the raw RDF, the smoothed RDF, and the selected minimum.

### Position

`linak compute position` stores atom-resolved trajectories for each selected species:
- Cartesian coordinates `x`, `y`, `z` for every selected atom and frame
- distance to the detected surface (default: `z`-surface) for every selected atom and frame
- time axes (`frame`, `step`, `time_fs`, `time_ps`)

By default, position coordinates written to HDF5 are PBC-corrected in memory (wrapped into
the resolved periodic cell when available). Source trajectory files are not modified.

Species selection for position:
- `--species O`: one species
- `--species all` (also used when omitted): elemental, stored raw-label, and active
  O/H molecular profiles in one `.position.h5` file
- `--species mol:H2O`: track molecular centers of mass by their oxygen anchors

Repeated compatible runs merge profiles into the same position file; incompatible
sources or geometry receive a numbered filename. See [Position](docs/position.md).

Surface handling for position uses the same logic as density (`--surface-layout`,
`--surface-mode`, `--surface-elements`, `--include-fixed-surface-atoms`). Positive
and negative interfaces use their respective outward distances; symmetric
combined views fold the two sides. Full-cell views retain raw Cartesian coordinates.

Position plotting views:

- `--view-type 1d-line --y-quantity distance`: distance to the surface versus time.
- `--view-type 1d-line --y-quantity x` (or `y`/`z`): Cartesian position versus time.
- `--view-type 2d-heatmap`: configurable 2D trajectory projection.
  - Select axes with `--heatmap-x` and `--heatmap-y`.
  - Select the color/filter quantity with `--heatmap-value`.
  - Use `--heatmap-render-mode color-scale` for a continuous colormap, or
    `source-colors` for editable categorical layers.
  - Restrict values with `--heatmap-filter-min` and `--heatmap-filter-max`.
  - PBC boundary jumps are rendered without artificial cross-box connector lines.

In the interactive GUI, the same projection is available through `View type =
2D Heatmap`. `Color mode = Continuous quantity` can color X/Y trajectories by
distance, time, or another stored quantity. `Color mode = Species / layer`
uses editable categorical layer colors and a legend. A position file computed
for one species contains only that species; use `--species all` (or compatible
multiple position sources) when comparing several species.

### Potential

`linak compute potential` is CP2K-focused. For each Hartree cube file, LiNaK:
- associates each snapshot with its own CP2K Fermi energy or an explicit `--fermi-map`
- selects a persistent water-reference window from substrate geometry and water density, then independently validates its gradient and spatial variation
- never reduces requested padding; `--bulk-window` instead selects an explicit fixed Cartesian window
- reports `electrode_cshe_ev = water_bulk_potential_ev - efermi_ev - 0.65` by default
- records rejected candidates and saves a diagnostic figure with window sensitivity


Output behaviour for `compute potential`:
- appends to an existing compatible HDF5 file by default
- skips sources already present in that HDF5 file
- rejects incompatible schemas or changed reference definitions; use a separate output or explicit `--overwrite`
- writes rows incrementally so partial progress is retained if a later source fails

Use `--strict` when a failed or incomplete source should cause a non-zero exit code.

### Orientation

`linak compute orientation` computes H2O polar and azimuthal orientation
statistics binned by distance to the detected surface. For each water molecule
in each frame, LiNaK stores:

- `cos_polar_mean`: mean cosine of the angle between the water bisector and the
  surface-normal reference axis, binned by distance to surface
- `cos_azimuthal_mean`: mean cosine of the in-plane molecular plane orientation
- density-weighted variants of both (`cos_polar_density`, `cos_azimuthal_density`)
- 2D `heatmap_polar` and `heatmap_azimuthal` arrays over distance and cosine bins

Orientation uses the same surface estimator as density, position, and
coordination. When a trusted frame-wise surface reference is available, distances
are surface-relative; otherwise the raw axis coordinate is used.
For symmetric cells, interface plots measure polar orientation against each
side's outward normal. Full-cell plots instead retain the laboratory `+axis`
normal, so the negative-axis half is not sign-flipped.

Surface options shared with density (`--surface-mode`, `--surface-elements`,
`--include-fixed-surface-atoms`, `--rough-surface-envelope`) and `--bin-width`,
`--angle-bins`, `--axis`, and `--reference-axis` are all supported.

```bash
linak compute orientation traj.xyz
linak compute orientation LiNaK_outputs/traj.traj.h5 --axis z --reference-axis z --bin-width 0.05
linak plot traj.orientation.h5
linak plot traj.orientation.h5 --view-type 2d-heatmap --angle polar
```

### Temperature

`linak compute temperature` supports CP2K `.temp`, `.tregion`, and `*-vel-*.xyz`
velocity files. `.temp` inputs become per-element/kind temperature series;
`.tregion` inputs become thermal-region series. Velocity XYZ inputs recompute
kinetic temperatures and default to per-element plus per-region output when
region metadata can be resolved from `--input` or sibling `input.inp`.

Velocity XYZ values are interpreted as CP2K atomic velocity units by default.
Use `--velocity-unit angstrom/fs` for files stored in Angstrom/fs and
`--remove-com` when the center-of-mass velocity should be removed for each
selection. Outputs store `temperature_K` against `time_ps`/`time_fs` and keep
the resolved element, region, region composition, atom indices, CP2K `LIST`,
target temperature, velocity unit, and DOF mode in profile metadata. Region
names remain raw CP2K/logical identifiers, while plotted labels include
composition when known, for example `Region 2 [O215 H430]`.

```bash
linak compute temperature run-1.temp
linak compute temperature run-1.tregion --input input.inp
linak compute temperature run-vel-1.xyz --input input.inp
linak plot run.temperature.h5
```

All file extensions are invariant when resolving name collisions. Put `_1`,
`_2`, etc. before the **first dot**: `run.part.rdf.h5` becomes
`run_1.part.rdf.h5`. This also applies to non-HDF5 and unknown compound extensions.
Put qualifiers in the base name: use `traj-all.position.h5` or
`traj_1.density.h5`, never `traj.position-all.h5` or
`traj.density_1.h5`. Custom compute outputs are normalized to the analysis
ending, such as `.position.h5`, `.density.h5`, or `.rdf.h5`.

## Plotting and Plot Studio

For `linak plot`, the interactive Plot Studio is the default
when interactive plotting is enabled and the optional GUI dependency is
installed. Use:
- `--no-gui` for direct Matplotlib rendering
- `--no-show` for batch-style runs
- `--backend` to request a specific interactive Matplotlib backend (default is `QtAgg`, but it falls back to the best available backend if that one is not installed)

The easiest, and recommended method to change plot styles is to use the interactive controls in Plot Studio. For more advanced users, or when using `--no-gui`, LiNaK supports a wide range of CLI options to customize plot styles and settings.

Studio previews adapt drawing detail to the visible screen while retaining
full-resolution calculations and exports. Zooming refines curves and heatmaps;
large position plots keep their saved selections and bin sizes. See
[Studio preview performance](docs/studio-performance.md) for rendering and cache behavior.

`linak plot <analysis-file>.h5 -h` is also analysis-aware: when the input HDF5
cleanly resolves to one LiNaK analysis, the help view shows the shared plot
options plus only that analysis' option group. Plain `linak plot --help`
remains the full generic help view.

When multiple LiNaK HDF5 sources are plotted together, LiNaK combines the data
into a temporary or saved combined HDF5 and starts from default plot settings
rather than inheriting saved plot profiles from one input file.

For position plots specifically, `--time-section-width` can be used to
aggregate points into larger time sections for display (plot-only, source HDF5
unchanged). This applies to 1D time-axis views; 2D projections ignore time sectioning.

For very large interactive position plots, LiNaK applies a GUI complexity guard
before opening the Studio. The most practical ways to reduce the interactive
load are:

- switch to `--view-type 2d-heatmap`
- narrow the visible values with `--heatmap-filter-min` / `--heatmap-filter-max`
- use `--no-gui` for direct non-interactive rendering
- use `--force-gui` only when you explicitly want to bypass the guard

Shared style controls include:
- `--figsize WIDTH HEIGHT`
- `--dpi`
- `--font-family`
- `--title-font-size`, `--label-font-size`, `--tick-font-size`
- `--line-width`, `--line-color`, `--line-colors`
- `--grid`, `--ticks`, `--markers`
- axis limits, scales, ticks, legend controls, and custom labels

Plot settings can be persisted inside HDF5 files and reused across sessions.
Use `linak hdf5 plot-settings` to inspect, edit, copy, import, or export those
saved plot profiles. Named profiles are supported per analysis key, and
`linak plot --settings-profile NAME` loads a specific saved profile instead of
the active one.

## Apply Commands

### `linak apply pbc`

PBC wrapping resolves the cell in this order:
1. `--cell A B C`, optionally with `--cell-angles ALPHA BETA GAMMA` in degrees
2. `--input` / `--cp2k-input` / `--lammps-input`
3. auto-detect a single `.inp` or `.lmp` in the output directory

If the trajectory file itself already contains a usable periodic cell, LiNaK uses that
without requiring an external input file.

Lengths without `--cell-angles` retain the historical 90°/90°/90° default. LiNaK
uses ASE's row-vector cell convention and wraps through fractional coordinates, so
tilted and rotated cells retain their orientation and origin. Analysis axes and
plot coordinates remain Cartesian x/y/z; their bounds include all eight cell
vertices and can therefore start below zero. CP2K `ABC` plus
`ALPHA_BETA_GAMMA`, explicit CP2K A/B/C vectors, and LAMMPS triclinic boxes are
preserved through trajectory conversion and HDF5 storage. Older files containing
only three cell lengths continue to load as orthorhombic cells.

Add `--keep-molecules` to reconstruct detected OH/H2O/H3O molecules across periodic
boundaries and wrap each molecule by its mass-weighted center of mass. Its atoms
move together and may extend outside the cell. Other atoms wrap individually.
Molecular membership is resolved per frame using LiNaK's existing O/H topology
(default 1.27 Angstrom cutoff); ambiguous or unclassified atoms wrap individually.
The default remains atom-wise wrapping.

Examples:

```bash
linak apply pbc pos.xyz --keep-molecules
linak apply pbc pos.xyz --input input.inp --output wrapped.xyz
linak apply pbc pos.xyz --cell 13.859251 10.7354 40.7792 --cell-angles 90 90 97.4176
linak apply pbc pos.xyz --overwrite
```

### `linak apply compress`

`linak apply compress` extracts structured analysis files from one CP2K output
and then moves the raw `.out` file into a backup directory.

By default it creates:
- an output directory named after the input stem (auto-suffixed if needed)
- `README.txt`, `manifest.json`, `summary.txt`, `backup_info.txt`, CSV extracts, and text summaries
- a hidden backup directory `.linak_backups/` next to the input
- a sidecar `<backup-file>.meta.json` describing backup linkage

Useful options:
- `--backup-dir /path/to/backups`
- `--drop <section> [<section> ...]`

## Shared CLI Features

All executable subcommands support:
- `--dry-run` / `-n`
- `--log-level {DEBUG,INFO,WARNING,ERROR}`
- `--log-file <path>`

Additional shared behavior:
- default generated HDF5 outputs are written under `LiNaK_outputs`
- use `-o/--output` (alias `--save-data` on compute commands) to override output paths
- use `-f/--files` when passing multiple input files; it also works for a single file
- LiNaK records resolved cell and timestep provenance in HDF5 metadata where applicable
- when available metadata sources disagree, LiNaK logs a warning instead of silently picking one without notice

At INFO level, conversion and trajectory-analysis commands print one concise
cell-geometry line (orthorhombic, supported tilted prism, unsupported general
triclinic/rotated, or invalid/unavailable) and one consolidated surface-layout
line. The latter makes `auto -> symmetric`, single-side selection, cache reuse,
and raw-axis fallback explicit. Use `--log-level DEBUG` for full matrices,
per-source provenance, estimator methods, and normalization backend details.

Density previews are metadata-only until an enabled sparse-grid series is
rendered. Exact tilted-prism projections reuse in-plane intersection work and
vectorize the surface-normal overlap, so non-orthorhombic X/distance maps scale
with unique geometry and bins rather than frames times bins.

## Development

```bash
python dev.py ruff check .
python dev.py ruff format --check .
python dev.py mypy src tests
python dev.py pytest -q
```

Development commands use the disposable `.tmp/` directory for pytest files,
preferences and logs, Python bytecode, Ruff/mypy caches, Matplotlib settings,
installer caches, and subprocess scratch files. You can delete the entire folder
when tests and builds have stopped; the next command recreates it. Use the
`dev.py` launcher to include caches created before pytest loads its configuration:

```bash
python dev.py pip install -e ".[dev]" build twine
python dev.py build
python dev.py --script packaging/windows/build.py
```

Pytest, Ruff, and mypy also default to `.tmp/` when invoked directly. Temporary
build intermediates go there; `dist/` contains completed distribution artifacts.
The virtual environment, installed package metadata, source data, and analysis
results are kept outside the disposable folder. Avoid overriding `--basetemp`
or cache paths with locations outside `.tmp/`.

## Contributing
Contributions are always welcome! Please open an issue or submit a pull request on GitHub.

When contributing code, please follow the existing style and conventions as much as possible. The project uses `ruff` for linting and formatting, so running `ruff check .` and `ruff format --check .` before submitting can help ensure consistency.

You can also request additions or changes by sending me an email at <r.s.kort@lic.leidenuniv.nl>.
