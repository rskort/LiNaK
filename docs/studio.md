# LiNaK Studio

Studio opens LiNaK trajectories and computed results directly. There are no project directories,
manifests, imported-file copies, or computation queues.

## Open the application

With LiNaK installed, run:

```console
linak
```

On Windows, `LiNaK` works with the same installed command. You can also pass
result paths directly, or keep using the plotting commands:

```console
linak traj.density.h5 traj.position.h5
linak traj.traj.h5
linak plot traj.orientation.h5
```

Use **Open Files** (Ctrl+O), select a recent file, or drop files into the
window. Each selected file opens in a separate tab. Opening the same file again
selects its existing tab. Studio supports density, position, RDF, coordination,
potential, orientation, and temperature results, detected from HDF5 metadata.
Converted LiNaK trajectories (`*.traj.h5`) open in trajectory tabs. Detection
uses the file's HDF5 format metadata, so a trajectory need not use that filename.
Raw XYZ/dump inputs and arbitrary HDF5 tables remain outside this viewer.
Terminal computation commands remain available through `linak --help`.

The menu bar contains **File**, **View**, **Settings…**, and **Help**. Save Profile
is under File; Detach/Dock Preview is under View. Settings opens directly from
the menu bar or Ctrl+,. The figure toolbar retains its pan, zoom, and export tools.

With no files open, Studio shows a start screen with one Open Files action
and optional recent files. Opening a result replaces that screen with file tabs.
There is no permanent Home tab. Recent rows show a filename and compact folder
name, with the full path in a tooltip. Click or press Enter to open a row;
right-click it to remove it from history. Clear History is under File → Open Recent.

The existing `linak plot --files ...` workflow opens a combined plot in one tab.
Selecting several files in the application opens independent tabs instead.
Plotting-option and combined-plot requests accept computed results only.

For loading progress, cancellation, retries, and diagnostics, see
[Opening results in Studio](studio-startup.md). Preview and export rendering
are described in [Studio preview performance](studio-performance.md).

## Trajectory inspection

Trajectory tabs show file metadata, composition, frame count, timing, fixed-atom
information, and the selected frame's cell, origin, and periodic axes. Additional
conversion provenance and cache status are under **Show stored metadata**.
Unavailable values are marked explicitly; the historical **PBC applied** record
is distinct from the frame's periodic-axis flags.

The basic 3D viewer draws every atom, colored by element, and the unit cell.
Drag to rotate, Shift-drag to pan, and use the mouse wheel to zoom. **Fit** and
the camera presets help reset the view. Frame controls use numbers starting at
1. Playback defaults to 10 FPS, can be set from 1–30 FPS, stops at the last frame,
and pauses when its tab is hidden. Large frames can render more slowly; atoms
are never sampled or omitted to increase speed.

**Wrap displayed coordinates** uses the stored cell and periodic axes for the
view only. It starts off and is unavailable without suitable geometry. Neither
wrapping nor any other viewer control changes the trajectory or its caches.
There are no metadata editing or computation controls in this version.
Save Profile and Detach Preview apply to computed-result tabs only.

Frames load on demand in the background. The reader caches at most three frames
within 64 MiB, retaining a single larger frame alone. Display settings remain
within the open tab; reopening starts on the first stored frame. The original
source and its scientific metadata stay separate from display transforms, ready
for future computation tools. The renderer uses the existing Qt, NumPy, and ASE
dependencies; no external viewer or additional package is required.

## Tabs and saved profiles

Each tab has its own figure, layers, profiles, undo history, and diagnostics.
Ctrl+Tab switches tabs, Ctrl+S saves the current profile, and Ctrl+W closes the
current result. Closing the last result returns to the start screen. **Detach Preview**
moves the current figure to its own window; **Dock Preview** returns it.

**File → Rename File…** (F2) renames the active file in its current folder.
Only the base name is editable: Studio preserves the complete file-type ending,
such as `.density.h5`, `.position.h5`, `.traj.h5`, or their `.hdf5` forms.
Enter the name without that ending; it is added automatically. Studio checks
for name collisions, asks about unsaved profile changes, and reopens the tab
using the new path. The tab label and recent
files follow the rename. Close other tabs referencing the file first; combined
plots cannot be renamed through this action.

An asterisk marks unsaved changes. Closing a changed tab asks whether to save,
discard, or cancel. Quitting checks all tabs before disposing any of them, so
canceling keeps the application and its results open.

Saved plot profiles remain inside their HDF5 result files and are restored when
the file is reopened. Application defaults never override saved axes, views,
styles, or layers. Opening a file does not save or rewrite its plot settings.
Exporting a figure or data also saves the current profile into the result file,
so reopening restores the settings used for the export.

Launching Studio again brings the running application forward and opens supplied
files in that application. Other terminal commands continue to run independently.

## Settings and recent files

**Settings** (Ctrl+,) has three categories:

| Category | Controls |
| --- | --- |
| General | Remember window position/size, recent-file limit, show recents on the start screen, compact/full folder paths, and the opening dialog's last-used or custom folder. |
| Plot Defaults | Figure dimensions, export DPI, font family and base size, automatic/custom title/label/tick/legend sizes, line width, axes border, grid visibility/style/width/opacity, and legend visibility/position. |
| Export | Preferred figure format, original-result/last-export/custom destination, and new-profile data format, metadata headers, and enabled-layers-only defaults. |

Save persists all categories; Cancel leaves preferences untouched. **Reset This
Section** resets only the selected category and takes effect when you save.
Automatic font sizes follow the base font size. Plot and data defaults apply to
files without saved profiles and explicitly created/reset profiles. They do not
change saved profiles or an open plot until you explicitly reset it. A reset uses
your current application defaults, including changes made after opening the tab.

Folder and preferred figure-format changes apply to the next relevant dialog,
including in already-open tabs. Exports default to the original result's folder
and suggest names such as `traj.density.png` and `traj.density_data.csv`. Combined
plots use the first original result for naming and folder selection. The last
export folder changes only after a successful export, never on cancellation or
failure. Data formats and metadata choices saved in a profile retain precedence.

Custom folders must exist when settings are saved. If one later disappears,
Studio shows a warning and uses the home folder for opening, or the original
result folder for export. It does not search for replacement folders.

The recent list stores only paths. A missing file produces a **File not found**
warning, and remains listed until you remove it or clear history. Studio does not
search for moved files, index directories, or copy data. Set the recent-file limit
to zero to disable and clear the history.

Preferences use native per-user Qt settings, under `LiNaK/Studio` (on Windows,
`HKEY_CURRENT_USER\Software\LiNaK\Studio`). The first launch starts maximized;
subsequent launches restore the previous window geometry when enabled. Open tabs
are not automatically restored between launches.

## Species and density rendering

Use **Layers** to show, hide, order, and style plotted objects. A species with
several atom trajectories, sources, or copies has a group checkbox controlling
those same layers. **Data** contains selections that define a result, such as
RDF/coordination species pairs, quantities, axes, and spatial ranges. Density and
position have no separate species visibility filter in Data.

For 2D density, **Species mask** uses a solid color with density controlling
opacity; zero density is transparent. **Colormap** uses density to select a color,
including for zero-density bins. One colormap forms the background, with any
number of species masks above it. Choosing another background converts the
previous background to a mask. This is one undoable change.

The solid-color picker and legend controls appear only for masks. A background
is identified by its species-and-units colorbar, enabled when Colormap is chosen.
Mask colorbars are optional. Both modes distinguish missing data, which remains
transparent, from zero density. On a logarithmic colormap, zero uses the lowest
color and the colorbar explicitly identifies it as outside the positive log range.

The 1D and 2D density views remember their own visibility and styling. Older
profiles' species filters become layer visibility settings when opened. If an
older profile contains multiple colormaps, the first enabled one in saved order
becomes the background and the others become masks, with a notice. Opening alone
does not rewrite the profile.

## Export plotted data

Use **Data > Export Data** or **Export Data** beside the preview to save line
data or a 2D density/orientation heatmap as CSV, TSV, DAT, or TXT.
Heatmap exports contain one row per grid cell with `x`, `y`, `value`,
`x_min`, `x_max`, `y_min`, and `y_max`. The coordinates are bin centers; the
boundaries preserve nonuniform bins. Rows run through Y bins for each X bin.
Missing cells retain `nan` values so the grid can be reconstructed.

The export uses the selected plot's processed grid. Color limits and logarithmic
color scaling do not change the exported numeric values. Enable **Include metadata
comments** to include grid dimensions and axis/value labels.

## Advanced plot options

The **Advanced** page groups extra settings into **Plot details**, **Canvas,
layout and export**, and **Matplotlib defaults**. Each optional JSON field
explains its purpose and shows errors next to the editor. **Format JSON**
indents valid input; **Use example** fills an empty field; **Clear** removes
its contents. These edits support Ctrl+Z. Shared settings remain synchronized
with the regular Figure controls, and saved profiles retain the same format.

## Plot window messages

The footer shows the latest update, warning, or error on one line. Click it (or
focus it and press Enter) to open **Advanced → Logs**, which keeps the full
message history for that window session. The log viewer includes timestamps,
severity, and exception details, with **Copy all** and **Clear** controls.
Terminal logging continues to follow the selected log level.

During preview rendering, the previous plot stays visible beneath a subtle
loading overlay. The indicator appears after a short delay and disappears when
the update finishes or fails, including when the preview is detached.
Changing settings during an update replaces the obsolete request with the newest
settings. Intermediate requests and late results are discarded, while the
previous plot remains visible until the replacement preview is ready.

## Portable Windows application

Extract the complete `LiNaK-Studio-<version>-windows-x64.zip` archive, then launch
`LiNaK/LiNaK.exe`. Keep its `_internal` directory alongside the executable.
Python does not need to be installed. You can create a Windows shortcut to the
executable for your desktop or taskbar, and drop result files onto the executable.
The portable application does not install file associations or change PATH.

The portable executable is a results viewer. Use the separately installed LiNaK
CLI for computations and other terminal operations.

### Build from source

On Windows with 64-bit Python 3.12:

```console
python dev.py pip install -e ".[desktop-build]"
python dev.py --script packaging/windows/build.py
python dev.py --script packaging/windows/smoke.py dist/LiNaK/LiNaK.exe
```

Build intermediates and smoke-test files are stored under `.tmp/`, which can
be deleted after the commands finish. The build writes `dist/LiNaK/LiNaK.exe` and a versioned ZIP. Its icon, dependency
notices, Qt plugins, Matplotlib fonts/export backends, and package metadata are
bundled. The smoke test opens a trajectory and all seven result types from a
separate directory with Python removed from PATH, verifies complete-frame
rendering and saved density coordinates, and checks that input files are unchanged.

Desktop diagnostics are available in each tab and a bounded `studio.log` in the
application's per-user local data directory. The windowed executable does not
require a terminal for errors or progress messages.
