# Plotting, comparison, and export

## Open computed data

```bash
linak plot oxygen.density.h5
linak plot -f run1.rdf.h5 run2.rdf.h5
```

The analysis metadata selects the plot contract. Combining files in a plot
keeps their source identities; it does not average them. Select compatible
quantities, coordinates, units, and interface views before comparing curves.

For unattended output:

```bash
linak plot water.rdf.h5 --no-gui --no-show --output rdf.svg
```

`--output` here is an image. Under `compute`, it names an HDF5 analysis file.
PDF/SVG retain vector lines; raster DPI affects image exports, not the physical
resolution of an analysis. An increased export DPI cannot recover finer bins.

## Read the plot controls

| Area | Purpose |
| --- | --- |
| Data | Observable, axes, source selections, interface view, spatial ranges |
| Layers | Visibility, labels, colors, line/marker style, and ordering |
| Figure | Axes, limits, labels, legends, color scales, and layout |
| Profiles | Named plot configurations stored in the analysis file |
| Advanced / Logs | Additional settings, validation messages, diagnostics |

Some views require datasets not present in every file. For example, a 1D density
curve cannot reconstruct a 3D spatial map. Recompute with the required outputs
rather than changing a label to imply unavailable information.

## Line processing

Sectioning/rebinning groups points into wider X intervals using the chosen mean
or median. It changes the displayed estimator, not the source sampling frequency.
Normalization can set a maximum, area, reference-point value, or explicit factor.
Keep the transformed units and domain in mind: a normalized RDF is no longer
the originally computed pair-count ratio.

Fits use processed, finite displayed data within the requested range. A running
average is an optional additional curve; it is not a cumulative integral.
Integration uses the selected curve and baseline convention. Logarithmic axes
and color limits change rendering rather than data values. The exact formulas,
operation order, fitting families, and limitations are in
[plot mathematics](../methods/plot-mathematics.md).

## Density and orientation maps

Select the desired spatial axes and ranges. Filtering restricts the spatial
domain; projection then combines retained contributions according to the
observable's normalization. Orientation means require cosine sums and valid
counts, not an arithmetic average of arbitrary colored pixels.

For two interfaces, inspect each side before choosing the folded view.
Optional lateral registration transforms negative-side accumulators before
projection. See [spatial operations](../methods/spatial-operations.md).

Density supports a colormap background and species masks. A mask uses opacity
for density; its color does not encode the scalar value. Missing cells remain
distinct from zero-density cells. On a log colormap, zero cannot have a finite
logarithm and is explicitly handled as outside the positive range.

## Uncertainty

```bash
linak plot water.rdf.h5 --uncertainty estimate
linak plot water.rdf.h5 --uncertainty variability
```

Use the first for a block-bootstrap confidence interval of the plotted estimate
and the second for observation spread. Bars and shaded bands visualize the
same bounds. An unavailable interval is not a zero error bar. See
[error-bar controls](../error-bars.md) and [statistics](../methods/statistics.md).

## Save a profile and export data

In Studio, **Ctrl+S** saves the current plot profile into the result HDF5.
Opening a file alone does not rewrite it. Figure and data exports also persist
the current profile, so the file reopens with those settings.

Use **Data → Export Data** for CSV, TSV, DAT, or TXT. Exported data follows the
processed plot, including supported selections and transformations. Enable
metadata comments to retain labels, units, source identities, transformations,
and uncertainty provenance. Keep the original result file when publishing a
processed export.

Heatmaps export bin centers, bounds, and values, including missing cells.
Color clipping and log coloring do not alter exported numerical values.
Position projections can include path-break information so periodic seams or
filtered gaps are not joined by artificial lines. See [Studio](../studio.md).

## Generic tables and saved settings

```bash
linak hdf5 preview simulation.out.h5
linak hdf5 plot data.h5 --kind line --x step --y value
linak hdf5 plot-settings water.rdf.h5 --profile auto --show-all
```

Replace column names after inspecting the table. `hdf5 plot` plots table columns;
`linak plot` understands scientific analysis profiles. Settings are presentation
metadata, separate from the computed observable and its schema.

```{toctree}
:maxdepth: 1

../studio-startup
../studio-performance
```
