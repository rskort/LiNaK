# Mathematics of plotting and fitting

Plotting can change the displayed estimator. Keep three objects distinct:
the computed arrays in HDF5, processed/exported plot data, and rendered pixels.
An axis style or colormap does not change scientific arrays; a spatial filter,
normalization, or rebinning operation can change the processed data.

## Processing order

Analysis-specific selection, surface/interface choice, supported registration,
and spatial projection produce line or map data. For shared line rendering,
the X-axis affine transform is applied before the shared preparation stage.
That stage performs requested sectioning/rebinning, then normalization, with
compatible statistical data transformed consistently. Fits, integrations, and
optional cumulative means use the resulting line data. Rendering scales,
colors, labels, and layout are then presentation choices. Analysis-specific
view contracts can add preprocessing; do not infer a universal operation order
from the visual order of GUI panels.

## X transform and sectioning

An affine X transform has $x'=ax+b$. Time conversion is a common case; both
the numerical section width and integral units must be interpreted in the
resulting coordinate.

For requested width $h>0$, finite points are stably sorted by X and grouped by
$k_i=\lfloor(x_i-x_{\min})/h\rfloor$. The shared line rebinning gives

```{math}
X_k=\frac{1}{n_k}\sum_{i:k_i=k}x_i,\qquad
Y_k=\operatorname{mean\ or\ median}_{i:k_i=k}(y_i).
```

It does not place every output at the geometric midpoint and does not integrate
raw particle counts. Widths below a meaningful existing uniform grid spacing,
or above the available nondegenerate range, are rejected. Time-window statistics
follow their defined observation units rather than treating rebinned points as
new independent frames.

## Normalization

For target value $q$, let $y'_i=cy_i$. Shared modes choose

| Mode | Scale $c$ |
| --- | --- |
| `none` | 1 |
| `max` | $q/\max_i y_i$ |
| `area` | $q/\operatorname{trapz}(y,x)$ |
| `value_at_x` | $q/y(x_{\rm ref})$ |
| `factor` | $q$ |

Reference-point values use linear interpolation on sorted data, with endpoint
values outside the finite domain. “Max” means the maximum, not the maximum
absolute magnitude. A zero/invalid source normalization is rejected. Signed
area can cancel even when a curve has large amplitude. Normalization can change
physical units and the interpretation of a density/RDF ordinate.

Where supported, bootstrap curves are normalized independently with the same
operation, retaining uncertainty in the estimated divisor. Multiplying an
already-calculated SD by one fitted normalization factor would miss that effect.

## Running mean and integration

The optional cumulative curve is an arithmetic running average over sorted
finite points:

```{math}
\overline y_m=\frac1m\sum_{i=1}^{m}y_{(i)}.
```

It is not time-weighted for irregular sampling and is not an integral.

For integration, finite points are sorted, duplicate X values retain the first
entry, and the requested interval is clipped to the data. Boundary Y values
are linearly interpolated. Against constant baseline $b$,

```{math}
:label: trapezoidal-integral
I=\sum_{i=0}^{n-2}\frac{(y_i-b)+(y_{i+1}-b)}2(x_{i+1}-x_i).
```

The units are ordinate times abscissa. A density integral yields a population
only with the correct geometric measure; a volumetric profile integrated only
over distance is an amount per area. Displayed finite points separated by a
missing interval can still be connected by this quadrature, so inspect gaps.

## Fitting models

LiNaK fits finite processed points within the visible and requested manual
range. Logarithmic and power-law models require positive X. Models are

| Family | Equation |
| --- | --- |
| Linear | $mx+b$ |
| Polynomial | $\sum_{k=0}^d a_kx^k$ |
| Exponential | $A\exp(kx)+b$ |
| Logarithmic | $a\ln x+b$ |
| Power law | $Ax^p$ |
| Gaussian | $A\exp[-(x-\mu)^2/(2\sigma^2)]+b$ |
| Lorentzian | $A\gamma^2/[(x-\mu)^2+\gamma^2]+b$ |

The objective is ordinary unweighted least squares,
$S(\boldsymbol\theta)=\sum_i[y_i-f(x_i;\boldsymbol\theta)]^2$.
Linear/polynomial fits use NumPy polynomial fitting. Nonlinear families use
SciPy `curve_fit` with initial guesses and parameter bounds. Gaussian/Lorentzian
widths have positive lower bounds. These are descriptive fits to the selected
processed points, not physical models automatically chosen for a trajectory.

For residuals $e_i=y_i-\widehat y_i$, the reported metrics are

```{math}
\mathrm{RMSE}=\sqrt{\frac1n\sum_i e_i^2},\qquad
R^2=1-\frac{\sum_i e_i^2}{\sum_i(y_i-\overline y)^2}.
```

Current code reports $R^2=1$ when the total variation denominator is effectively
zero; that convention should not be read as evidence of a uniquely meaningful
fit. RMSE uses $n$, not a residual degrees-of-freedom correction.
Quadratic fits can report the vertex $x_v=-a_1/(2a_2)$ when curvature is finite.

The nonlinear solver's covariance estimate is not exposed as a reported
parameter confidence interval by the current fitting layer. Fit summaries are
separate from trajectory sampling intervals. Rebinning/correlation and model
misspecification make a naive independent-residual parameter interval unsuitable
without further analysis.

## Maps, colors, and exports

For a nonnegative density grid $q_{ij}$ with Cartesian bin area
$a_{ij}=\Delta x_i\Delta y_j$, mask normalization uses raw $q$, peak-normalized
$q/\max q$, spatial-integral-normalized $q/\sum_{ij}q_{ij}a_{ij}$, or a
positive explicit factor times $q$. These are distinct from the shared line
normalization controls above. Spatial-integral normalization has units Å⁻².
The source implementation handles an empty positive population without inventing
a nonzero density.

For color limits $l<h$, the clipped transfer coordinate is
$u=[(q-l)/(h-l)]_0^1$ on a linear scale or
$u=[\ln(q/l)/\ln(h/l)]_0^1$ on a positive logarithmic scale. A species mask
keeps its chosen RGB color and varies alpha approximately as $\alpha=A u$,
where $A\in[0,1]$ is layer opacity; the colormap discretizes that ramp.
Nonpositive mask cells are transparent. A colormap background instead maps
$u$ to RGB colors, with zero explicitly handled outside its positive log range.

A logarithmic color normalization maps positive values to colors; it is not a
log transform of exported grid numbers. Color limits clip rendering only.
Species-mask opacity is a rendering channel, not a second density estimator.
Missing data remains distinct from zero. Figure resolution and preview drawing
optimizations do not imply scientific grid coarsening.

Exports follow the prepared plot data, with supported intervals and provenance.
See [plotting workflows](../manual/plotting.md),
[Studio preview behavior](../studio-performance.md), and
[uncertainty](statistics.md).

Implementation: [shared plotting](../../src/linak/plot/plotting.py),
[fit models](../../src/linak/plot/fitting.py), and
[density masks](../../src/linak/plot/density_masks.py).
