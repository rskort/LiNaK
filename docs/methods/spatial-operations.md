# Binning, volumes, projection, and registration

## The physical normalization domain

Let $C_t=\{\mathbf o_t+\mathbf sH_t:0\leq s_\mu\leq1\}$ be the cell
parallelepiped and $B_k$ a Cartesian bin. Its geometric volume is

```{math}
:label: bin-intersection
v_{kt}=\int_{C_t\cap B_k}d^3r.
```

A simple prism whose selected Cartesian axis is decoupled from the lateral
cell has $v_{kt}=A_t\Delta x_k$ for a complete slab, with clipped widths at
the cell boundaries. For a general skew cell the cross-section changes with
position; $V/\|\mathbf a_\mu\|$ times a Cartesian width is not a general
substitute for this intersection.

LiNaK uses analytical prism intersections where applicable and convex-polyhedron
intersections for general Cartesian geometry. Surface-relative bin edges are
shifted into the corresponding frame's cell coordinates before intersection.
Periodic interface representations must keep the counted image and volume
domain consistent; stored geometry groups retain the required shifts and cuts.

## Density from counts and volumes

For entity masses in amu and volumes in Å³,

```{math}
:label: density-estimator
\rho_{m,k}=m_u\,10^{24}
\frac{1}{T}\sum_t\frac{\sum_i m_i I_k(\mathbf r_{it})}{v_{kt}}
\quad[\mathrm{g\,cm^{-3}}],\qquad
\rho_{N,k}=1000\,\frac{1}{T}\sum_t\frac{N_{kt}}{v_{kt}}
\quad[\mathrm{entities\,nm^{-3}}].
```

Only valid covered observations belong to the relevant denominator. Zero
particles in a covered bin is a valid zero; zero geometric volume is not a
physical infinite density. The method records validity instead of manufacturing
a count/volume ratio where the domain is unavailable.

For a fixed cell, integrating the number density with its bin volumes recovers
the mean number in the represented domain. With varying cells, $\langle N/V\rangle$
is generally not $\langle N\rangle/\langle V\rangle$. Conservation checks should
use the per-frame geometry rather than multiply a mean density by an unrelated
mean volume.

For a nearest-substrate-distance distribution, the volume measure is deliberately
absent:

```{math}
:label: distance-distribution
p_{N,k}=\frac{1}{T\Delta d_k}\sum_t N_{kt},\qquad
p_{m,k}=\frac{1}{T\Delta d_k}\sum_t M_{kt}.
```

Mass is then in amu/Å and number in entities/Å. Integrating over distance
recovers mean mass/population, not unit probability unless an additional
probability normalization is requested.

## Spatial filtering and sparse storage

Grid-backed density stores raw mass and entity accumulators with geometry, so
views can select spatial ranges and then normalize the retained domain. Sparse
storage omits empty grid coordinates; absence of a stored contribution does not
automatically mean the physical cell has zero volume there.

Filters restrict the integration/counting domain. They do not automatically
renormalize to the remaining population. Removing half of a uniform domain
halves an integrated population but should retain the same volumetric density
when counts and domain volume are reduced consistently.

A projection can report either an average volumetric field over a retained
domain or an integrated distribution; inspect its declared units and
normalization. Do not average already-normalized voxels without considering
their unequal volumes. Per-geometry moments are needed when cells vary.

Orientation maps retain sums $S=\sum\cos\theta$, valid counts $Q$, and water
counts $N$. After the supported projection, the mean is $\sum S/\sum Q$.
Averaging voxel means equally would generally give a different result.

## Conservative interface registration

Negative-side lateral fractional coordinates are mapped by

```{math}
:label: lateral-registration
\mathbf u'= (\mathbf uM+\mathbf t)\bmod1.
```

$M$ is an allowed discrete metric-preserving transformation and $\mathbf t$ a
fixed fractional translation. For row coordinates, metric preservation requires
$MGM^{\mathsf T}=G$ for the relevant lateral metric and all stored geometries.
This is neither strain nor an independently refitted transform for each frame.

For gridded accumulators, let $A_{\ell k}$ be the overlap area between transformed
source cell $k$ and target cell $\ell$. Transfer weights have the form

```{math}
:label: overlap-transfer
W_{\ell k}=\frac{A_{\ell k}}{A_k},\qquad
a'_\ell=\sum_k W_{\ell k}a_k,\qquad \sum_\ell W_{\ell k}=1
```

over a fully covered periodic domain. Integer-bin mappings reduce to
permutations. Fractional-bin shifts spread contributions conservatively; the
positions inside the original bins are unknown, so this is not atomistic
super-resolution. All coupled cosine, count, mass, and geometry channels use
consistent transfer weights.

Registration precedes spatial filtering, projection, normalization, and
equal-interface combination. The positive side stays fixed. Position samples
can transform their actual lateral coordinates; tracks break at seams,
ambiguous sides, and excluded samples. Orientation registration does not rotate
or reflect the definition of its molecular angular descriptor.

```{toctree}
:maxdepth: 1

../interface-alignment
```

## Accuracy limits

Geometric intersections and bin-overlap remapping are numerical calculations,
subject to floating tolerances and source resolution. A statistical interval
does not quantify that discretization error. Check bin-width convergence and
domain coverage independently. Aggregated sparse data cannot reconstruct
per-frame correlations that were never retained.

Implementation: [cell clipping](../../src/linak/cell_geometry.py),
[density grids](../../src/linak/analysis/density_sparse.py),
[remapping](../../src/linak/analysis/interface_remap.py), and
[orientation moments](../../src/linak/analysis/orientation_spatial.py).
