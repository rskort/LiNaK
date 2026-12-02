# Mathematical conventions and estimators

## Symbols and units

| Symbol | Meaning | Units |
| --- | --- | --- |
| $t=0,\ldots,T-1$ | Stored frame/snapshot index | dimensionless |
| $i,j$ | Atomic or molecular entity indices | dimensionless |
| $H_t$ | Cell matrix, lattice vectors in rows | Å |
| $\mathbf o_t$ | Cartesian cell origin | Å |
| $\mathbf r_{it}$ | Cartesian position | Å |
| $V_t=|\det H_t|$ | Periodic cell volume | Å³ |
| $e_k,e_{k+1}$ | Bin boundaries | quantity-dependent |
| $I_k(x)$ | Indicator of membership in bin $k$ | 0 or 1 |
| $N_{kt},M_{kt}$ | Entity count and mass in bin/frame | count, amu or g as specified |
| $\Delta t$ | Interval between saved frames | fs |

Cartesian vectors are treated as row vectors in cell transformations. Axis
names `x`, `y`, `z` refer to Cartesian components, not arbitrary lattice vectors.
Lengths are Å unless stated otherwise; $1\,\mathrm{nm}=10\,\mathrm{Å}$,
$1\,\mathrm{ps}=1000\,\mathrm{fs}$,
$1\,\mathrm{Å}^3=10^{-24}\,\mathrm{cm}^3$.
The atomic mass unit is approximately
$m_u=1.66053906660\times10^{-24}\,\mathrm{g}$; numerical implementations use
their declared constants and dependency versions.

## From an observable to a binned estimator

A microscopic number field is

```{math}
:label: microscopic-density
n(\mathbf r,t)=\sum_i\delta(\mathbf r-\mathbf r_{it}).
```

Integrating it over a bin/domain $B_k$ gives
$N_{kt}=\sum_i I_k(\mathbf r_{it})$. Replacing unity by an entity mass yields
$M_{kt}$. Integrating over a real volume produces volumetric density; dividing
by a coordinate width alone produces a distribution per coordinate. These are
different observables even if their plots have the same horizontal axis.

NumPy histograms use left-closed, right-open bins, with the final upper edge
included. Finite coordinates outside the selected bounds are not counted.
Missing values are distinct from a measured zero population.

## Three averages that must not be confused

For frame numerator $a_t$ and denominator $b_t>0$:

```{math}
:label: estimators
\overline q_{\rm frames}=\frac{1}{T}\sum_t\frac{a_t}{b_t},\qquad
\widehat q_{\rm pooled}=\frac{\sum_t a_t}{\sum_t b_t}
=\sum_t\frac{b_t}{\sum_u b_u}\frac{a_t}{b_t}.
```

The first weights frames equally; the second weights their individual ratios
by $b_t$. A density normalized in each varying cell uses the first construction.
RDF uses pooled observed/expected counts. Orientation uses valid population
weights within its defined bins. They agree only under additional conditions,
such as constant denominators.

For example, $a=(2,6)$ and $b=(1,3)$ give the same value 2. But $a=(2,6)$,
$b=(1,2)$ give frame mean 2.5 and pooled ratio $8/3$. A full explanation of an
analysis must specify which average is used rather than saying only “averaged.”

For two independently normalized interfaces, an equal-side mean is

```{math}
:label: side-mean
q_{\rm folded}(d)=\tfrac12\left(q_+(d)+q_-(d)\right).
```

It is generally different from pooling their particles or valid-orientation
counts. Where a side is unavailable, the method's validity rules apply;
missing values are not automatically replaced by zeros.

## Conditioning changes the question

A species filter selects entities. A spatial filter selects a domain. A
surface transformation changes coordinates. A conditional mean, a population
density, and an integrated count are not interchangeable. In particular,
$\langle f\rangle\langle n\rangle$ need not equal $\langle fn\rangle$.
The [orientation](../orientation.md) and [spatial operations](spatial-operations.md)
chapters identify the products and sufficient statistics actually used.

## Numerical results and physical interpretation

A coordinate detector, surface confidence score, and bootstrap interval answer
different questions. None establishes equilibrium, a force-field error bound,
or a unique electrochemical reference. Read [limitations](../reference/limitations.md)
alongside the estimator, and retain provenance with exported data.
