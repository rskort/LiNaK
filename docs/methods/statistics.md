# Sampling, uncertainty, and correlated trajectories

## Define the observation first

A trajectory with 1000 frames containing 1000 atoms does not provide a million
independent temporal observations. Spatial/pair correlations within a frame
and temporal correlations between frames remain. LiNaK identifies the statistical
unit of each analysis; the [controls and unit table](../error-bars.md) are part
of this definition.

For a scalar series of $n$ finite observations $y_t$,

```{math}
:label: sample-moments
\overline y=\frac1n\sum_t y_t,\qquad
s^2=\frac{\sum_t(y_t-\overline y)^2}{n-1},\qquad
\operatorname{SEM}_{\rm iid}=\frac{s}{\sqrt n}.
```

SD measures spread; SEM estimates precision of the mean under independence.
Neither is an uncertainty of an instantaneous trajectory point. At least two
finite observations are required. NaNs are not measured zeros.

## Why correlation matters

For a stationary scalar process with autocovariance $\gamma(k)$,

```{math}
:label: correlated-mean
\operatorname{Var}(\overline y)=\frac{\gamma(0)}{n}
\left[1+2\sum_{k=1}^{n-1}\left(1-\frac{k}{n}\right)
\frac{\gamma(k)}{\gamma(0)}\right].
```

Positive temporal correlation increases uncertainty relative to IID SEM.
This equation explains the need for blocking; LiNaK does not infer a universally
reliable autocorrelation time or guarantee independence from a fixed block size.
Equilibration, slow transitions, and independent replicas require scientific
judgment beyond this resampling algorithm.

## Block statistics and sufficient sums

The saved temporal policy requires at least 100 observations and creates
$B=\min(20,\lfloor T/25\rfloor)$ contiguous blocks, at least four, each
containing at least 25 original observations. Missing observations can reduce
per-bin contributions afterward.

For frame numerator $a_{tk}$ and denominator $b_{tk}$, retain

```{math}
:label: block-sums
A_{bk}=\sum_{t\in b}a_{tk},\qquad
D_{bk}=\sum_{t\in b}b_{tk}.
```

This retains weighted estimators through transformations. For RDF, $a$ and $b$
are observed and expected counts. An ordinary frame mean can use $b=1$ for
each valid observation. Population means use their own valid counts.

Block SD and block SEM use the recorded block observations, not the variance
of all atomic pair contributions. They are explicit advanced estimators and
are not silently substituted for a requested weighted-estimator interval.

## Estimator-aware block bootstrap

Draw $B$ block indices $J_1,\ldots,J_B$ with replacement for each bootstrap
replicate. A pooled-ratio estimate is recomputed as

```{math}
:label: bootstrap-ratio
q_k^*=\frac{\sum_{m=1}^B A_{J_mk}}{\sum_{m=1}^B D_{J_mk}}.
```

The central interval is given by empirical quantiles
$[Q_{\alpha/2}(q^*),Q_{1-\alpha/2}(q^*)]$. Defaults are 1000 replicates,
95% confidence, and seed 0. A reported interval can be asymmetric.

For equal-side means, form each side's ratio in the same replicate and then
average the sides. For orientation-density products, recompute both components
and their product. A raw median requires retained within-block observations;
block means cannot recover its sampling distribution. Separate independent
potential replicates require the user to state that assumption and at least
four contributing replicas rather than impose temporal order from record IDs.

The same temporal resample is used across spatial bins, preserving their
within-frame dependence. Per-bin validity requires four contributing blocks
and at least 90% finite bootstrap estimates. Independent time windows retain
their own lengths. Empty/undefined estimates remain unavailable.

## Transforming uncertainty

If $y'=cy$ with known constant $c$, the SD scales by $|c|$. If $c$ is estimated
from the same data, this shortcut is insufficient. Area/max/reference-point
normalization is therefore reapplied to each supported bootstrap curve.
Spatial rebinning must retain covariance through shared resamples; it cannot
treat neighboring bins as independent temporal observations.

For a product, the first-order variance would contain a covariance term:

```{math}
\operatorname{Var}(XY)\simeq
\mu_Y^2\operatorname{Var}(X)+\mu_X^2\operatorname{Var}(Y)
+2\mu_X\mu_Y\operatorname{Cov}(X,Y).
```

The joint bootstrap avoids dropping this dependence when the required moments
are retained. Marginal SD arrays alone cannot reconstruct every transformed
uncertainty. Unsupported heatmaps or aggregated sparse slices explicitly lack
these overlays rather than invent an interval.

## Diagnostics and limits

Merging consecutive blocks by factors 1, 2, and 4 can reveal sensitivity to
longer blocks, provided enough merged blocks remain. A stable interval width
is useful evidence but not proof of convergence or ergodicity. A constant
sample can have a collapsed empirical interval while still missing rare events.

Uncertainty here covers the defined sampling estimator. It excludes electronic
structure/force-field bias, finite-size effects, surface-classification errors,
cutoff choices, binning bias, and reference calibration. Fit residual metrics
and surface confidence are separate quantities.

```{toctree}
:maxdepth: 1

../error-bars
```

Implementation: [resampling](../../src/linak/analysis/uncertainty.py),
[saved statistics](../../src/linak/analysis/statistics.py), and
[plot transformations](../../src/linak/plot/plotting.py).
See [statistical references](../reference/bibliography.md).
