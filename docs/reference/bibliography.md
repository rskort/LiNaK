# References and implementation sources

The method chapters derive LiNaK's actual estimators and link to their source.
The references below establish mathematical tools and external conventions;
they do not imply that every method in those sources is implemented in LiNaK.

## Atomistic geometry and file conventions

- A. H. Larsen et al., *The atomic simulation environment—a Python library for
  working with atoms*, J. Phys.: Condens. Matter **29**, 273002 (2017).
  [DOI](https://doi.org/10.1088/1361-648X/aa680e).
  ASE provides atom masses, cells, trajectory formats, and general MIC geometry.
- [ASE geometry source](https://docs.ase-lib.org/_modules/ase/geometry/geometry.html):
  minimum image and cell geometry routines. LiNaK's specialized kernels and
  supported-cell restrictions are documented separately.
- [CP2K Hartree cube convention](https://manual.cp2k.org/trunk/CP2K_INPUT/FORCE_EVAL/DFT/PRINT/V_HARTREE_CUBE.html):
  field definition and its sign relative to positive-test-charge potential.
- The existing water-reference calibration is described in the
  [potential chapter](../potential.md). Its applicability depends on the
  reference method and electronic-structure setup; it is not a universal SHE constant.

## Numerical operations

- [NumPy histogram](https://numpy.org/doc/stable/reference/generated/numpy.histogram.html):
  bin-edge conventions and weighted counts.
- [NumPy polynomial fitting](https://numpy.org/doc/stable/reference/generated/numpy.polyfit.html):
  least-squares polynomial fitting used for displayed lines and local refinement.
- [SciPy curve fitting](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.curve_fit.html):
  nonlinear least squares, parameter bounds, and solver assumptions.
- [SciPy convex hulls](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.ConvexHull.html):
  numerical geometry underlying general cell/bin intersections.

## Statistical sampling

- H. Flyvbjerg and H. G. Petersen, *Error estimates on averages of correlated
  data*, J. Chem. Phys. **91**, 461–466 (1989).
  [DOI](https://doi.org/10.1063/1.457480). Blocking motivates treating correlated
  trajectory observations carefully; LiNaK's exact block policy is documented
  in [statistics](../methods/statistics.md).
- B. Efron, *Bootstrap methods: Another look at the jackknife*, Ann. Statist.
  **7**, 1–26 (1979). [DOI](https://doi.org/10.1214/aos/1176344552).
  LiNaK resamples defined temporal blocks or declared independent replicas,
  preserving estimator numerators/denominators and supported joint transformations.

## Documentation tools

- [Sphinx Markdown support](https://www.sphinx-doc.org/en/master/usage/markdown.html)
  and [autodoc](https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html).
- [MyST equations](https://myst-parser.readthedocs.io/en/latest/syntax/math.html).
- [PyData theme](https://pydata-sphinx-theme.readthedocs.io/en/stable/).
- [GitHub Pages workflows](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).

To cite LiNaK itself, use the repository's [CITATION.cff](../../CITATION.cff)
and report the actual package version and source revision used for the study.
