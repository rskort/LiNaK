# Checked worked examples

These deliberately small synthetic systems make the definitions independently
checkable. They do not model equilibrium water, a real electrode, or converged
MD sampling. The build evaluates every example through the actual analysis
entrypoints, saves/reloads results, and generates the figures below.

Run the examples and CLI checks with:

```bash
python dev.py --script packaging/docs.py check
```

Inputs and results are written under `.tmp/docs/examples/`. The source is
available as {download}`worked_examples.py <worked_examples.py>` and can be
adapted in a research environment. Numerical assertions and CLI logs are part
of the documentation check; the website is not a stored performance report.

## Geometry: the supplied tilted cell

The example constructs the full matrix from lengths and angles. For this
specific cell, an integer translation enumeration confirms a shortest length
of 10.7354 Å and a conventional RDF radius of **5.3677 Å**. It independently
checks that all Cartesian-Y bin intersection volumes sum to
$abc\sin\gamma$. The finite enumeration is a demonstration for this known
cell, not a general shortest-vector solver.
The RDF entrypoint is also checked to return its current automatic endpoint
of 5.30 Å with 0.05 Å bins for this geometry.

See [geometry](../methods/geometry.md) for the matrix and figure.

## Density: changing lateral area

Two Ar atoms occupy the first 5 Å Z bin. The two cells have lateral areas
100 and 200 Å², so the bin volumes are 500 and 1000 Å³. The equal-frame
number density is
$1000(2/500+2/1000)/2=\mathbf{3}$ atoms/nm³. This checks normalization
before averaging, rather than dividing total particles by total volume.
The toy explicitly requires maximal surface confidence to retain laboratory Z;
its two Ar atoms do not represent a substrate. This is an example-specific
choice, not a recommended surface threshold for a real slab.

## Position: time grid and stable identities

The same two-frame trajectory retains each atom's Z coordinate at 2 or 3 Å.
With a 2.5 fs saved-frame interval, the time grid is exactly 0, 2.5 fs. The
stored matrices and time axis are checked and reloaded.

## RDF: an exact finite-population count

Two Ar atoms 3 Å apart in a 1000 Å³ periodic cell give exactly two ordered
non-self pairs. In their 0.5 Å shell, $C=2$ and $E=2\Delta V/1000$, so
$g=1000/\Delta V$; all other bins have zero observed counts. This checks
self-exclusion, ordered counting, exact shell volume, and saved results.

## Coordination: a continuous neighbor count

A Na center has Cl neighbors at 2, 3, 4 Å. With cutoff 3 Å and taper width
1 Å the weights are 1, 0.5, 0: **CN = 1.5**. The result is deliberately
fractional. This does not propose a cutoff for a real salt.

## Orientation: a known bisector

An O atom and two symmetrically placed H atoms have their normalized bisector
along +Z. The polar cosine against +Z is **1**. The geometry is chosen to
avoid bond/bisector degeneracy and passes the normal molecular classifier.
Moving this water across the periodic X cut additionally checks that its COM
is reconstructed from the molecular geometry rather than averaged wrapped atoms.

## Potential: gauge-invariant subtraction

A synthetic periodic Pt slab borders one connected water reservoir crossing
the periodic Z cut. The Hartree field is constant at 2 eV, with matching Fermi
energy 1 eV and subtractive offset 0.65 eV. The geometry-only plan passes the
ordinary reference checks and gives **0.35 V**. Shifting both electronic
energies by +4 eV leaves the result unchanged. No reference threshold is relaxed
to obtain the accepted value.

## Temperature: equal and opposite velocities

Two Ar atoms have velocities ±0.001 Å/fs along X. The script calculates
$mv^2/(3k_B)$ independently from the elemental mass and SI constants, then
checks the temperature entrypoint. COM removal leaves velocities unchanged but
changes 6 DOFs to 3, doubling the reported temperature.

```{figure} ../_static/examples/worked-results.svg
:alt: Analytic variable-cell density, a two-atom RDF, and temperatures for two DOF conventions.

Three results from the checked examples. These curves illustrate definitions,
not statistically converged simulations.
```

## Sampling, fitting, and the CLI

Additional checks distinguish a pooled ratio $8/3$ from an equal-frame mean
2.5, repeat a seeded block bootstrap, and recover the known line $y=2x+1$.
The `check` command also converts an extended XYZ, computes its RDF from the
converted HDF5, renders a noninteractive SVG, and inspects the result through
the CLI. The numerical RDF is compared with the Python result.

## Studio walkthrough

The screenshots are captured from the actual application with isolated
preferences and offscreen Qt, using the synthetic RDF above.

```{figure} ../_static/examples/studio-start.png
:alt: LiNaK Studio start screen with file-opening controls.

Open the computed result from the start screen.
```

```{figure} ../_static/examples/studio-result.png
:alt: The worked RDF open in LiNaK Studio with its data, layers, and figure controls.

Inspect the RDF, choose data and styling, then save a plot profile or export.
See the [Studio manual](../studio.md) for controls and persistence rules.
```
