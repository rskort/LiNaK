# Temperature

`linak compute temperature` writes temperature time series from CP2K temperature
tables or velocity trajectories into LiNaK HDF5.

Supported inputs:

- `.temp`: CP2K per-kind temperatures. LiNaK labels columns from sibling
  trajectory atom order when available, then from `input.inp` `&KIND` blocks,
  and finally with generic kind labels.
- `.tregion`: CP2K thermal-region temperatures. LiNaK labels columns from
  `&THERMAL_REGION/&DEFINE_REGION` blocks in `input.inp`; fixed atoms not in a
  defined region are stored as the "Unassigned" region when resolvable.
  When a sibling velocity/position XYZ supplies atom symbols, region labels are
  enriched with composition, such as `Region 2 [O215 H430]`.
- `*-vel-1.xyz`: CP2K velocity XYZ. LiNaK recomputes kinetic temperatures for
  elements and, when region metadata is available, thermal regions.

Velocity temperatures use:

```text
T = 2 K / (3 N kB)
K = 0.5 * sum_i(m_i * |v_i|^2)
```

For CP2K velocity XYZ files the default velocity unit is atomic velocity units.
`--velocity-unit angstrom/fs` is available for files
whose velocity columns are already in Angstrom/fs. `--remove-com` removes the
center-of-mass velocity per selected element or region and changes the effective
degrees of freedom from `3N` to `3N-3`.

Velocity XYZ atom labels follow the normal LiNaK XYZ rules. Labels that imply an
element, such as `Pt_top`, are resolved automatically to `Pt`, and truly custom
labels can be mapped with `--atom-alias RAW=ELEMENT`.

Metadata discovery is best effort. LiNaK first uses `--input`, then sibling
`input.inp`, then sibling velocity/position XYZ files where useful. If labels
still cannot be resolved, LiNaK warns and writes generic labels rather than
failing.

The HDF5 output stores one profile per element or region with:

- `frame_index`, `step`, `time_fs`, `time_ps`
- `temperature_K`
- optional zero-based `atom_indices`

Profile metadata records the source type, element or region identity, CP2K
`LIST` expression, atom count, target temperature, velocity unit, DOF mode,
label-resolution status, and region composition. Region profiles preserve the
raw CP2K/logical `region_name` separately from the plotted `default_label`; the
composition fields are `region_elements` and `region_formula`.

Examples:

```bash
linak compute temperature Au111_K6-1.temp
linak compute temperature Au111_K6-1.tregion --input input.inp
linak compute temperature Au111_K6-vel-1.xyz --input input.inp
linak compute temperature Au111_K6-vel-1.xyz --group-by elements
linak plot LiNaK_outputs/Au111_K6.temperature.h5
```

## Kinetic definition and degrees of freedom

For selected atoms with velocities in m/s and masses in kg, equipartition
defines the instantaneous kinetic estimator

```{math}
:label: temperature-kinetic
K_t=\frac12\sum_{i=1}^{N}m_i\|\mathbf v_{it}\|^2,\qquad
T_t=\frac{2K_t}{f k_B}.
```

Here $k_B=1.380649\times10^{-23}$ J/K and $f$ is the number of active kinetic
degrees of freedom assumed by the estimator. LiNaK uses ASE elemental atomic
masses and $f=3N$ by default. It does not derive arbitrary constraint counts,
thermostat DOFs, rigid-molecule constraints, or fixed-atom exclusions from
equipartition automatically. A comparison with a simulator's temperature
therefore requires matching both the atom selection and $f$.

With `--remove-com`, subtract the mass-weighted velocity of **each selected
element/region group**:

```{math}
:label: temperature-com
\mathbf V_t=\frac{\sum_i m_i\mathbf v_{it}}{\sum_i m_i},\qquad
\mathbf v'_{it}=\mathbf v_{it}-\mathbf V_t,\qquad f=3N-3.
```

The removed contribution is $M\|\mathbf V\|^2/2$. This groupwise correction
is not identical to removing one global system drift before dividing the
system into groups. A group with one atom has no remaining translational DOF
under this option and yields an unavailable temperature rather than division
by zero. Empty selections are likewise unavailable.

## Velocity unit conversion

Atomic velocity units are $a_0/t_0\simeq2.18769\times10^6$ m/s. A velocity of
1 Å/fs is $10^5$ m/s. The conversion factor enters **squared** in kinetic
energy, so misidentifying the unit creates a large systematic error. Coordinates
in a position XYZ are not velocities merely because they have three columns.

LiNaK recognizes velocity XYZ by the supported `*-vel-*.xyz` naming convention.
The ordinary `auto` velocity-unit choice follows the documented CP2K atomic-unit
assumption; it is not a statistical inference from the magnitude of the data.

## Analytic example

Take two atoms of the same mass $m$, with velocities $(v,0,0)$ and $(-v,0,0)$.
Then $K=mv^2$, the COM velocity is zero, and

```{math}
T_{3N}=\frac{mv^2}{3k_B},\qquad
T_{3N-3}=\frac{2mv^2}{3k_B}.
```

The second value doubles even though no velocity changed, because the DOF
definition changed. The [worked example](examples/index.md) evaluates this
with the actual masses and constants used by LiNaK.

## Tables, labels, and uncertainty

`.temp` and `.tregion` values are read as supplied, not recomputed from hidden
velocity data. Best-effort kind/region labeling does not verify how CP2K counted
constraints. Keep raw column identity and metadata-resolution status when
labels are unavailable. Region composition helps interpret a trace but does
not itself establish a thermodynamic temperature for an arbitrarily small group.

An instantaneous kinetic temperature fluctuates in an equilibrated ensemble.
The thermostat setpoint is not the expected value of every saved sample.
Report SD for those fluctuations and a suitable block-based interval for a
time-window mean. No uncertainty interval is attached to one isolated point
without an explicit sampling window. See [statistics](methods/statistics.md).

Implementation: [temperature and unit conversions](../src/linak/analysis/temperature.py).
