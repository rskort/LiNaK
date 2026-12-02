# Installation and first analysis

## Choose an interface

Use the **CLI** for conversion, repeatable calculations, remote machines, and
scripts. Use **LiNaK Studio** to inspect trajectories, compare result files,
adjust plots, and export data. Both use the same analysis files. Computation
does not require an open Studio session.

LiNaK supports stable CPython **3.9–3.14** on Linux, Windows, and macOS. The
repository CI tests that range; a future Python release or prerelease is not
automatically supported. Documentation tools use a separate Python 3.12
environment and are unnecessary for normal analysis.

## Install from this repository

Create an environment with your preferred environment manager, then install:

```bash
git clone https://github.com/rskort/LiNaK.git
cd LiNaK
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install .
linak --version
linak --help
```

Python installs ASE, NumPy, SciPy, HDF5 support, Matplotlib, and the Qt desktop
dependencies. On a headless compute node, run computation commands without
opening Studio. For unattended figure generation use an explicit output,
`--no-show`, and a noninteractive backend such as `MPLBACKEND=Agg`.

For source development, use `python dev.py pip install -e ".[dev]"`; see
[development](../development.md). A portable Windows executable can be built
from this checkout without installing Python on the destination machine; see
[Windows packaging](../studio.md#portable-windows-application).

## Convert once

Keep the raw simulation outputs. Convert a working copy to LiNaK HDF5, supplying
the simulation input so that cell, timing, fixed atoms, and preprocessing choices
can be stored with it:

```bash
linak apply convert run-pos-1.xyz --input input.inp
```

The default output is `LiNaK_outputs/run-pos-1.traj.h5` beside the source. If
there is no simulation input, supply the saved-frame interval and complete cell:

```bash
linak apply convert run-pos-1.xyz --timestep 2.5 --cell 13.8593 10.7354 40.7792 --cell-angles 90 90 97.4176
```

`--timestep 2.5` means **2.5 fs between saved frames**, not necessarily the MD
integration step. Angles are in degrees. Plain XYZ frequently contains neither
timing nor a cell; do not infer periodicity from its filename. Check the
conversion messages and [input conventions](inputs.md).

## Compute and inspect

For an oxygen density along Cartesian Z:

```bash
linak compute density LiNaK_outputs/run-pos-1.traj.h5 --species O --axis z
linak plot LiNaK_outputs/run-pos-1.density.h5
```

Confirm the stored coordinate mode and units. A trusted interface reference
produces a surface-distance coordinate; otherwise an analysis can use the raw
Cartesian axis. A mass density, number density, and a distribution per distance
have different physical meanings. Read [density](../density.md) before comparing
curves from different geometries.

Open the application with `linak`, then open the trajectory or result file.
Studio displays trajectories for inspection and computed files for plotting;
opening a raw trajectory is not equivalent to computing every analysis.

## Record a reproducible calculation

Retain the source identity, LiNaK version/revision, conversion command, complete
cell/PBC, saved-frame interval, selected frame range, species selectors,
surface options, bin widths/cutoffs, and uncertainty settings. HDF5 stores much
of this provenance, but it does not establish that the simulation is equilibrated
or physically representative.

Use [analysis workflows](workflows.md) next, or run the fully synthetic
[worked examples](../examples/index.md) to learn without using your own data.
