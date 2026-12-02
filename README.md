# LiNaK

LiNaK is a Python toolkit for molecular dynamics trajectory analysis, with a
command line and the LiNaK Studio desktop application. It is designed for
solid–liquid and electrochemical interfaces and supports general trajectory
workflows.

<img src="assets/linak_gui_banner.svg" alt="LiNaK Studio" width="240">

**[Online manual and mathematical reference](https://rskort.github.io/LiNaK/)** ·
[Documentation sources](docs/README.md) ·
[Getting started](docs/manual/getting-started.md)

LiNaK is under active development. Bug reports, scientific checks, and feature
requests are welcome.

## Install

Use stable CPython **3.9–3.14** on Linux, Windows, or macOS:

```bash
git clone https://github.com/rskort/LiNaK.git
cd LiNaK
python -m pip install .
linak --version
```

Run `linak` to open Studio. The [installation guide](docs/manual/getting-started.md)
covers environments, headless use, and the portable Windows application.

## First calculation

Convert raw coordinates once, keeping the simulation input with the source:

```bash
linak apply convert run-pos-1.xyz --input input.inp
linak compute density LiNaK_outputs/run-pos-1.traj.h5 --species O --axis z
linak plot LiNaK_outputs/run-pos-1.density.h5
```

Check the actual cell, PBC, saved-frame interval, surface coordinate, and units
before interpreting a result. Plain XYZ may not contain that information.
See [input preparation](docs/manual/inputs.md) and
[analysis workflows](docs/manual/workflows.md).

## Capabilities

- Density, atomic/molecular positions, RDF, continuous coordination, water
  orientation, electrode potential, and temperature.
- Full-cell periodic geometry, molecular recognition, surface references,
  interface-resolved views, and explicit uncertainty estimators.
- Trajectory/cube conversion, combination, PBC wrapping, simulation-directory
  packing, and CP2K output extraction.
- HDF5 provenance and profiles, interactive plotting, and data/figure export.

The manual separates practical workflows from derivations and documents
[scientific limitations](docs/reference/limitations.md). Run `linak --help` or a
subcommand's `--help` for the installed version's options.

## Development and documentation

```bash
python dev.py pip install -e ".[dev]"
python dev.py ruff check .
python dev.py mypy src tests
python dev.py pytest -q
```

Use a Python 3.12 environment for the documentation tools:

```bash
python dev.py pip install -e ".[docs]"
python dev.py --script packaging/docs.py check
python dev.py http.server 8000 --bind 127.0.0.1 --directory .tmp/docs/html
```

All disposable development and documentation artifacts live under `.tmp/`.
See [development and GitHub Pages publishing](docs/development.md) for all checks,
contributing, and the one-time Pages setup. The website follows `main` and
records the documented version and revision.

Licensed under [Apache-2.0](LICENSE). Cite the version used in your research
using [CITATION.cff](CITATION.cff).
