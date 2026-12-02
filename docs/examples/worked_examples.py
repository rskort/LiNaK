"""Deterministic manual examples. Outputs are always supplied by the docs builder.

Each check compares a public calculation with an analytic value or conservation
identity. The tiny artificial systems teach definitions, not realistic dynamics.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.cell import Cell
from ase.data import atomic_masses, atomic_numbers
from ase.io import write

from linak.analysis.coordination import (
    CoordinationCutoffResolution,
    compute_coordination_profile,
    load_coordination_profiles,
    save_coordination_profiles,
)
from linak.analysis.density import (
    compute_density_profile,
    load_density_profiles,
    save_density_profile,
)
from linak.analysis.orientation import (
    compute_orientation_profile,
    load_orientation_profiles,
    save_orientation_profile,
)
from linak.analysis.position import (
    compute_position_profile,
    load_position_profiles,
    save_position_profiles,
)
from linak.analysis.potential import (
    BOHR_TO_ANG,
    HARTREE_TO_EV,
    compute_potential_records,
    load_potential_records,
    write_potential_records,
)
from linak.analysis.potential_reference import PotentialConfig
from linak.analysis.rdf import compute_rdf, load_rdf_profiles, save_rdf_profiles
from linak.analysis.surface import SurfaceEstimatorOptions
from linak.analysis.temperature import (
    compute_temperature_profiles,
    load_temperature_profiles,
    save_temperature_profiles,
)
from linak.analysis.uncertainty import bootstrap_interval, estimate, frame_blocks
from linak.analysis.water import molecule_positions_with_masses
from linak.cell_geometry import bin_volumes
from linak.cube_io import CubeDataset, write_cube_file
from linak.plot.fitting import execute_series_fit


def potential_fixture(path):
    """One periodic slab and one connected water gap; constant 2 eV field."""
    symbols, positions = [], []
    lateral = ((2.0, 2.0), (7.0, 2.0), (2.0, 7.0), (7.0, 7.0))
    for z in np.linspace(14, 26, 7):
        for x, y in lateral:
            symbols.append("Pt")
            positions.append((x, y, z))
    for plane, distance in enumerate(np.arange(1.5, 27, 1)):
        for x, y in lateral:
            x, y = (x + 2.5 * (plane % 2)) % 10, (y + 2.5 * (plane % 2)) % 10
            z = (26 + distance) % 40
            symbols.extend(("O", "H", "H"))
            positions.extend(((x, y, z), (x + 0.6, y, z + 0.5), (x - 0.6, y, z + 0.5)))
    atoms = Atoms(symbols, positions=positions, cell=[10, 10, 40], pbc=True)
    atoms.wrap()
    return CubeDataset(
        comment_1="Synthetic documentation example",
        comment_2="CP2K electron-energy convention; constant field",
        natoms_signed=len(atoms),
        origin_bohr=np.zeros(3),
        grid_counts_signed=np.array([2, 2, 400]),
        grid_vectors_bohr=np.diag([5, 5, 0.1]) / BOHR_TO_ANG,
        atom_numbers=atoms.numbers,
        atom_charges=np.zeros(len(atoms)),
        atom_positions_bohr=atoms.positions / BOHR_TO_ANG,
        values=np.full((2, 2, 400), 2.0 / HARTREE_TO_EV),
        source_path=str(path.resolve()),
    )


def studio_screenshots(directory, result):
    """Capture the real application with isolated preferences and offscreen Qt."""
    from PySide6.QtWidgets import QApplication
    from linak.gui.application import StudioWindow

    app = QApplication.instance() or QApplication([])
    window = StudioWindow()
    window.resize(1360, 900)
    window.show()
    app.processEvents()
    if not window.grab().save(str(directory / "studio-start.png")):
        raise AssertionError("Could not capture Studio start screen.")
    window.open_paths([str(result)])
    started = time.monotonic()
    deadline = started + 30

    def ready():
        return bool(window.results) and all(
            tab.document.ready
            and not getattr(panel, "_preview_loading", False)
            and getattr(panel, "_preview_error", None) is None
            and getattr(panel, "_preview_canvas", None) is not None
            for panel, tab in window.results.items()
        )

    while time.monotonic() < deadline:
        app.processEvents()
        if time.monotonic() - started > 1 and ready():
            break
        time.sleep(0.02)
    if not ready():
        raise AssertionError("Studio did not open the worked RDF result.")
    app.processEvents()
    if not window.grab().save(str(directory / "studio-result.png")):
        raise AssertionError("Could not capture Studio result.")
    window.hide()
    window.deleteLater()
    app.processEvents()


def run(directory: Path, figures: Path, *, verify: bool):
    directory.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    values = {}

    # GEOMETRY: independent lattice enumeration is specific to this example.
    cell = np.asarray(Cell.fromcellpar([13.8593, 10.7354, 40.7792, 90, 90, 97.4176]))
    translations = np.array([n for n in product(range(-4, 5), repeat=3) if any(n)]) @ cell
    radius = np.linalg.norm(translations, axis=1).min() / 2
    np.testing.assert_allclose(radius, 5.3677, atol=1e-10)
    edges = np.linspace(0, cell[1, 1], 12)
    volumes = bin_volumes(cell, edges, 1)
    independent_volume = 13.8593 * 10.7354 * np.sin(np.deg2rad(97.4176)) * 40.7792
    np.testing.assert_allclose(volumes.sum(), independent_volume, rtol=1e-10)
    values["conventional_rdf_radius_A"] = float(radius)
    fig, ax = plt.subplots(figsize=(6, 5))
    polygon = np.array([[0, 0], cell[0, :2], cell[0, :2] + cell[1, :2], cell[1, :2], [0, 0]])
    ax.plot(*polygon.T, color="#007f87", label="cell cross-section")
    center = (cell[0, :2] + cell[1, :2]) / 2
    for r, color, label in (
        (radius, "#ca6f1e", "half shortest translation"),
        (cell[1, 1] / 2, "#4a6572", "half minimum height"),
    ):
        ax.add_patch(plt.Circle(center, r, fill=False, color=color, linestyle="--", label=label))
    ax.set(xlabel="x (Å)", ylabel="y (Å)", aspect="equal")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "tilted-cell.svg")
    plt.close(fig)

    # DENSITY: two particles, two different lateral areas, same z bins.
    frames = [
        Atoms("Ar2", positions=[[2, 2, 2], [4, 4, 3]], cell=c, pbc=True)
        for c in ([10, 10, 10], [20, 10, 10])
    ]
    # This two-atom toy has no meaningful substrate: require maximal confidence
    # so a heuristic plane cannot replace the intended laboratory-Z example.
    raw_axis = SurfaceEstimatorOptions(low_confidence_threshold=1.0)
    density = compute_density_profile(
        frames, species="Ar", axis="z", bin_width=5, binning="cell", surface_options=raw_axis
    )
    assert density.coordinate_mode == "axis"
    expected_density = 1000 * (2 / 500 + 2 / 1000) / 2
    np.testing.assert_allclose(density.number_density[0], expected_density)
    save_density_profile(density, directory / "variable.density.h5")
    np.testing.assert_allclose(
        load_density_profiles(directory / "variable.density.h5")[0].number_density,
        density.number_density,
        rtol=1e-6,
    )
    values["number_density_first_bin_per_nm3"] = float(expected_density)

    # POSITION: a regular saved time grid and stable identities.
    position = compute_position_profile(
        frames, species="Ar", timestep_fs=2.5, surface_options=raw_axis
    )
    np.testing.assert_allclose(position.time_fs, [0, 2.5])
    np.testing.assert_allclose(position.z, [[2, 3], [2, 3]])
    save_position_profiles([position], directory / "tracked.position.h5")
    np.testing.assert_allclose(
        load_position_profiles(directory / "tracked.position.h5")[0].z, position.z
    )

    # RDF: exactly two ordered non-self pairs at 3 Å in a 1000 Å³ cell.
    pair = Atoms("Ar2", positions=[[1, 1, 1], [4, 1, 1]], cell=[10, 10, 10], pbc=True)
    rdf = compute_rdf([pair], species_a="Ar", species_b="Ar", r_max=4, bin_width=0.5, threads=1)
    k = int(np.searchsorted(rdf.bin_edges, 3, side="right") - 1)
    shell = 4 * np.pi / 3 * (rdf.bin_edges[k + 1] ** 3 - rdf.bin_edges[k] ** 3)
    np.testing.assert_allclose(rdf.g_r[k], 1000 / shell)
    np.testing.assert_allclose(np.delete(rdf.g_r, k), 0)
    tilted = pair.copy()
    tilted.set_cell(cell)
    automatic = compute_rdf([tilted], species_a="Ar", species_b="Ar", bin_width=0.05, threads=1)
    np.testing.assert_allclose(automatic.bin_edges[-1], 5.3)
    values["implemented_automatic_rdf_radius_A"] = float(automatic.bin_edges[-1])
    rdf_path = save_rdf_profiles([rdf], directory / "pair.rdf.h5")
    np.testing.assert_allclose(load_rdf_profiles(rdf_path)[0].g_r, rdf.g_r, rtol=1e-6)
    values["rdf_peak"] = float(rdf.g_r[k])

    # COORDINATION: weights at distances 2, 3, 4 Å are 1, 1/2, 0.
    neighbors = Atoms(
        "NaCl3", positions=[[1, 1, 1], [3, 1, 1], [4, 1, 1], [5, 1, 1]], cell=[20, 20, 20], pbc=True
    )
    coordination = compute_coordination_profile(
        [neighbors],
        species_a="Na",
        species_b="Cl",
        cutoff_resolution=CoordinationCutoffResolution(
            cutoff_A=3, smoothing_width_A=1, mode="direct"
        ),
    )
    np.testing.assert_allclose(coordination.coordination_number, 1.5)
    save_coordination_profiles([coordination], directory / "neighbors.coordination.h5")
    np.testing.assert_allclose(
        load_coordination_profiles(directory / "neighbors.coordination.h5")[0].coordination_number,
        1.5,
    )
    values["continuous_coordination"] = 1.5

    # ORIENTATION: a water bisector exactly along +Z gives polar cosine 1.
    water = Atoms(
        "OH2", positions=[[5, 5, 5], [5.6, 5, 5.8], [4.4, 5, 5.8]], cell=[10, 10, 10], pbc=True
    )
    orientation = compute_orientation_profile([water], bin_width=1, threads=1)
    crossing = water.copy()
    crossing.positions[:, 0] -= 4.8
    expected_com = crossing.get_center_of_mass()
    crossing.wrap()
    centers, _ = molecule_positions_with_masses(crossing, np.array([[0, 1, 2]]))
    np.testing.assert_allclose(centers[0], expected_com, atol=1e-12)
    valid = np.isfinite(orientation.cos_polar_mean)
    if not valid.any():
        raise AssertionError("Water orientation example has no valid sample.")
    np.testing.assert_allclose(orientation.cos_polar_mean[valid], 1)
    save_orientation_profile(orientation, directory / "aligned.orientation.h5")
    np.testing.assert_allclose(
        load_orientation_profiles(directory / "aligned.orientation.h5")[0].cos_polar_mean[valid], 1
    )

    # POTENTIAL: one connected periodic water reservoir, no potential-based planning.
    cube = potential_fixture(directory / "constant.cube")
    write_cube_file(cube, directory / "constant.cube")
    config = PotentialConfig(surface_elements=("Pt",), fermi_map={cube.source_path: 1.0})
    records, failures = compute_potential_records([cube], config=config, threads=1)
    if failures or not records[0].reference_valid:
        raise AssertionError(f"Synthetic water reference failed: {failures}, {records}")
    np.testing.assert_allclose(records[0].water_bulk_potential_ev, 2)
    np.testing.assert_allclose(records[0].electrode_cshe_ev, 0.35)
    shifted, errors = compute_potential_records(
        [replace(cube, values=cube.values + 4 / HARTREE_TO_EV)],
        config=replace(config, fermi_map={cube.source_path: 5.0}),
        threads=1,
    )
    if errors:
        raise AssertionError(errors)
    np.testing.assert_allclose(shifted[0].electrode_cshe_ev, 0.35)
    write_potential_records(records, directory / "constant.potential.h5", append=False)
    np.testing.assert_allclose(
        load_potential_records(directory / "constant.potential.h5")[0].electrode_cshe_ev, 0.35
    )
    values["electrode_cshe_V"] = 0.35

    # TEMPERATURE: opposite velocities have zero COM; changing DOF doubles T.
    velocity = directory / "demo-vel-1.xyz"
    velocity.write_text(
        "2\ni = 0, time = 0.0\nAr 0.001 0 0\nAr -0.001 0 0\n"
        "2\ni = 1, time = 2.5\nAr 0.001 0 0\nAr -0.001 0 0\n",
        encoding="utf-8",
    )
    temperature = compute_temperature_profiles(
        velocity, velocity_unit="angstrom/fs", group_by="elements"
    )
    corrected = compute_temperature_profiles(
        velocity, velocity_unit="angstrom/fs", group_by="elements", remove_com=True
    )
    mass = atomic_masses[atomic_numbers["Ar"]] * 1.66053906660e-27
    expected_temperature = mass * 100**2 / (3 * 1.380649e-23)
    np.testing.assert_allclose(temperature[0].temperature_K, expected_temperature)
    np.testing.assert_allclose(corrected[0].temperature_K, 2 * expected_temperature)
    save_temperature_profiles(temperature, directory / "kinetic.temperature.h5")
    np.testing.assert_allclose(
        load_temperature_profiles(directory / "kinetic.temperature.h5")[0].temperature_K,
        expected_temperature,
        rtol=1e-6,
    )
    values["kinetic_temperature_K"] = float(expected_temperature)

    # STATISTICS AND FITS: independent expected values, not another copy of a kernel.
    numerator = np.array([[2.0], [6.0]])
    denominator = np.array([[1.0], [2.0]])
    np.testing.assert_allclose(estimate(numerator.sum(axis=0), denominator.sum(axis=0)), 8 / 3)
    np.testing.assert_allclose(
        estimate(np.array([[1.0, -9.0]]), np.array([[1.0, 9.0]]), "side_mean"), 0
    )
    blocks = frame_blocks(np.arange(200, dtype=float).reshape(-1, 1))
    interval = bootstrap_interval(blocks, confidence=0.95, repeats=1000, seed=0)
    repeated = bootstrap_interval(blocks, confidence=0.95, repeats=1000, seed=0)
    np.testing.assert_allclose(interval.lower, repeated.lower)
    if not (interval.lower[0] <= 99.5 <= interval.upper[0]):
        raise AssertionError("Block interval does not contain this example mean.")
    fit = execute_series_fit(
        np.arange(6.0),
        2 * np.arange(6.0) + 1,
        fit_config={"fit_enabled": True, "fit_type": "linear"},
    )
    np.testing.assert_allclose(fit["parameters"]["slope"], 2)
    np.testing.assert_allclose(fit["parameters"]["intercept"], 1)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    axes[0].stairs(density.number_density, density.bin_edges, color="#007f87")
    axes[0].set(xlabel="z (Å)", ylabel="Ar density (atoms/nm³)")
    axes[1].plot(rdf.bin_centers, rdf.g_r, "o-", color="#007f87")
    axes[1].set(xlabel="r (Å)", ylabel="g(r)")
    axes[2].plot(temperature[0].time_fs, temperature[0].temperature_K, "o-", label="3N DOF")
    axes[2].plot(corrected[0].time_fs, corrected[0].temperature_K, "o-", label="3N−3 DOF")
    axes[2].set(xlabel="time (fs)", ylabel="T (K)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "worked-results.svg")
    plt.close(fig)
    (figures / "values.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")

    if verify:
        write(directory / "pair.xyz", [pair, pair], format="extxyz")
        commands = [
            [
                "apply",
                "convert",
                str(directory / "pair.xyz"),
                "--timestep",
                "2.5",
                "--output",
                str(directory / "cli.traj.h5"),
            ],
            [
                "compute",
                "rdf",
                str(directory / "cli.traj.h5"),
                "--species",
                "Ar",
                "Ar",
                "--r-max",
                "4",
                "--bin-width",
                "0.5",
                "--output",
                str(directory / "cli.rdf.h5"),
            ],
            [
                "plot",
                str(directory / "cli.rdf.h5"),
                "--no-gui",
                "--no-show",
                "--output",
                str(directory / "cli.svg"),
            ],
            ["hdf5", "info", str(directory / "cli.rdf.h5")],
        ]
        for index, command in enumerate(commands):
            result = subprocess.run(
                [sys.executable, "-m", "linak.cli", *command],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            (directory / f"cli-{index}.log").write_text(
                result.stdout + result.stderr, encoding="utf-8"
            )
            if result.returncode:
                raise AssertionError(
                    f"Documented CLI example failed: {command}; see {directory / f'cli-{index}.log'}"
                )
        np.testing.assert_allclose(
            load_rdf_profiles(directory / "cli.rdf.h5")[0].g_r, rdf.g_r, rtol=1e-6
        )
    studio_screenshots(figures, rdf_path)
    print(
        "Worked examples checked: full-cell geometry, seven analyses, storage, bootstrap, and fit."
    )
