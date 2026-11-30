"""Open all supported results with the portable executable, without Python on PATH."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dev import configure_environment  # noqa: E402 - allow running this script directly

configure_environment()


def write_fixtures(folder: Path) -> list[Path]:
    from ase import Atoms
    import numpy as np
    from linak.analysis.density import compute_all_density_profiles, save_density_profiles
    from linak.analysis.position import compute_position_profile, save_position_profile
    from linak.analysis.coordination import (
        CoordinationCutoffResolution,
        compute_coordination_profile,
        save_coordination_profile,
    )
    from linak.analysis.orientation import compute_orientation_profile, save_orientation_profile
    from linak.analysis.rdf import RDFProfile, save_rdf_profile
    from linak.analysis.temperature import TemperatureProfile, save_temperature_profiles
    from linak.analysis.potential import PotentialRecord, write_potential_records
    from linak.plot.mappings.density_mapping import density_plot_options_to_view_mapping
    from linak.plot.profile_persistence import (
        build_plot_profile_payload,
        serialize_plot_view_mapping,
    )
    from linak.plot.plot_settings import write_plot_profile

    frame = Atoms(
        "PtPtOHHOHH",
        positions=[
            [1, 1, 2],
            [3, 1, 2],
            [2, 3, 4],
            [2.7, 3, 4.6],
            [1.3, 3, 4.6],
            [6, 5, 6],
            [6.7, 5, 6.6],
            [5.3, 5, 6.6],
        ],
        cell=[10, 10, 15],
        pbc=True,
    )
    frames = [frame, frame.copy()]
    surface = {"surface_mode": "rough", "surface_elements": ["Pt"]}
    paths = {
        name: folder / f"smoke.{name}.h5"
        for name in (
            "density",
            "position",
            "coordination",
            "orientation",
            "rdf",
            "temperature",
            "potential",
        )
    }
    save_density_profiles(
        compute_all_density_profiles(
            frames, species="all", surface_axis="z", bin_width=0.5, outputs="all", **surface
        ),
        paths["density"],
    )
    save_position_profile(
        compute_position_profile(frames, species="O", **surface), paths["position"]
    )
    save_coordination_profile(
        compute_coordination_profile(
            frames,
            species_a="O",
            species_b="H",
            cutoff_resolution=CoordinationCutoffResolution(1.0, 0.4, "direct"),
            **surface,
        ),
        paths["coordination"],
    )
    save_orientation_profile(
        compute_orientation_profile(frames, bin_width=0.5, **surface), paths["orientation"]
    )
    save_rdf_profile(
        RDFProfile(
            "O", "H", np.array([0.0, 1.0, 2.0]), np.array([0.5, 1.5]), np.array([1.0, 2.0]), 2
        ),
        paths["rdf"],
    )
    values = np.arange(3.0)
    save_temperature_profiles(
        [
            TemperatureProfile(
                "O",
                "element",
                values.astype(int),
                values.astype(int),
                values,
                values / 1000,
                values + 300,
                3,
                "smoke",
                element="O",
            )
        ],
        paths["temperature"],
    )
    write_potential_records(
        [
            PotentialRecord(
                id=1,
                source="smoke",
                source_dir="smoke",
                output_out="output.out",
                efermi_ev=1.1,
                water_bulk_potential_ev=2.1,
                electrode_cshe_ev=0.1,
                status="ok",
                error=None,
            )
        ],
        paths["potential"],
        append=False,
    )
    write_plot_profile(
        paths["density"],
        "plot:density",
        build_plot_profile_payload(
            "plot:density",
            {
                "view_mapping": serialize_plot_view_mapping(
                    density_plot_options_to_view_mapping(x_mode="y")
                ),
                "title": "Saved density profile",
                "dpi": 250,
            },
        ),
    )
    from linak.trajectory.io import write_trajectory

    trajectory = folder / "smoke.traj.h5"
    write_trajectory(frames, trajectory)
    return [*paths.values(), trajectory]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / ".tmp" / "portable-smoke",
    )
    args = parser.parse_args()
    executable = args.executable.resolve(strict=True)
    directory = (args.workdir / ("run-" + uuid4().hex)).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    paths = write_fixtures(directory)
    before = {path: path.read_bytes() for path in paths}
    report = directory / "report.json"
    env = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        MPLBACKEND="Agg",
        LINAK_STUDIO_SETTINGS_PATH=str(directory / "preferences.ini"),
        LINAK_STUDIO_INSTANCE_NAME="linak-portable-smoke-" + str(os.getpid()),
        LINAK_STUDIO_SMOKE_REPORT=str(report),
        LINAK_STUDIO_LOG_DIRECTORY=str(directory / "logs"),
        PATH=str(Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32"),
        PYTHONPATH="",
        PYTHONHOME="",
    )
    completed = subprocess.run(
        [str(executable), *map(str, paths)],
        cwd=directory,
        env=env,
        capture_output=True,
        timeout=130,
        check=False,
    )
    if completed.returncode or not report.is_file():
        raise RuntimeError(
            f"Portable app failed ({completed.returncode}): {completed.stderr.decode(errors='replace')}"
        )
    result = json.loads(report.read_text(encoding="utf-8"))
    from linak import __version__

    assert result["frozen"] and result["version"] == __version__ and result["icon"], result
    assert result["error"] is None, result
    assert result["navigation"] == ["File", "View", "Settings…", "Help"], result
    assert result["settings_sections"] == ["General", "Plot Defaults", "Export"], result
    assert result["settings_fields"] >= 29 and result["start_screen"], result
    assert len(result["tabs"]) == 8, result
    for tab in result["tabs"]:
        assert not tab["draw_failed"] and Path(tab["image"]).stat().st_size > 0, tab
        if tab["analysis"] == "density":
            assert tab["saved_mapping"]["fixed_values"]["x_mode"] == "y", tab
            assert tab["density_color_logic"] == "passed", tab
        if tab["analysis"] == "trajectory":
            assert tab["frame"] == tab["frames"] - 1, tab
            assert tab["rendered_atoms"] == tab["atoms"], tab
    assert all(path.read_bytes() == before[path] for path in paths), (
        "Opening/export changed a result file"
    )
    print(
        json.dumps(
            {
                "executable": str(executable),
                "supported_results": 7,
                "trajectory_viewer": "passed",
                "saved_profiles": "passed",
                "report": str(report),
            }
        )
    )


if __name__ == "__main__":
    main()
