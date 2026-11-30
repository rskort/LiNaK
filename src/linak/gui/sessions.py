"""Serializable result-opening requests and the existing plotting-session adapter."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

from ..plot.gui_session import PlotGuiSession, prepare_session

RESULT_ANALYSES = frozenset(
    {
        "density",
        "position",
        "rdf",
        "coordination",
        "potential",
        "orientation",
        "temperature",
    }
)


@dataclass(frozen=True)
class OpenRequest:
    paths: tuple[str, ...]
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_paths(cls, paths):
        return cls(tuple(os.path.abspath(os.path.expanduser(os.fspath(p))) for p in paths))

    @classmethod
    def from_args(cls, args):
        from ..cli import _normalize_source_values

        paths = [*_normalize_source_values(args.source), *_normalize_source_values(args.files)]
        options = {
            key: deepcopy(value)
            for key, value in vars(args).items()
            if key not in {"handler", "source", "files", "command", "_studio_defaults"}
        }
        source = options.get("settings_source")
        if source and not str(source).isdigit():
            options["settings_source"] = str(Path(source).expanduser().resolve())
        return cls(cls.from_paths(paths).paths, options)

    def payload(self):
        return {"paths": list(self.paths), "options": self.options}

    @classmethod
    def from_payload(cls, payload):
        if not isinstance(payload, dict):
            raise ValueError("Invalid Studio opening request.")
        paths, options = payload.get("paths"), payload.get("options", {})
        if (
            not isinstance(paths, list)
            or not 1 <= len(paths) <= 256
            or not all(isinstance(p, str) and p and Path(p).is_absolute() for p in paths)
            or not isinstance(options, dict)
        ):
            raise ValueError("Invalid Studio result paths.")
        return cls(tuple(paths), options)


def prepare_result_session(request: OpenRequest, plot_defaults: dict[str, Any]) -> PlotGuiSession:
    """Prepare a plot in a worker; never enter the CLI or a Qt event loop."""
    from .. import cli

    for value in request.paths:
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() not in {".h5", ".hdf5"}:
            raise ValueError("Open a computed LiNaK result in HDF5 format (.h5 or .hdf5).")
        analysis = cli._detect_plot_analysis_from_hdf5_source(path)
        if analysis not in RESULT_ANALYSES:
            raise ValueError(
                f"'{path.name}' is not a supported computed LiNaK result. "
                "Open density, position, RDF, coordination, potential, orientation, or temperature results."
            )
    analyses = {cli._detect_plot_analysis_from_hdf5_source(p) for p in request.paths}
    if len(analyses) != 1:
        raise ValueError("A combined plot requires results from the same analysis.")
    args = cli.build_parser().parse_args(["plot", "--files", *request.paths, "--gui"])
    allowed = set(vars(args)) - {"handler", "command", "source", "files", "gui", "dry_run"}
    unknown = set(request.options) - allowed - {"_runtime_argv", "gui", "dry_run"}
    if unknown:
        raise ValueError(f"Unsupported Studio plot options: {', '.join(sorted(unknown))}")
    for key, value in request.options.items():
        if key in allowed or key == "_runtime_argv":
            setattr(args, key, deepcopy(value))
    args._studio_defaults = deepcopy(plot_defaults)
    args._runtime_argv = tuple(getattr(args, "_runtime_argv", ()))
    return prepare_session(lambda: cli._handle_plot(args))


def prepare_document_session(request: OpenRequest, plot_defaults: dict[str, Any]):
    """Classify after the shell paints; plotting requests remain result-only."""
    if len(request.paths) == 1 and not request.options:
        import h5py
        from ..trajectory.inspection import FORMAT, TrajectorySource

        with h5py.File(request.paths[0], "r") as handle:
            marker = handle.attrs.get("linak_format", "")
            if isinstance(marker, bytes):
                marker = marker.decode()
            trajectory = marker == FORMAT
        if trajectory:
            return TrajectorySource(request.paths[0])
    return prepare_result_session(request, plot_defaults)
