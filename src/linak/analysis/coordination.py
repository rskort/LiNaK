"""Continuous coordination-number analysis routines."""

from __future__ import annotations

from ..plot.rendering import PlotFigure

from ..plot.settings_validation import validate_source_descriptor

from ..cell_geometry import ProfileCellGeometry, profile_geometry_datasets

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import islice
from ..parallel import analysis_execution, batches, bounded_map, frame_batch_size, stage_workers
from ..runtime_resources import MIB, resolve_resource_policy
import logging
from pathlib import Path
from typing import Any

from ase import Atoms
from ase.neighborlist import neighbor_list
import numpy as np
from scipy.interpolate import PchipInterpolator

from ..plot.data_contract import PlotDataContract, PlotViewMapping
from ..plot.mappings.coordination_mapping import resolve_coordination_plot_mapping
from ..plot.plotting import (
    DEFAULT_PLOT_STYLE,
    PlotStyle,
    _apply_plot_grid,
    _apply_minor_tick_modes,
    _axis_tick_params,
    _extract_tick_controls,
    _resolve_tick_visibility,
    _render_plot_annotations,
    _sanitize_line_collection_kwargs,
    configure_matplotlib_backend,
    format_axis_label_units,
    plot_line_series,
    plot_multi_line_series,
    resolve_explicit_plot_text,
    resolve_series_labels,
)
from ..progress import ProgressBar
from ..storage.hdf5_utils import (
    write_linak_hdf5,
)
from .common import (
    available_element_species,
    frame_has_usable_cell as _common_frame_has_usable_cell,
    grouped_raw_species_for_split_elements,
    is_molecule_species_label,
    optional_cell_lengths as _optional_cell_lengths,
    optional_finite_float as _optional_finite_float,
    read_profile_payloads,
    read_profile_payloads_by_index,
    select_species_indices as _select_indices,
    use_multi_series_plot,
    validate_stable_atom_layout as _validate_stable_atom_layout,
    write_profile_collection,
)
from ..utils import ensure_positive
from .position import (
    _build_xy_segments,
    _compute_position_profiles_for_labels,
    compute_position_profile,
)
from .surface import (
    surface_distance_label,
    _surface_estimate_datasets,
    _surface_estimate_from_payload,
    _surface_metadata_payload,
    _surface_metadata_view,
    _surface_reference_datasets,
    _surface_reference_from_payload,
    _surface_reference_metadata,
    SurfaceEstimate,
    SurfaceEstimatorOptions,
    SurfaceReference,
)
from ..working_arrays import working_array
from .rdf import (
    _accumulate_rdf_pair_collection,
    _auto_r_max_from_frames,
    _canonical_rdf_pair,
)
from .schema import build_profile_metadata

from .entities import (
    EntityResolver,
    entity_distances,
    is_molecular,
    pair_label,
    molecule_metadata,
    read_molecule_metadata,
)
from .position import (
    PositionProfile,
    _distance_components_for_axis_matrix,
    _position_surface_context,
    _position_time_arrays,
    _position_cell_arrays,
    _resolve_cell_lengths_from_frames,
)

from .uncertainty import time_step_fs

_normalize_species = pair_label

LOGGER = logging.getLogger(__name__)
_DEFAULT_DISTANCE_BIN_WIDTH_A = 0.25
_DEFAULT_CUTOFF_SMOOTHING_WIDTH_A = 0.50
_DEFAULT_RDF_BIN_WIDTH_A = 0.05
_DEFAULT_RDF_SMOOTHING_SIGMA_A = 0.10
_MIN_FIT_POINTS = 3
_FIT_HALF_WINDOW_POINTS = 3
_COORD_DENSE_PAIR_THRESHOLD = 200_000
_COORD_MAX_DISTANCE_VALUES_PER_CHUNK = 2_000_000
_COORD_BACKEND_DENSE = "dense_chunked_orthorhombic"
_COORD_BACKEND_NEIGHBOR = "framewise_periodic_neighbor_list"
_COORD_BACKEND_GENERIC = "framewise_generic"


@dataclass(frozen=True)
class CoordinationCutoffResolution:
    """Resolved cutoff and optional RDF provenance."""

    cutoff_A: float
    smoothing_width_A: float
    mode: str
    rdf_bin_centers_A: np.ndarray | None = None
    rdf_g_r: np.ndarray | None = None
    rdf_g_r_smoothed: np.ndarray | None = None
    rdf_peak_A: float | None = None
    rdf_minimum_A: float | None = None
    rdf_sampled_frame_index: np.ndarray | None = None
    rdf_source_path: str | None = None
    diagnostic_plot_path: str | None = None


@dataclass(frozen=True)
class CoordinationProfile(ProfileCellGeometry):
    """Container for a continuous coordination-number trajectory."""

    species_a: str
    species_b: str
    axis: str
    atom_indices: np.ndarray
    frame_index: np.ndarray
    step: np.ndarray
    time_fs: np.ndarray
    time_ps: np.ndarray
    distance_to_surface: np.ndarray
    coordination_number: np.ndarray
    n_frames: int
    n_atoms: int
    coordinate_mode: str = "axis"
    surface_position: float | None = None
    surface_position_std: float | None = None
    surface_position_per_frame: np.ndarray | None = None
    surface_estimate: SurfaceEstimate | None = None
    surface_reference: SurfaceReference | None = None
    distance_to_top_surface: np.ndarray | None = None
    distance_to_bottom_surface: np.ndarray | None = None
    interface_side: np.ndarray | None = None
    axis_coordinate: np.ndarray | None = None
    cell_lengths_angstrom: tuple[float, float, float] | None = None
    cell_matrices_angstrom: np.ndarray | None = None
    cell_origins_angstrom: np.ndarray | None = None
    cell_pbc: np.ndarray | None = None
    periodic_crossings: np.ndarray | None = None
    cutoff_A: float | None = None
    cutoff_smoothing_width_A: float | None = None
    cutoff_mode: str = "direct"
    cutoff_rdf_bin_centers_A: np.ndarray | None = None
    cutoff_rdf_g_r: np.ndarray | None = None
    cutoff_rdf_g_r_smoothed: np.ndarray | None = None
    cutoff_rdf_peak_A: float | None = None
    cutoff_rdf_minimum_A: float | None = None
    cutoff_rdf_sampled_frame_index: np.ndarray | None = None
    cutoff_rdf_source_path: str | None = None
    cutoff_diagnostic_plot_path: str | None = None
    molecular_metadata: dict[str, Any] | None = None


def _frame_has_usable_cell(frame: Atoms) -> bool:
    """Preserve coordination's periodic-cell requirement."""
    return _common_frame_has_usable_cell(frame, require_all_pbc=True)


@dataclass(frozen=True)
class _CoordinationSelectionCache:
    """Stable per-run center/neighbor selection metadata reused across frames."""

    center_indices: np.ndarray
    neighbor_indices: np.ndarray
    center_lookup: np.ndarray
    center_mask: np.ndarray
    neighbor_mask: np.ndarray
    same_selection: bool
    center_count: int
    neighbor_count: int
    pair_count: int


def _ordered_coordination_pairs_from_frames(frames: Sequence[Atoms]) -> list[tuple[str, str]]:
    """Return the ordered center->neighbor species pairs for bare collection mode."""
    species_labels = [
        *available_element_species(frames),
        *(f"species:{label}" for label in grouped_raw_species_for_split_elements(frames)),
    ]
    if not species_labels:
        raise ValueError("No elements found in trajectory.")
    return [(species_a, species_b) for species_a in species_labels for species_b in species_labels]


def _unique_physical_coordination_pairs(
    ordered_pairs: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Return unique unordered RDF reference pairs needed by coordination pairs."""
    unique_pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for species_a, species_b in ordered_pairs:
        pair = _canonical_rdf_pair(species_a, species_b)
        if pair in seen:
            continue
        seen.add(pair)
        unique_pairs.append(pair)
    return unique_pairs


def _normalize_axis(axis: str | None) -> str:
    token = "z" if axis is None else str(axis).strip().lower()
    if token not in {"x", "y", "z"}:
        raise ValueError("Axis must be one of: x, y, z.")
    return token


def _normalize_component_token(component: str) -> str:
    token = str(component).strip().lower().replace("_", "-")
    if token in {"distance", "time", "time-distance"}:
        return token
    if token in {"distance-time", "trajectory", "heatmap"}:
        return "time-distance"
    raise ValueError(
        f"Unsupported coordination component '{component}'. "
        "Choose 'distance', 'time', or 'heatmap'."
    )


def _build_coordination_selection_cache(
    *,
    frame: Atoms,
    center_species: str,
    neighbor_species: str,
    center_indices: np.ndarray | None = None,
) -> _CoordinationSelectionCache:
    """Build stable selection metadata reused across one coordination run."""
    resolved_center_indices = (
        _select_indices(frame, center_species)
        if center_indices is None
        else np.asarray(center_indices, dtype=int)
    )
    resolved_neighbor_indices = _select_indices(frame, neighbor_species)
    same_selection = center_species == neighbor_species
    if same_selection and not np.array_equal(resolved_center_indices, resolved_neighbor_indices):
        raise ValueError(
            "Same-species coordination requires identical center and neighbor index ordering."
        )

    center_count = int(resolved_center_indices.size)
    neighbor_count = int(resolved_neighbor_indices.size)
    if center_count == 0:
        raise ValueError(
            f"No center atoms found for species '{center_species}' in the reference frame."
        )
    if neighbor_count == 0:
        raise ValueError(
            f"No neighbor atoms found for species '{neighbor_species}' in the reference frame."
        )

    center_lookup = np.full(len(frame), -1, dtype=int)
    center_lookup[resolved_center_indices] = np.arange(center_count, dtype=int)
    center_mask = np.zeros(len(frame), dtype=bool)
    center_mask[resolved_center_indices] = True
    neighbor_mask = np.zeros(len(frame), dtype=bool)
    neighbor_mask[resolved_neighbor_indices] = True

    return _CoordinationSelectionCache(
        center_indices=resolved_center_indices,
        neighbor_indices=resolved_neighbor_indices,
        center_lookup=center_lookup,
        center_mask=center_mask,
        neighbor_mask=neighbor_mask,
        same_selection=same_selection,
        center_count=center_count,
        neighbor_count=neighbor_count,
        pair_count=max(
            0,
            center_count * neighbor_count - (center_count if same_selection else 0),
        ),
    )


def _ensure_nonnegative(name: str, value: float) -> float:
    parsed = float(value)
    if not np.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{name} must be >= 0.")
    return parsed


def _gaussian_kernel(*, sigma_bins: float) -> np.ndarray:
    sigma = max(float(sigma_bins), 1.0e-12)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return kernel / np.sum(kernel)


def _gaussian_smooth(values: np.ndarray, *, sigma_bins: float) -> np.ndarray:
    if values.size <= 2:
        return np.asarray(values, dtype=float)
    if float(sigma_bins) <= 1.0e-12:
        return np.asarray(values, dtype=float)
    kernel = _gaussian_kernel(sigma_bins=sigma_bins)
    padded = np.pad(np.asarray(values, dtype=float), (kernel.size // 2,), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _find_first_peak_index(x: np.ndarray, y: np.ndarray) -> int:
    if x.size != y.size or x.size < 3:
        raise ValueError("Need at least three RDF points to resolve a peak.")
    candidates = [
        index
        for index in range(1, y.size - 1)
        if y[index] >= y[index - 1] and y[index] > y[index + 1]
    ]
    if not candidates:
        return int(np.argmax(y))
    positive_candidates = [index for index in candidates if x[index] > 0.0]
    return positive_candidates[0] if positive_candidates else candidates[0]


def _find_first_minimum_index(y: np.ndarray, *, start_index: int) -> int | None:
    if y.size < 3:
        raise ValueError("Need at least three RDF points to resolve a minimum.")
    candidates = [
        index
        for index in range(max(1, start_index + 1), y.size - 1)
        if y[index] <= y[index - 1] and y[index] < y[index + 1]
    ]
    if candidates:
        return candidates[0]
    if start_index + 1 >= y.size - 1:
        return None
    discrete_minimum = int(start_index + 1 + np.argmin(y[start_index + 1 :]))
    if discrete_minimum >= y.size - 1:
        return None
    return discrete_minimum


def _validate_resolved_cutoff(
    *,
    x: np.ndarray,
    smoothed: np.ndarray,
    peak_index: int,
    minimum_index: int | None,
    cutoff_A: float,
) -> None:
    if peak_index < 0 or peak_index >= x.size - 1:
        raise ValueError("Unable to resolve a valid first RDF peak before the cutoff region.")
    if minimum_index is None:
        raise ValueError("Unable to resolve a valid first RDF minimum after the first peak.")
    if minimum_index <= peak_index:
        raise ValueError("Resolved RDF minimum does not lie after the first peak.")
    if not np.isfinite(cutoff_A) or cutoff_A <= 0.0:
        raise ValueError("Resolved coordination cutoff must be finite and positive.")
    lower = float(np.min(x))
    upper = float(np.max(x))
    if cutoff_A < lower or cutoff_A > upper:
        raise ValueError("Resolved coordination cutoff lies outside the RDF range.")
    if cutoff_A <= float(x[peak_index]):
        raise ValueError("Resolved coordination cutoff must lie after the first RDF peak.")
    if not np.all(np.isfinite(smoothed)):
        raise ValueError("Smoothed RDF contains non-finite values in the cutoff-resolution window.")


def _fit_local_quadratic_minimum(
    x: np.ndarray,
    y: np.ndarray,
    *,
    center_index: int,
) -> float:
    start = max(0, center_index - _FIT_HALF_WINDOW_POINTS)
    stop = min(x.size, center_index + _FIT_HALF_WINDOW_POINTS + 1)
    x_window = np.asarray(x[start:stop], dtype=float)
    y_window = np.asarray(y[start:stop], dtype=float)
    if x_window.size < _MIN_FIT_POINTS:
        return float(x[center_index])

    coeffs = np.polyfit(x_window, y_window, deg=2)
    a, b, _c = coeffs
    if not np.isfinite(a) or abs(a) <= 1.0e-12 or a <= 0.0:
        return float(x[center_index])

    vertex = -b / (2.0 * a)
    lower = float(np.min(x_window))
    upper = float(np.max(x_window))
    if not np.isfinite(vertex):
        return float(x[center_index])
    return float(np.clip(vertex, lower, upper))


def _fit_local_raw_minimum(
    x: np.ndarray,
    y: np.ndarray,
    *,
    center_index: int,
) -> tuple[float, float]:
    start = max(0, center_index - _FIT_HALF_WINDOW_POINTS)
    stop = min(x.size, center_index + _FIT_HALF_WINDOW_POINTS + 1)
    x_window = np.asarray(x[start:stop], dtype=float)
    y_window = np.asarray(y[start:stop], dtype=float)
    finite_mask = np.isfinite(x_window) & np.isfinite(y_window)
    x_window = x_window[finite_mask]
    y_window = y_window[finite_mask]
    if x_window.size < 3:
        x_value = float(x[center_index])
        y_value = float(y[center_index])
        return x_value, y_value

    try:
        interpolator = PchipInterpolator(x_window, y_window, extrapolate=False)
        sample_count = max(256, int((x_window.size - 1) * 128))
        center_x = float(x[center_index])
        lower_bound = float(x[max(center_index - 1, 0)])
        upper_bound = float(x[min(center_index + 1, x.size - 1)])
        lower_bound = max(lower_bound, float(x_window[0]))
        upper_bound = min(upper_bound, float(x_window[-1]))
        if (
            not np.isfinite(lower_bound)
            or not np.isfinite(upper_bound)
            or lower_bound >= upper_bound
        ):
            lower_bound = max(center_x, float(x_window[0]))
            upper_bound = float(x_window[-1])
        x_dense = np.linspace(lower_bound, upper_bound, sample_count, dtype=float)
        y_dense = np.asarray(interpolator(x_dense), dtype=float)
        finite_dense = np.isfinite(y_dense)
        if not np.any(finite_dense):
            raise ValueError("No finite interpolated RDF samples were produced.")
        x_dense = x_dense[finite_dense]
        y_dense = y_dense[finite_dense]
        minimum_index = int(np.argmin(y_dense))
        return float(x_dense[minimum_index]), float(y_dense[minimum_index])
    except Exception:
        local_index = int(np.argmin(y_window))
        return float(x_window[local_index]), float(y_window[local_index])


def _compute_reference_rdf_pairs(
    frames: Sequence[Atoms],
    *,
    pairs: Sequence[tuple[str, str]],
    r_max: float | None,
    bin_width: float,
    oh_cutoff: float = 1.27,
    oh_topology_backend: str = "auto",
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Compute full-trajectory reference RDF curves for one or more physical pairs."""
    if not frames:
        raise ValueError("At least one trajectory frame is required.")

    unique_pairs = _unique_physical_coordination_pairs(
        [(str(species_a), str(species_b)) for species_a, species_b in pairs]
    )
    if not unique_pairs:
        raise ValueError("At least one coordination pair is required.")

    (
        accumulated_pairs,
        bin_edges,
        _shell_volumes,
        counts_by_pair,
        expected_by_pair,
        _selection_cache_by_pair,
        _statistics_by_pair,
    ) = _accumulate_rdf_pair_collection(
        frames,
        pairs=unique_pairs,
        r_max=r_max,
        bin_width=float(bin_width),
        progress_desc="Coordination cutoff RDF",
        oh_cutoff=oh_cutoff,
        oh_topology_backend=oh_topology_backend,
    )
    if accumulated_pairs != unique_pairs:
        raise ValueError("Full coordination RDF accumulation changed pair ordering.")

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    resolved: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for pair in unique_pairs:
        counts = np.asarray(counts_by_pair[pair], dtype=float)
        expected = np.asarray(expected_by_pair[pair], dtype=float)
        g_r = np.full_like(counts, np.nan, dtype=float)
        finite_mask = expected > 0.0
        g_r[finite_mask] = counts[finite_mask] / expected[finite_mask]
        resolved[pair] = (np.asarray(bin_centers, dtype=float), g_r)
    return resolved


def _resolve_reference_rdf_r_max(
    frames: Sequence[Atoms],
    *,
    r_max: float | None,
) -> float:
    if r_max is not None:
        ensure_positive("r_max", r_max)
        return float(r_max)
    resolved_r_max = _auto_r_max_from_frames(frames)
    ensure_positive("r_max", resolved_r_max)
    return float(resolved_r_max)


def _build_reference_rdf_config(
    selected_frames: list[tuple[int, Atoms]],
    *,
    species_a: str,
    species_b: str,
    r_max: float | None,
    bin_width: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not selected_frames:
        raise ValueError("No frames were selected for RDF cutoff resolution.")
    ensure_positive("bin_width", bin_width)

    frame_objects = [frame for _frame_index, frame in selected_frames]
    resolved_r_max = _resolve_reference_rdf_r_max(frame_objects, r_max=r_max)
    n_bins = max(1, int(np.floor(float(resolved_r_max) / float(bin_width))))
    effective_r_max = float(n_bins) * float(bin_width)
    bin_edges = np.linspace(0.0, effective_r_max, n_bins + 1, dtype=float)
    return (
        bin_edges,
        {
            "species_a": _normalize_species(species_a),
            "species_b": _normalize_species(species_b),
            "r_max": float(effective_r_max),
            "bin_width": float(bin_width),
        },
    )


def _accumulate_reference_rdf_contributions(
    selected_frames: list[tuple[int, Atoms]],
    *,
    config: Mapping[str, Any] | Any,
    progress: ProgressBar | None = None,
    worker_count: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    del worker_count
    if isinstance(config, Mapping):
        resolved_species_a = str(config["species_a"])
        resolved_species_b = str(config["species_b"])
        resolved_r_max = float(config["r_max"])
        resolved_bin_width = float(config["bin_width"])
    else:
        resolved_species_a = str(config.species_a)
        resolved_species_b = str(config.species_b)
        resolved_r_max = float(config.r_max)
        resolved_bin_width = float(config.bin_width)

    if not selected_frames:
        n_bins = max(1, int(np.floor(float(resolved_r_max) / float(resolved_bin_width))))
        counts_accum = np.zeros(n_bins, dtype=float)
        return counts_accum, np.zeros_like(counts_accum)

    frame_objects = [frame for _frame_index, frame in selected_frames]
    (
        unique_pairs,
        bin_edges,
        _shell_volumes,
        counts_by_pair,
        expected_by_pair,
        _selection_cache,
        _statistics_by_pair,
    ) = _accumulate_rdf_pair_collection(
        frame_objects,
        pairs=[(resolved_species_a, resolved_species_b)],
        r_max=resolved_r_max,
        bin_width=resolved_bin_width,
        progress_desc=None,
    )
    pair = _canonical_rdf_pair(resolved_species_a, resolved_species_b)
    if progress is not None:
        progress.update(len(selected_frames))
    if unique_pairs != [pair]:
        raise ValueError("Reference RDF accumulation returned unexpected pair selection.")
    return (
        np.asarray(counts_by_pair[pair], dtype=float),
        np.asarray(expected_by_pair[pair], dtype=float),
    )


def _compute_reference_rdf(
    frames: Sequence[Atoms],
    *,
    species_a: str,
    species_b: str,
    frame_indices: np.ndarray,
    r_max: float | None,
    bin_width: float,
) -> tuple[np.ndarray, np.ndarray]:
    if not frames:
        raise ValueError("At least one trajectory frame is required.")

    selected_frames = [(int(index), frames[int(index)]) for index in frame_indices.tolist()]
    bin_edges, config = _build_reference_rdf_config(
        selected_frames,
        species_a=species_a,
        species_b=species_b,
        r_max=r_max,
        bin_width=float(bin_width),
    )
    with ProgressBar(
        desc=f"Coordination cutoff RDF ({species_a}-{species_b})",
        total=len(selected_frames),
        unit="frame",
    ) as progress:
        counts_accum, expected_accum = _accumulate_reference_rdf_contributions(
            selected_frames,
            config=config,
            progress=progress,
        )

    g_r = np.full_like(counts_accum, np.nan, dtype=float)
    non_zero = expected_accum > 0.0
    g_r[non_zero] = counts_accum[non_zero] / expected_accum[non_zero]
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return np.asarray(bin_centers, dtype=float), np.asarray(g_r, dtype=float)


def _resolve_cutoff_from_rdf_curve(
    *,
    bin_centers_A: np.ndarray,
    g_r: np.ndarray,
    smoothing_sigma_A: float,
) -> tuple[np.ndarray, float, float, float]:
    if bin_centers_A.size != g_r.size:
        raise ValueError("RDF bin centers and g(r) arrays must have matching sizes.")
    finite_mask = np.isfinite(bin_centers_A) & np.isfinite(g_r)
    finite_bin_centers = np.asarray(bin_centers_A[finite_mask], dtype=float)
    finite_g_r = np.asarray(g_r[finite_mask], dtype=float)
    if finite_bin_centers.size < 3:
        raise ValueError("Need at least three finite RDF bins to resolve a coordination cutoff.")

    diffs = np.diff(finite_bin_centers)
    if diffs.size == 0:
        raise ValueError("Need at least two RDF bins to resolve smoothing width.")
    if np.any(~np.isfinite(diffs)) or np.any(diffs <= 0.0):
        raise ValueError("RDF bin centers must be strictly increasing in the valid cutoff region.")
    mean_bin_width = float(np.mean(diffs))
    sigma_bins = float(smoothing_sigma_A) / max(mean_bin_width, 1.0e-12)
    smoothed = _gaussian_smooth(finite_g_r, sigma_bins=sigma_bins)
    peak_index = _find_first_peak_index(finite_bin_centers, smoothed)
    minimum_index = _find_first_minimum_index(smoothed, start_index=peak_index)
    if minimum_index is None:
        raise ValueError("Unable to resolve a valid first RDF minimum after the first peak.")
    cutoff_A, cutoff_g_r = _fit_local_raw_minimum(
        finite_bin_centers,
        finite_g_r,
        center_index=minimum_index,
    )
    _validate_resolved_cutoff(
        x=finite_bin_centers,
        smoothed=np.asarray(smoothed, dtype=float),
        peak_index=peak_index,
        minimum_index=minimum_index,
        cutoff_A=cutoff_A,
    )
    full_smoothed = np.full(g_r.shape, np.nan, dtype=float)
    full_smoothed[finite_mask] = smoothed
    return full_smoothed, float(finite_bin_centers[peak_index]), cutoff_A, float(cutoff_g_r)


def _save_cutoff_diagnostic_plot(
    *,
    output: str | Path,
    bin_centers_A: np.ndarray,
    g_r: np.ndarray,
    g_r_smoothed: np.ndarray,
    peak_A: float,
    minimum_A: float,
    minimum_g_r: float | None,
    species_a: str,
    species_b: str,
) -> Path:
    import matplotlib

    pyplot_module = matplotlib.pyplot if hasattr(matplotlib, "pyplot") else None
    if pyplot_module is None:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=DEFAULT_PLOT_STYLE.figure_size, FigureClass=PlotFigure)
    ax.plot(bin_centers_A, g_r, label="RDF", color="#4c6a92", lw=1.6)
    ax.plot(bin_centers_A, g_r_smoothed, label="Smoothed RDF", color="#d07b29", lw=2.2)
    ax.axvline(minimum_A, color="#b22222", linestyle="--", lw=1.5, label="Cutoff")
    ax.scatter(
        [peak_A],
        [float(np.interp(peak_A, bin_centers_A, g_r_smoothed))],
        color="#2f855a",
        zorder=3,
    )
    ax.scatter(
        [minimum_A],
        [
            float(minimum_g_r)
            if minimum_g_r is not None and np.isfinite(minimum_g_r)
            else float(np.interp(minimum_A, bin_centers_A, g_r))
        ],
        color="#b22222",
        zorder=3,
    )
    ax.set_xlabel(
        format_axis_label_units("r (Angstrom)"),
        fontsize=DEFAULT_PLOT_STYLE.label_font_size,
    )
    ax.set_ylabel("g(r)", fontsize=DEFAULT_PLOT_STYLE.label_font_size)
    ax.set_title(
        f"{species_a}-{species_b} cutoff reference RDF",
        fontsize=DEFAULT_PLOT_STYLE.title_font_size,
    )
    ax.grid(
        DEFAULT_PLOT_STYLE.grid,
        linestyle=DEFAULT_PLOT_STYLE.grid_linestyle,
        linewidth=DEFAULT_PLOT_STYLE.grid_linewidth,
        alpha=DEFAULT_PLOT_STYLE.grid_alpha,
    )
    ax.legend(fontsize=DEFAULT_PLOT_STYLE.legend_font_size, loc="best")
    ax.tick_params(axis="both", labelsize=DEFAULT_PLOT_STYLE.tick_font_size)
    fig.tight_layout()
    fig.savefig(output_path, dpi=DEFAULT_PLOT_STYLE.dpi)
    plt.close(fig)
    return output_path


@analysis_execution
def resolve_coordination_cutoff(
    *,
    frames: Sequence[Atoms],
    species_a: str | None,
    species_b: str | None,
    cutoff_A: float | None,
    cutoff_rdf_path: str | Path | None,
    cutoff_from_rdf: bool,
    cutoff_smoothing_width_A: float = _DEFAULT_CUTOFF_SMOOTHING_WIDTH_A,
    diagnostic_plot_output: str | Path | None = None,
    oh_cutoff: float = 1.27,
    oh_topology_backend: str = "auto",
    threads: int | None = None,
    memory_budget_mib: float | None = None,
) -> CoordinationCutoffResolution:
    label_a = _normalize_species(species_a)
    label_b = _normalize_species(species_b if species_b is not None else species_a)
    resolutions = resolve_coordination_cutoffs(
        frames=frames,
        ordered_pairs=[(label_a, label_b)],
        oh_cutoff=oh_cutoff,
        oh_topology_backend=oh_topology_backend,
        cutoff_A=cutoff_A,
        cutoff_rdf_path=cutoff_rdf_path,
        cutoff_from_rdf=cutoff_from_rdf,
        cutoff_smoothing_width_A=cutoff_smoothing_width_A,
        diagnostic_plot_outputs=(
            None if diagnostic_plot_output is None else {(label_a, label_b): diagnostic_plot_output}
        ),
    )
    return resolutions[(label_a, label_b)]


@analysis_execution
def resolve_coordination_cutoffs(
    *,
    frames: Sequence[Atoms],
    ordered_pairs: Sequence[tuple[str, str]],
    cutoff_A: float | None,
    cutoff_rdf_path: str | Path | None,
    cutoff_from_rdf: bool,
    cutoff_smoothing_width_A: float = _DEFAULT_CUTOFF_SMOOTHING_WIDTH_A,
    diagnostic_plot_outputs: Mapping[tuple[str, str], str | Path] | None = None,
    oh_cutoff: float = 1.27,
    oh_topology_backend: str = "auto",
    threads: int | None = None,
    memory_budget_mib: float | None = None,
) -> dict[tuple[str, str], CoordinationCutoffResolution]:
    cutoff_smoothing_width_A = _ensure_nonnegative(
        "cutoff_smoothing_width_A", cutoff_smoothing_width_A
    )
    normalized_pairs = [
        (_normalize_species(species_a), _normalize_species(species_b))
        for species_a, species_b in ordered_pairs
    ]
    if not normalized_pairs:
        raise ValueError("At least one coordination pair is required.")
    unique_physical_pairs = _unique_physical_coordination_pairs(normalized_pairs)
    diagnostic_outputs = {
        (_normalize_species(species_a), _normalize_species(species_b)): output
        for (species_a, species_b), output in (diagnostic_plot_outputs or {}).items()
    }

    if cutoff_A is not None:
        ensure_positive("cutoff_A", cutoff_A)
        return {
            pair: CoordinationCutoffResolution(
                cutoff_A=float(cutoff_A),
                smoothing_width_A=float(cutoff_smoothing_width_A),
                mode="direct",
            )
            for pair in normalized_pairs
        }

    if cutoff_rdf_path is not None:
        from .rdf import load_rdf_profile

        source_path = Path(cutoff_rdf_path).expanduser().resolve()
        resolved_by_physical_pair: dict[tuple[str, str], CoordinationCutoffResolution] = {}
        for physical_pair in unique_physical_pairs:
            rdf_profile = load_rdf_profile(
                source_path,
                species_a=physical_pair[0],
                species_b=physical_pair[1],
            )
            if any(is_molecular(label) for label in physical_pair):
                expected_metadata = molecule_metadata(
                    *physical_pair, oh_cutoff, oh_topology_backend
                )
                actual_metadata = rdf_profile.molecular_metadata or {}
                for key in (
                    "molecular_coordinate_mode",
                    "oh_cutoff_A",
                    "molecular_classifier",
                    "pair_exclusion",
                ):
                    if actual_metadata.get(key) != expected_metadata[key]:
                        raise ValueError(
                            f"Coordination cutoff RDF has incompatible molecular selection metadata: {key}."
                        )
            smoothed, peak_A, minimum_A, minimum_g_r = _resolve_cutoff_from_rdf_curve(
                bin_centers_A=np.asarray(rdf_profile.bin_centers, dtype=float),
                g_r=np.asarray(rdf_profile.g_r, dtype=float),
                smoothing_sigma_A=float(_DEFAULT_RDF_SMOOTHING_SIGMA_A),
            )
            resolved_by_physical_pair[physical_pair] = CoordinationCutoffResolution(
                cutoff_A=float(minimum_A),
                smoothing_width_A=float(cutoff_smoothing_width_A),
                mode="rdf_file",
                rdf_bin_centers_A=np.asarray(rdf_profile.bin_centers, dtype=float),
                rdf_g_r=np.asarray(rdf_profile.g_r, dtype=float),
                rdf_g_r_smoothed=smoothed,
                rdf_peak_A=peak_A,
                rdf_minimum_A=float(minimum_A),
                rdf_source_path=str(source_path),
            )

        resolved_by_ordered_pair: dict[tuple[str, str], CoordinationCutoffResolution] = {}
        for pair in normalized_pairs:
            physical_pair = _canonical_rdf_pair(*pair)
            base = resolved_by_physical_pair[physical_pair]
            if base.rdf_peak_A is None or base.rdf_minimum_A is None:
                raise ValueError(
                    f"RDF file cutoff resolution for pair {pair[0]}-{pair[1]} is incomplete."
                )
            diagnostic_path = None
            diagnostic_output = diagnostic_outputs.get(pair)
            if diagnostic_output is not None:
                diagnostic_path = _save_cutoff_diagnostic_plot(
                    output=diagnostic_output,
                    bin_centers_A=np.asarray(base.rdf_bin_centers_A, dtype=float),
                    g_r=np.asarray(base.rdf_g_r, dtype=float),
                    g_r_smoothed=np.asarray(base.rdf_g_r_smoothed, dtype=float),
                    peak_A=float(base.rdf_peak_A),
                    minimum_A=float(base.rdf_minimum_A),
                    minimum_g_r=float(
                        np.interp(
                            float(base.rdf_minimum_A),
                            np.asarray(base.rdf_bin_centers_A, dtype=float),
                            np.asarray(base.rdf_g_r, dtype=float),
                        )
                    ),
                    species_a=pair[0],
                    species_b=pair[1],
                )
            resolved_by_ordered_pair[pair] = CoordinationCutoffResolution(
                cutoff_A=float(base.cutoff_A),
                smoothing_width_A=float(base.smoothing_width_A),
                mode=base.mode,
                rdf_bin_centers_A=np.asarray(base.rdf_bin_centers_A, dtype=float),
                rdf_g_r=np.asarray(base.rdf_g_r, dtype=float),
                rdf_g_r_smoothed=np.asarray(base.rdf_g_r_smoothed, dtype=float),
                rdf_peak_A=base.rdf_peak_A,
                rdf_minimum_A=base.rdf_minimum_A,
                rdf_source_path=base.rdf_source_path,
                diagnostic_plot_path=None if diagnostic_path is None else str(diagnostic_path),
            )
        return resolved_by_ordered_pair

    LOGGER.info(
        "Resolving coordination cutoff from full-trajectory RDF for %d physical pair(s).",
        len(unique_physical_pairs),
    )
    resolved_curves = _compute_reference_rdf_pairs(
        frames,
        pairs=unique_physical_pairs,
        r_max=None,
        bin_width=float(_DEFAULT_RDF_BIN_WIDTH_A),
        oh_cutoff=oh_cutoff,
        oh_topology_backend=oh_topology_backend,
    )
    resolved_by_ordered_pair = {}
    for pair in normalized_pairs:
        physical_pair = _canonical_rdf_pair(*pair)
        bin_centers_A, g_r = resolved_curves[physical_pair]
        smoothed, peak_A, minimum_A, minimum_g_r = _resolve_cutoff_from_rdf_curve(
            bin_centers_A=np.asarray(bin_centers_A, dtype=float),
            g_r=np.asarray(g_r, dtype=float),
            smoothing_sigma_A=float(_DEFAULT_RDF_SMOOTHING_SIGMA_A),
        )
        diagnostic_path = None
        diagnostic_output = diagnostic_outputs.get(pair)
        if diagnostic_output is not None:
            diagnostic_path = _save_cutoff_diagnostic_plot(
                output=diagnostic_output,
                bin_centers_A=bin_centers_A,
                g_r=g_r,
                g_r_smoothed=smoothed,
                peak_A=peak_A,
                minimum_A=minimum_A,
                minimum_g_r=minimum_g_r,
                species_a=pair[0],
                species_b=pair[1],
            )
        resolved_by_ordered_pair[pair] = CoordinationCutoffResolution(
            cutoff_A=float(minimum_A),
            smoothing_width_A=float(cutoff_smoothing_width_A),
            mode="full_rdf",
            rdf_bin_centers_A=np.asarray(bin_centers_A, dtype=float),
            rdf_g_r=np.asarray(g_r, dtype=float),
            rdf_g_r_smoothed=np.asarray(smoothed, dtype=float),
            rdf_peak_A=peak_A,
            rdf_minimum_A=float(minimum_A),
            diagnostic_plot_path=None if diagnostic_path is None else str(diagnostic_path),
        )
        LOGGER.debug(
            "Resolved coordination cutoff for %s-%s from full RDF: cutoff=%.6g A (peak=%.6g A).",
            pair[0],
            pair[1],
            float(minimum_A),
            float(peak_A),
        )
    return resolved_by_ordered_pair


def _continuous_coordination_weights(
    distances: np.ndarray,
    *,
    cutoff_A: float,
    smoothing_width_A: float,
) -> np.ndarray:
    """Return cosine-taper coordination weights for pair distances.

    With ``Delta = smoothing_width_A`` the weight is:
    - ``1`` for ``r <= cutoff_A - Delta/2``
    - ``0.5 * (1 + cos(pi * (r - (cutoff_A - Delta/2)) / Delta))`` inside the
      transition interval
    - ``0`` for ``r >= cutoff_A + Delta/2``

    ``Delta <= eps`` is treated as the hard-cutoff limit.
    """
    distances = np.asarray(distances, dtype=float)
    weights = np.zeros(distances.shape, dtype=float)
    half_width = 0.5 * float(smoothing_width_A)
    lower = float(cutoff_A) - half_width
    upper = float(cutoff_A) + half_width
    if half_width <= 1.0e-12:
        weights[distances <= float(cutoff_A)] = 1.0
        return weights

    inside = distances <= lower
    transition = (distances > lower) & (distances < upper)
    weights[inside] = 1.0
    if np.any(transition):
        scaled = (distances[transition] - lower) / max(upper - lower, 1.0e-12)
        weights[transition] = 0.5 * (1.0 + np.cos(np.pi * scaled))
    return weights


def _deduplicate_ordered_pairs(
    i_selected: np.ndarray,
    j_selected: np.ndarray,
    distances: np.ndarray,
    *,
    n_atoms: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if distances.size <= 1:
        return i_selected, j_selected, distances
    pair_ids = i_selected.astype(np.int64) * int(n_atoms) + j_selected.astype(np.int64)
    order = np.argsort(pair_ids, kind="mergesort")
    sorted_ids = pair_ids[order]
    sorted_i = i_selected[order]
    sorted_j = j_selected[order]
    sorted_d = distances[order]
    unique_starts = np.empty(sorted_ids.size, dtype=bool)
    unique_starts[0] = True
    unique_starts[1:] = sorted_ids[1:] != sorted_ids[:-1]
    starts = np.flatnonzero(unique_starts)
    dedup_i = sorted_i[starts]
    dedup_j = sorted_j[starts]
    dedup_d = np.minimum.reduceat(sorted_d, starts)
    return dedup_i, dedup_j, dedup_d


def _expand_time_distance_render_layers(
    profiles: list[CoordinationProfile],
    *,
    series_ids: list[str] | None,
    render_series_descriptors: list[dict[str, Any]] | None,
    series_enabled: list[bool] | None,
    series_line_widths: list[float | None] | None,
    series_markers: list[str | None] | None,
    series_normalization_modes: list[str | None] | None,
    series_normalization_values: list[float | None] | None,
    series_normalization_x_refs: list[float | None] | None,
) -> tuple[
    list[CoordinationProfile],
    list[bool] | None,
    list[float | None] | None,
    list[str | None] | None,
    list[str | None] | None,
    list[float | None] | None,
    list[float | None] | None,
]:
    if not render_series_descriptors:
        return (
            profiles,
            series_enabled,
            series_line_widths,
            series_markers,
            series_normalization_modes,
            series_normalization_values,
            series_normalization_x_refs,
        )

    source_ids = (
        [str(series_id) for series_id in series_ids]
        if series_ids is not None
        else [f"series:{index}" for index in range(len(profiles))]
    )
    if len(source_ids) != len(profiles):
        return (
            profiles,
            series_enabled,
            series_line_widths,
            series_markers,
            series_normalization_modes,
            series_normalization_values,
            series_normalization_x_refs,
        )

    source_by_id = {
        series_id: (index, profile)
        for index, (series_id, profile) in enumerate(zip(source_ids, profiles))
    }
    render_indices: list[int] = []
    source_indices: list[int] = []
    expanded_profiles: list[CoordinationProfile] = []
    for render_index, descriptor in enumerate(render_series_descriptors):
        validate_source_descriptor(descriptor)
        source_id = str(
            descriptor.get("source_series_id") or descriptor.get("series_id") or ""
        ).strip()
        source_entry = source_by_id.get(source_id)
        if source_entry is None:
            continue
        source_index, source_profile = source_entry
        render_indices.append(render_index)
        source_indices.append(source_index)
        expanded_profiles.append(source_profile)

    if not expanded_profiles:
        return (
            profiles,
            series_enabled,
            series_line_widths,
            series_markers,
            series_normalization_modes,
            series_normalization_values,
            series_normalization_x_refs,
        )

    def _expand_values(values: list[Any] | None) -> list[Any] | None:
        if values is None:
            return None
        if len(values) == len(render_series_descriptors):
            return [values[index] for index in render_indices]
        if len(values) == len(profiles):
            return [values[index] for index in source_indices]
        if len(values) == len(expanded_profiles):
            return list(values)
        return values

    return (
        expanded_profiles,
        _expand_values(series_enabled),
        _expand_values(series_line_widths),
        _expand_values(series_markers),
        _expand_values(series_normalization_modes),
        _expand_values(series_normalization_values),
        _expand_values(series_normalization_x_refs),
    )


def _compute_coordination_frame_values(
    frame: Atoms,
    *,
    selection_cache: _CoordinationSelectionCache | None = None,
    center_indices: np.ndarray | None = None,
    neighbor_indices: np.ndarray | None = None,
    same_selection: bool | None = None,
    cutoff_A: float,
    smoothing_width_A: float,
) -> np.ndarray:
    if selection_cache is None:
        if center_indices is None or neighbor_indices is None or same_selection is None:
            raise TypeError(
                "Provide either selection_cache or center_indices/neighbor_indices/same_selection."
            )
        resolved_center_indices = np.asarray(center_indices, dtype=int)
        resolved_neighbor_indices = np.asarray(neighbor_indices, dtype=int)
        if same_selection and not np.array_equal(
            resolved_center_indices, resolved_neighbor_indices
        ):
            raise ValueError(
                "Same-species coordination requires identical center and neighbor index ordering."
            )
        center_lookup = np.full(len(frame), -1, dtype=int)
        center_lookup[resolved_center_indices] = np.arange(resolved_center_indices.size, dtype=int)
        center_mask = np.zeros(len(frame), dtype=bool)
        center_mask[resolved_center_indices] = True
        neighbor_mask = np.zeros(len(frame), dtype=bool)
        neighbor_mask[resolved_neighbor_indices] = True
        selection_cache = _CoordinationSelectionCache(
            center_indices=resolved_center_indices,
            neighbor_indices=resolved_neighbor_indices,
            center_lookup=center_lookup,
            center_mask=center_mask,
            neighbor_mask=neighbor_mask,
            same_selection=bool(same_selection),
            center_count=int(resolved_center_indices.size),
            neighbor_count=int(resolved_neighbor_indices.size),
            pair_count=max(
                0,
                int(resolved_center_indices.size) * int(resolved_neighbor_indices.size)
                - (int(resolved_center_indices.size) if same_selection else 0),
            ),
        )

    n_centers = int(selection_cache.center_count)
    if n_centers == 0:
        raise ValueError("Coordination calculation requires at least one center atom.")
    support_cutoff = float(cutoff_A) + 0.5 * float(smoothing_width_A)
    if support_cutoff <= 0.0:
        raise ValueError("Coordination support cutoff must be positive.")

    use_neighbor_list = _frame_has_usable_cell(frame)
    weights_accum = np.zeros(n_centers, dtype=float)

    if use_neighbor_list:
        i_pairs, j_pairs, pair_distances = neighbor_list(
            "ijd",
            frame,
            float(np.nextafter(support_cutoff, np.inf)),
        )
        mask = selection_cache.center_mask[i_pairs] & selection_cache.neighbor_mask[j_pairs]
        if selection_cache.same_selection:
            mask &= i_pairs != j_pairs
        if np.any(mask):
            i_selected = np.asarray(i_pairs[mask], dtype=int)
            j_selected = np.asarray(j_pairs[mask], dtype=int)
            distances = np.asarray(pair_distances[mask], dtype=float)
            i_selected, j_selected, distances = _deduplicate_ordered_pairs(
                i_selected,
                j_selected,
                distances,
                n_atoms=len(frame),
            )
            weights = _continuous_coordination_weights(
                distances,
                cutoff_A=float(cutoff_A),
                smoothing_width_A=float(smoothing_width_A),
            )
            np.add.at(weights_accum, selection_cache.center_lookup[i_selected], weights)
        return weights_accum

    center_indices = selection_cache.center_indices
    neighbor_indices = selection_cache.neighbor_indices
    if selection_cache.same_selection:
        pair_distances = np.asarray(frame.get_all_distances(mic=False), dtype=float)[
            np.ix_(center_indices, neighbor_indices)
        ]
        pair_distances = pair_distances.copy()
        pair_distances[np.eye(n_centers, dtype=bool)] = np.inf
    else:
        center_positions = np.asarray(frame.positions[center_indices], dtype=float)
        neighbor_positions = np.asarray(frame.positions[neighbor_indices], dtype=float)
        deltas = center_positions[:, np.newaxis, :] - neighbor_positions[np.newaxis, :, :]
        pair_distances = np.linalg.norm(deltas, axis=2)

    weights_matrix = _continuous_coordination_weights(
        pair_distances,
        cutoff_A=float(cutoff_A),
        smoothing_width_A=float(smoothing_width_A),
    )
    return np.sum(weights_matrix, axis=1)


def _resolve_coordination_chunk_size(
    *,
    frame_count: int,
    pair_count: int,
) -> int:
    if frame_count <= 0:
        return 1
    if pair_count <= 0:
        return frame_count
    max_chunk = max(1, _COORD_MAX_DISTANCE_VALUES_PER_CHUNK // pair_count)
    return max(1, min(frame_count, max_chunk))


def _can_vectorize_coordination_kernel(
    frames: Sequence[Atoms],
    *,
    pair_count: int,
) -> bool:
    if pair_count <= 0 or pair_count > _COORD_DENSE_PAIR_THRESHOLD:
        return False
    if not frames:
        return False
    usable_pbc = [_frame_has_usable_cell(frame) for frame in frames]
    if all(usable_pbc):
        return all(_frame_has_axis_aligned_orthorhombic_cell(frame) for frame in frames)
    return not any(usable_pbc)


def _frame_has_axis_aligned_orthorhombic_cell(frame: Atoms) -> bool:
    if not _frame_has_usable_cell(frame):
        return False
    cell = np.asarray(frame.cell.array, dtype=float)
    diagonal = np.diag(np.diag(cell))
    if not np.allclose(cell, diagonal, rtol=0.0, atol=1.0e-12):
        return False
    return bool(np.all(np.diag(diagonal) > 0.0))


def _validate_coordination_matrix(
    values: np.ndarray,
    *,
    frame_count: int,
    center_count: int,
) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.shape != (frame_count, center_count):
        raise ValueError(
            "Coordination matrix shape mismatch: "
            f"expected {(frame_count, center_count)}, got {matrix.shape}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Coordination matrix contains non-finite values.")
    if np.any(matrix < 0.0):
        raise ValueError("Coordination matrix contains negative values.")
    return matrix


def _compute_coordination_values_chunked(
    frames: Sequence[Atoms],
    *,
    selection_cache: _CoordinationSelectionCache | None = None,
    center_indices: np.ndarray | None = None,
    neighbor_indices: np.ndarray | None = None,
    same_selection: bool | None = None,
    cutoff_A: float,
    smoothing_width_A: float,
) -> np.ndarray:
    if selection_cache is None:
        if center_indices is None or neighbor_indices is None or same_selection is None:
            raise TypeError(
                "Provide either selection_cache or center_indices/neighbor_indices/same_selection."
            )
        if not frames:
            raise ValueError("At least one trajectory frame is required.")
        resolved_center_indices = np.asarray(center_indices, dtype=int)
        resolved_neighbor_indices = np.asarray(neighbor_indices, dtype=int)
        if same_selection and not np.array_equal(
            resolved_center_indices, resolved_neighbor_indices
        ):
            raise ValueError(
                "Same-species coordination requires identical center and neighbor index ordering."
            )
        center_lookup = np.full(len(frames[0]), -1, dtype=int)
        center_lookup[resolved_center_indices] = np.arange(resolved_center_indices.size, dtype=int)
        center_mask = np.zeros(len(frames[0]), dtype=bool)
        center_mask[resolved_center_indices] = True
        neighbor_mask = np.zeros(len(frames[0]), dtype=bool)
        neighbor_mask[resolved_neighbor_indices] = True
        selection_cache = _CoordinationSelectionCache(
            center_indices=resolved_center_indices,
            neighbor_indices=resolved_neighbor_indices,
            center_lookup=center_lookup,
            center_mask=center_mask,
            neighbor_mask=neighbor_mask,
            same_selection=bool(same_selection),
            center_count=int(resolved_center_indices.size),
            neighbor_count=int(resolved_neighbor_indices.size),
            pair_count=max(
                0,
                int(resolved_center_indices.size) * int(resolved_neighbor_indices.size)
                - (int(resolved_center_indices.size) if same_selection else 0),
            ),
        )

    frame_count = len(frames)
    center_indices = selection_cache.center_indices
    neighbor_indices = selection_cache.neighbor_indices
    center_count = int(selection_cache.center_count)
    neighbor_count = int(selection_cache.neighbor_count)
    pair_count = int(selection_cache.pair_count)
    chunk_size = _resolve_coordination_chunk_size(frame_count=frame_count, pair_count=pair_count)
    chunk_size = min(frame_batch_size(pair_count * 64), chunk_size)
    use_mic = bool(frames) and all(_frame_has_usable_cell(frame) for frame in frames)

    tile_bytes = min(32 * MIB, max(64, resolve_resource_policy().memory_budget_bytes // 8))
    workers = stage_workers(
        "coordination.distances",
        (frame_count + chunk_size - 1) // chunk_size,
        bytes_per_task=max(MIB, min(tile_bytes, pair_count * chunk_size * 64)),
    )

    def compute_chunk(item):
        start, frame_chunk = item
        center_positions = np.stack(
            [np.asarray(frame.positions[center_indices], dtype=float) for frame in frame_chunk],
            axis=0,
        )
        neighbor_positions = np.stack(
            [np.asarray(frame.positions[neighbor_indices], dtype=float) for frame in frame_chunk],
            axis=0,
        )
        result = np.zeros((len(frame_chunk), center_count), dtype=float)
        max_pairs = max(1, tile_bytes // (64 * len(frame_chunk)))
        neighbor_block = max(1, min(neighbor_count, max_pairs))
        center_block = max(1, min(center_count, max_pairs // neighbor_block))
        if use_mic:
            cell_lengths = np.stack(
                [np.asarray(np.diag(frame.cell.array), dtype=float) for frame in frame_chunk]
            )
        for center_start in range(0, center_count, center_block):
            center_stop = min(center_count, center_start + center_block)
            for neighbor_start in range(0, neighbor_count, neighbor_block):
                neighbor_stop = min(neighbor_count, neighbor_start + neighbor_block)
                deltas = (
                    center_positions[:, center_start:center_stop, None, :]
                    - neighbor_positions[:, None, neighbor_start:neighbor_stop, :]
                )
                if use_mic:
                    deltas -= cell_lengths[:, None, None, :] * np.round(
                        deltas / cell_lengths[:, None, None, :]
                    )
                distances = np.linalg.norm(deltas, axis=3)
                if selection_cache.same_selection:
                    first = max(center_start, neighbor_start)
                    last = min(center_stop, neighbor_stop)
                    diagonal = np.arange(first, last)
                    distances[:, diagonal - center_start, diagonal - neighbor_start] = np.inf
                weights = _continuous_coordination_weights(
                    distances, cutoff_A=float(cutoff_A), smoothing_width_A=float(smoothing_width_A)
                )
                result[:, center_start:center_stop] += np.sum(weights, axis=2, dtype=float)
        result = result.astype(np.float32)
        return start, result

    def inputs():
        iterator = iter(frames)
        for start in range(0, frame_count, chunk_size):
            size = min(chunk_size, frame_count - start)
            chunk = list(islice(iterator, size))
            if len(chunk) != size:
                raise ValueError("Trajectory ended while computing chunked coordination values.")
            yield start, chunk

    coordination = working_array((frame_count, center_count), dtype=np.float32, fill=0)
    with ProgressBar(
        desc=f"Computing coordination ({center_count}x{neighbor_count})",
        total=frame_count,
        unit="frame",
    ) as progress:
        for start, result in bounded_map(
            compute_chunk, inputs(), workers=workers, stage="coordination.distances"
        ):
            coordination[start : start + len(result)] = result
            progress.update(len(result))
    return coordination


def _compute_coordination_profile_from_position_profile(
    frames: Sequence[Atoms],
    *,
    position_profile: Any,
    species_b: str,
    cutoff_resolution: CoordinationCutoffResolution,
    oh_cutoff: float = 1.27,
    oh_topology_backend: str = "auto",
    entity_frames: list[dict] | None = None,
) -> CoordinationProfile:
    """Compute one coordination profile reusing a precomputed center position profile."""
    label_a = _normalize_species(str(position_profile.species))
    label_b = _normalize_species(species_b)

    molecular = is_molecular(label_a) or is_molecular(label_b)
    if molecular:
        resolver = EntityResolver(oh_cutoff=oh_cutoff, oh_topology_backend=oh_topology_backend)
        center_indices = np.asarray(position_profile.atom_indices, dtype=int)
        center_count = len(center_indices)
        coordination = np.full((len(frames), center_count), np.nan)
        workers = stage_workers(
            "coordination.distances",
            (len(frames) + 15) // 16,
            bytes_per_task=max(8 * 1024 * 1024, len(frames[0]) ** 2 * 64),
        )

        def molecular_batch(chunk):
            result = []
            for frame_index, frame in chunk:
                entities = (
                    entity_frames[frame_index]
                    if entity_frames is not None
                    else resolver.select(frame, [label_a, label_b], frame_index)
                )
                centers, neighbors = entities[label_a], entities[label_b]
                distances, eligible = entity_distances(frame, centers, neighbors)
                weights = _continuous_coordination_weights(
                    distances,
                    cutoff_A=float(cutoff_resolution.cutoff_A),
                    smoothing_width_A=float(cutoff_resolution.smoothing_width_A),
                )
                values = np.where(eligible, weights, 0).sum(axis=1)
                columns = np.searchsorted(center_indices, centers.anchors)
                result.append((frame_index, columns, values))
            return result

        for results in bounded_map(
            molecular_batch,
            batches(enumerate(frames), 16),
            workers=workers,
            stage="coordination.distances",
        ):
            for frame_index, columns, values in results:
                coordination[frame_index, columns] = values

    else:
        selection_cache = _build_coordination_selection_cache(
            frame=frames[0],
            center_species=label_a,
            neighbor_species=label_b,
            center_indices=np.asarray(position_profile.atom_indices, dtype=int),
        )
        center_indices = selection_cache.center_indices
        center_count = int(selection_cache.center_count)
        neighbor_count = int(selection_cache.neighbor_count)
        pair_count = int(selection_cache.pair_count)
        if _can_vectorize_coordination_kernel(frames, pair_count=pair_count):
            backend = _COORD_BACKEND_DENSE
            coordination = _compute_coordination_values_chunked(
                frames,
                selection_cache=selection_cache,
                cutoff_A=float(cutoff_resolution.cutoff_A),
                smoothing_width_A=float(cutoff_resolution.smoothing_width_A),
            )
        else:
            backend = (
                _COORD_BACKEND_NEIGHBOR
                if bool(frames) and all(_frame_has_usable_cell(frame) for frame in frames)
                else _COORD_BACKEND_GENERIC
            )
            coordination = working_array(
                (len(frames), center_count),
                dtype=np.float32,
                fill=0,
            )
            with ProgressBar(
                desc=f"Computing coordination ({center_count}x{neighbor_count})",
                total=len(frames),
                unit="frame",
            ) as progress:

                def compute_frames(chunk):
                    return [
                        (
                            index,
                            _compute_coordination_frame_values(
                                frame,
                                selection_cache=selection_cache,
                                cutoff_A=float(cutoff_resolution.cutoff_A),
                                smoothing_width_A=float(cutoff_resolution.smoothing_width_A),
                            ),
                        )
                        for index, frame in chunk
                    ]

                workers = stage_workers(
                    "coordination.distances",
                    (len(frames) + 15) // 16,
                    bytes_per_task=max(8 * 1024 * 1024, pair_count * 64),
                )
                for results in bounded_map(
                    compute_frames,
                    batches(enumerate(frames), 16),
                    workers=workers,
                    stage="coordination.distances",
                ):
                    for frame_index, values in results:
                        coordination[frame_index, :] = values
                        progress.update()

        LOGGER.debug(
            "Computed coordination for %s-%s over %d frame(s) using %s (pair_count=%d, cutoff=%.6g A).",
            label_a,
            label_b,
            len(frames),
            backend,
            pair_count,
            float(cutoff_resolution.cutoff_A),
        )

        coordination = _validate_coordination_matrix(
            coordination,
            frame_count=len(frames),
            center_count=center_count,
        )
    distance_to_surface = np.asarray(position_profile.distance_to_surface, dtype=float)
    if distance_to_surface.shape != coordination.shape:
        raise ValueError(
            "Coordination/position alignment failed: distance-to-surface shape "
            f"{distance_to_surface.shape} does not match coordination shape {coordination.shape}."
        )
    if not np.array_equal(center_indices, np.asarray(position_profile.atom_indices, dtype=int)):
        raise ValueError(
            "Coordination center ordering no longer matches the tracked position profile."
        )

    return CoordinationProfile(
        species_a=label_a,
        species_b=label_b,
        molecular_metadata={
            **molecule_metadata(label_a, label_b, oh_cutoff, oh_topology_backend),
            "center_tracking": "anchor_atom" if is_molecular(label_a) else "atom",
            "atom_indices_role": "molecular_anchor" if is_molecular(label_a) else "atom",
            "n_entities": center_count,
        }
        if molecular
        else None,
        axis=str(position_profile.axis),
        atom_indices=center_indices,
        frame_index=np.asarray(position_profile.frame_index, dtype=int),
        step=np.asarray(position_profile.step, dtype=float),
        time_fs=np.asarray(position_profile.time_fs, dtype=float),
        time_ps=np.asarray(position_profile.time_ps, dtype=float),
        distance_to_surface=np.asarray(distance_to_surface, dtype=np.float32),
        coordination_number=np.asarray(coordination, dtype=np.float32),
        n_frames=int(position_profile.n_frames),
        n_atoms=int(position_profile.n_atoms),
        coordinate_mode=str(position_profile.coordinate_mode),
        surface_position=position_profile.surface_position,
        surface_position_std=position_profile.surface_position_std,
        surface_position_per_frame=(
            None
            if position_profile.surface_position_per_frame is None
            else np.asarray(position_profile.surface_position_per_frame, dtype=float)
        ),
        surface_estimate=position_profile.surface_estimate,
        surface_reference=position_profile.surface_reference,
        distance_to_top_surface=position_profile.distance_to_top_surface,
        distance_to_bottom_surface=position_profile.distance_to_bottom_surface,
        interface_side=position_profile.interface_side,
        axis_coordinate=np.asarray(
            getattr(position_profile, str(position_profile.axis).lower()),
            dtype=np.float32,
        ),
        cell_lengths_angstrom=position_profile.cell_lengths_angstrom,
        cell_matrices_angstrom=position_profile.cell_matrices_angstrom,
        cell_origins_angstrom=position_profile.cell_origins_angstrom,
        cell_pbc=position_profile.cell_pbc,
        periodic_crossings=position_profile.periodic_crossings,
        cutoff_A=float(cutoff_resolution.cutoff_A),
        cutoff_smoothing_width_A=float(cutoff_resolution.smoothing_width_A),
        cutoff_mode=str(cutoff_resolution.mode),
        cutoff_rdf_bin_centers_A=(
            None
            if cutoff_resolution.rdf_bin_centers_A is None
            else np.asarray(cutoff_resolution.rdf_bin_centers_A, dtype=float)
        ),
        cutoff_rdf_g_r=(
            None
            if cutoff_resolution.rdf_g_r is None
            else np.asarray(cutoff_resolution.rdf_g_r, dtype=float)
        ),
        cutoff_rdf_g_r_smoothed=(
            None
            if cutoff_resolution.rdf_g_r_smoothed is None
            else np.asarray(cutoff_resolution.rdf_g_r_smoothed, dtype=float)
        ),
        cutoff_rdf_peak_A=cutoff_resolution.rdf_peak_A,
        cutoff_rdf_minimum_A=cutoff_resolution.rdf_minimum_A,
        cutoff_rdf_sampled_frame_index=(
            None
            if cutoff_resolution.rdf_sampled_frame_index is None
            else np.asarray(cutoff_resolution.rdf_sampled_frame_index, dtype=int)
        ),
        cutoff_rdf_source_path=cutoff_resolution.rdf_source_path,
        cutoff_diagnostic_plot_path=cutoff_resolution.diagnostic_plot_path,
    )


def _molecular_center_position_profile(
    frames, label, entity_frames, *, axis, timestep_fs, **surface_options
):
    """Build anchor-aligned COM trajectories with the original trajectory surface context."""
    selections = [entities[label] for entities in entity_frames]
    anchors = np.unique(np.concatenate([selection.anchors for selection in selections]))
    if anchors.size == 0:
        raise ValueError(f"No selected molecular centers in trajectory: {label}.")
    coordinates = np.full((len(frames), len(anchors), 3), np.nan)
    for index, selection in enumerate(selections):
        coordinates[index, np.searchsorted(anchors, selection.anchors)] = selection.positions
    x, y, z = (coordinates[:, :, index] for index in range(3))
    (
        coordinate_mode,
        surface_position,
        surface_std,
        surface_per_frame,
        surface_estimate,
        surface_reference,
    ) = _position_surface_context(
        frames=frames,
        axis=axis,
        **surface_options,
    )
    distance, top, bottom, side = _distance_components_for_axis_matrix(
        coordinates[:, :, "xyz".index(axis)],
        surface_reference=surface_reference,
        surface_position_per_frame=surface_per_frame,
        cartesian_matrices=(x, y, z),
    )
    frame_index, step, time_fs, time_ps = _position_time_arrays(
        frames=frames, timestep_fs=timestep_fs
    )
    lengths = _resolve_cell_lengths_from_frames(frames)
    cells, origins, pbc = _position_cell_arrays(frames, cell_lengths_angstrom=lengths)
    return PositionProfile(
        species=label,
        axis=axis,
        atom_indices=anchors,
        n_atoms=len(anchors),
        n_frames=len(frames),
        frame_index=frame_index,
        step=step,
        time_fs=time_fs,
        time_ps=time_ps,
        x=x,
        y=y,
        z=z,
        distance_to_surface=distance,
        distance_to_top_surface=top,
        distance_to_bottom_surface=bottom,
        interface_side=side,
        coordinate_mode=coordinate_mode,
        surface_position=surface_position,
        surface_position_std=surface_std,
        surface_position_per_frame=surface_per_frame,
        surface_estimate=surface_estimate,
        surface_reference=surface_reference,
        cell_lengths_angstrom=lengths,
        cell_matrices_angstrom=cells,
        cell_origins_angstrom=origins,
        cell_pbc=pbc,
        selection_kind="molecule",
        entity_kind="molecule",
    )


@analysis_execution
def compute_coordination_profile(
    frames: Sequence[Atoms],
    *,
    species_a: str | None = "all",
    species_b: str | None = None,
    axis: str = "z",
    timestep_fs: float = 1.0,
    surface_mode: str = "auto",
    surface_layout: str | None = "auto",
    surface_elements: list[str] | tuple[str, ...] | None = None,
    include_fixed_surface_atoms: bool = False,
    surface_options: SurfaceEstimatorOptions | None = None,
    precomputed_surface_estimate: SurfaceEstimate | SurfaceReference | None = None,
    cutoff_resolution: CoordinationCutoffResolution,
    oh_cutoff: float = 1.27,
    oh_topology_backend: str = "auto",
    threads: int | None = None,
    memory_budget_mib: float | None = None,
) -> CoordinationProfile:
    if not frames:
        raise ValueError("At least one trajectory frame is required.")

    axis_label = _normalize_axis(axis)
    label_a = _normalize_species(species_a)
    label_b = _normalize_species(species_b if species_b is not None else species_a)
    ensure_positive("timestep_fs", timestep_fs)
    _validate_stable_atom_layout(
        frames,
        description="Coordination atom-resolved tracking",
    )

    LOGGER.info(
        "Resolving coordination center trajectories for %d frame(s) using species_a=%s.",
        len(frames),
        label_a,
    )
    if is_molecular(label_a) or is_molecular(label_b):
        return compute_coordination_profiles(
            frames,
            ordered_pairs=[(label_a, label_b)],
            cutoff_resolutions={(label_a, label_b): cutoff_resolution},
            axis=axis_label,
            timestep_fs=timestep_fs,
            surface_mode=surface_mode,
            surface_layout=surface_layout,
            surface_elements=surface_elements,
            include_fixed_surface_atoms=include_fixed_surface_atoms,
            surface_options=surface_options,
            precomputed_surface_estimate=precomputed_surface_estimate,
            oh_cutoff=oh_cutoff,
            oh_topology_backend=oh_topology_backend,
        )[0]
    position_profile = compute_position_profile(
        frames,
        species=label_a,
        axis=axis_label,
        timestep_fs=float(timestep_fs),
        surface_mode=surface_mode,
        surface_layout=surface_layout,
        surface_elements=surface_elements,
        include_fixed_surface_atoms=include_fixed_surface_atoms,
        surface_options=surface_options,
        precomputed_surface_estimate=precomputed_surface_estimate,
        oh_cutoff=oh_cutoff,
        oh_topology_backend=oh_topology_backend,
    )
    return _compute_coordination_profile_from_position_profile(
        frames,
        position_profile=position_profile,
        species_b=label_b,
        cutoff_resolution=cutoff_resolution,
        oh_cutoff=oh_cutoff,
        oh_topology_backend=oh_topology_backend,
    )


@analysis_execution
def compute_coordination_profiles(
    frames: Sequence[Atoms],
    *,
    ordered_pairs: Sequence[tuple[str, str]] | None = None,
    axis: str = "z",
    timestep_fs: float = 1.0,
    surface_mode: str = "auto",
    surface_layout: str | None = "auto",
    surface_elements: list[str] | tuple[str, ...] | None = None,
    include_fixed_surface_atoms: bool = False,
    surface_options: SurfaceEstimatorOptions | None = None,
    precomputed_surface_estimate: SurfaceEstimate | SurfaceReference | None = None,
    cutoff_resolutions: Mapping[tuple[str, str], CoordinationCutoffResolution],
    oh_cutoff: float = 1.27,
    oh_topology_backend: str = "auto",
    threads: int | None = None,
    memory_budget_mib: float | None = None,
) -> list[CoordinationProfile]:
    """Compute ordered coordination profiles while reusing center trajectories."""
    if not frames:
        raise ValueError("At least one trajectory frame is required.")

    axis_label = _normalize_axis(axis)
    ensure_positive("timestep_fs", timestep_fs)
    _validate_stable_atom_layout(
        frames,
        description="Coordination atom-resolved tracking",
    )
    resolved_pairs = (
        [
            (_normalize_species(species_a), _normalize_species(species_b))
            for species_a, species_b in ordered_pairs
        ]
        if ordered_pairs is not None
        else _ordered_coordination_pairs_from_frames(frames)
    )
    if not resolved_pairs:
        raise ValueError("At least one coordination pair is required.")

    entity_frames = None
    if any(is_molecular(label) for pair in resolved_pairs for label in pair):
        resolver = EntityResolver(oh_cutoff=oh_cutoff, oh_topology_backend=oh_topology_backend)
        labels = list(dict.fromkeys(label for pair in resolved_pairs for label in pair))
        workers = stage_workers(
            "coordination.entities",
            (len(frames) + 15) // 16,
            bytes_per_task=max(8 * 1024 * 1024, len(frames[0]) * 16 * 256),
        )
        if workers > 1:
            resolver.select(frames[0], labels, 0)

        def select_batch(chunk):
            local = EntityResolver(oh_cutoff=oh_cutoff, oh_topology_backend=oh_topology_backend)
            return [local.select(frame, labels, index) for index, frame in chunk]

        entity_frames = [
            entities
            for chunk in bounded_map(
                select_batch,
                batches(enumerate(frames), 16),
                workers=workers,
                stage="coordination.entities",
            )
            for entities in chunk
        ]

    center_species_in_order: list[str] = []
    for species_a, _species_b in resolved_pairs:
        if species_a not in center_species_in_order:
            center_species_in_order.append(species_a)

    LOGGER.info(
        "Resolving coordination center trajectories for %d frame(s) using species_a=%s.",
        len(frames),
        ",".join(center_species_in_order),
    )
    atomic_center_species = [
        species for species in center_species_in_order if not is_molecule_species_label(species)
    ]
    center_profiles = (
        _compute_position_profiles_for_labels(
            frames=frames,
            species_labels=atomic_center_species,
            axis=axis_label,
            timestep_fs=float(timestep_fs),
            surface_mode=surface_mode,
            surface_layout=surface_layout,
            surface_elements=surface_elements,
            include_fixed_surface_atoms=include_fixed_surface_atoms,
            surface_options=surface_options,
            precomputed_surface_estimate=precomputed_surface_estimate,
        )
        if atomic_center_species
        else []
    )
    position_profiles_by_species: dict[str, Any] = {
        profile.species: profile for profile in center_profiles
    }
    for species_a in center_species_in_order:
        if not is_molecule_species_label(species_a):
            continue
        position_profiles_by_species[species_a] = _molecular_center_position_profile(
            frames,
            species_a,
            entity_frames,
            axis=axis_label,
            timestep_fs=float(timestep_fs),
            surface_mode=surface_mode,
            surface_layout=surface_layout,
            surface_elements=surface_elements,
            include_fixed_surface_atoms=include_fixed_surface_atoms,
            surface_options=surface_options,
            precomputed_surface_estimate=precomputed_surface_estimate,
        )

    profiles: list[CoordinationProfile] = []
    for pair in resolved_pairs:
        if pair not in cutoff_resolutions:
            raise ValueError(
                f"Missing coordination cutoff resolution for pair {pair[0]}-{pair[1]}."
            )
        profiles.append(
            _compute_coordination_profile_from_position_profile(
                frames,
                position_profile=position_profiles_by_species[pair[0]],
                species_b=pair[1],
                cutoff_resolution=cutoff_resolutions[pair],
                entity_frames=entity_frames,
                oh_cutoff=oh_cutoff,
                oh_topology_backend=oh_topology_backend,
            )
        )
    return profiles


def save_coordination_profile(
    profile: CoordinationProfile,
    output: str | Path,
    *,
    additional_metadata: Mapping[str, Any] | None = None,
    compression_profile: str = "fast",
) -> Path:
    metadata = build_profile_metadata(
        analysis="coordination",
        metadata={
            **(profile.molecular_metadata or {}),
            "species_a": profile.species_a,
            "species_b": profile.species_b,
            "axis": profile.axis,
            "n_frames": int(profile.n_frames),
            "n_atoms": int(profile.n_atoms),
            "coordinate_mode": profile.coordinate_mode,
            "cell_lengths_angstrom": (
                None
                if profile.cell_lengths_angstrom is None
                else [float(value) for value in profile.cell_lengths_angstrom]
            ),
            "cutoff_A": profile.cutoff_A,
            "cutoff_smoothing_width_A": profile.cutoff_smoothing_width_A,
            "cutoff_mode": profile.cutoff_mode,
            "cutoff_rdf_peak_A": profile.cutoff_rdf_peak_A,
            "cutoff_rdf_minimum_A": profile.cutoff_rdf_minimum_A,
            "cutoff_rdf_source_path": profile.cutoff_rdf_source_path,
            "cutoff_diagnostic_plot_path": profile.cutoff_diagnostic_plot_path,
            **(
                _surface_reference_metadata(
                    profile.surface_reference,
                    surface_position=profile.surface_position,
                    surface_position_std=profile.surface_position_std,
                )
                if profile.surface_reference is not None
                else _surface_metadata_payload(
                    surface_position=profile.surface_position,
                    surface_position_std=profile.surface_position_std,
                    estimate=profile.surface_estimate,
                )
            ),
        },
    )
    if additional_metadata:
        metadata.update(dict(additional_metadata))

    output_path = write_linak_hdf5(
        output,
        analysis="coordination",
        datasets={
            **profile_geometry_datasets(profile),
            "frame_index": profile.frame_index,
            "step": profile.step,
            "time_fs": profile.time_fs,
            "time_ps": profile.time_ps,
            "atom_indices": profile.atom_indices,
            "distance_to_surface_A": profile.distance_to_surface,
            "distance_to_top_surface_A": profile.distance_to_top_surface,
            "distance_to_bottom_surface_A": profile.distance_to_bottom_surface,
            "interface_side": profile.interface_side,
            "axis_coordinate_A": profile.axis_coordinate,
            "coordination_number": profile.coordination_number,
            "surface_position_per_frame_A": profile.surface_position_per_frame,
            "cutoff_rdf_bin_centers_A": profile.cutoff_rdf_bin_centers_A,
            "cutoff_rdf_g_r": profile.cutoff_rdf_g_r,
            "cutoff_rdf_g_r_smoothed": profile.cutoff_rdf_g_r_smoothed,
            **(
                {}
                if profile.surface_reference is not None
                else _surface_estimate_datasets(profile.surface_estimate)
            ),
            **_surface_reference_datasets(profile.surface_reference),
        }
        | (
            {}
            if profile.cutoff_rdf_sampled_frame_index is None
            else {
                "cutoff_rdf_sampled_frame_index": profile.cutoff_rdf_sampled_frame_index,
            }
        ),
        metadata=metadata,
        compression_profile=compression_profile,
    )
    LOGGER.info("Saved coordination data to '%s'.", output_path)
    return output_path


def _coordination_profile_hdf5_payload(profile: CoordinationProfile) -> dict[str, Any]:
    """Return LiNaK HDF5 payload pieces for one coordination profile."""
    return {
        "datasets": {
            **profile_geometry_datasets(profile),
            "frame_index": profile.frame_index,
            "step": profile.step,
            "time_fs": profile.time_fs,
            "time_ps": profile.time_ps,
            "atom_indices": profile.atom_indices,
            "distance_to_surface_A": profile.distance_to_surface,
            "distance_to_top_surface_A": profile.distance_to_top_surface,
            "distance_to_bottom_surface_A": profile.distance_to_bottom_surface,
            "interface_side": profile.interface_side,
            "axis_coordinate_A": profile.axis_coordinate,
            "coordination_number": profile.coordination_number,
            "surface_position_per_frame_A": profile.surface_position_per_frame,
            "cutoff_rdf_bin_centers_A": profile.cutoff_rdf_bin_centers_A,
            "cutoff_rdf_g_r": profile.cutoff_rdf_g_r,
            "cutoff_rdf_g_r_smoothed": profile.cutoff_rdf_g_r_smoothed,
            **(
                {}
                if profile.surface_reference is not None
                else _surface_estimate_datasets(profile.surface_estimate)
            ),
            **_surface_reference_datasets(profile.surface_reference),
        }
        | (
            {}
            if profile.cutoff_rdf_sampled_frame_index is None
            else {
                "cutoff_rdf_sampled_frame_index": profile.cutoff_rdf_sampled_frame_index,
            }
        ),
        "metadata": build_profile_metadata(
            analysis="coordination",
            metadata={
                **(profile.molecular_metadata or {}),
                "species_a": profile.species_a,
                "species_b": profile.species_b,
                "axis": profile.axis,
                "n_frames": int(profile.n_frames),
                "n_atoms": int(profile.n_atoms),
                "coordinate_mode": profile.coordinate_mode,
                "cell_lengths_angstrom": (
                    None
                    if profile.cell_lengths_angstrom is None
                    else [float(value) for value in profile.cell_lengths_angstrom]
                ),
                "cutoff_A": profile.cutoff_A,
                "cutoff_smoothing_width_A": profile.cutoff_smoothing_width_A,
                "cutoff_mode": profile.cutoff_mode,
                "cutoff_rdf_peak_A": profile.cutoff_rdf_peak_A,
                "cutoff_rdf_minimum_A": profile.cutoff_rdf_minimum_A,
                "cutoff_rdf_source_path": profile.cutoff_rdf_source_path,
                "cutoff_diagnostic_plot_path": profile.cutoff_diagnostic_plot_path,
                **(
                    _surface_reference_metadata(
                        profile.surface_reference,
                        surface_position=profile.surface_position,
                        surface_position_std=profile.surface_position_std,
                    )
                    if profile.surface_reference is not None
                    else _surface_metadata_payload(
                        surface_position=profile.surface_position,
                        surface_position_std=profile.surface_position_std,
                        estimate=profile.surface_estimate,
                    )
                ),
            },
        ),
    }


def save_coordination_profiles(
    profiles: list[CoordinationProfile],
    output: str | Path,
    *,
    additional_metadata: Mapping[str, Any] | None = None,
    compression_profile: str = "fast",
) -> Path:
    """Save one or more coordination profiles to LiNaK HDF5 and return the written path."""
    if not profiles:
        raise ValueError("At least one coordination profile is required.")
    if len(profiles) == 1:
        return save_coordination_profile(
            profiles[0],
            output,
            additional_metadata=additional_metadata,
            compression_profile=compression_profile,
        )

    output_path = write_profile_collection(
        output,
        analysis="coordination",
        profiles=[_coordination_profile_hdf5_payload(profile) for profile in profiles],
        metadata=dict(additional_metadata or {}),
        compression_profile=compression_profile,
    )
    LOGGER.info("Saved %d coordination profiles to '%s'.", len(profiles), output_path)
    return output_path


def load_coordination_profile(
    path: str | Path,
    *,
    species_a: str | None = None,
    species_b: str | None = None,
    axis: str | None = None,
) -> CoordinationProfile:
    profiles = load_coordination_profiles(path, species_a=species_a, species_b=species_b, axis=axis)
    if not profiles:
        source_path = Path(path).expanduser().resolve()
        raise ValueError(
            f"Coordination HDF5 '{source_path}' does not contain matching coordination profiles."
        )
    return profiles[0]


def load_coordination_profiles(
    path: str | Path,
    *,
    species_a: str | None = None,
    species_b: str | None = None,
    axis: str | None = None,
) -> list[CoordinationProfile]:
    source_path, payloads = read_profile_payloads(
        path,
        analysis="coordination",
        label="Coordination",
    )
    return _load_coordination_profiles_from_payloads(
        source_path,
        payloads,
        species_a=species_a,
        species_b=species_b,
        axis=axis,
    )


def _load_coordination_profiles_from_payloads(
    source_path: Path,
    payloads: list[tuple[dict[str, np.ndarray], dict[str, Any]]],
    *,
    species_a: str | None = None,
    species_b: str | None = None,
    axis: str | None = None,
    allow_partial: bool = False,
) -> list[CoordinationProfile]:
    wanted_species_a = (
        None if species_a is None or not str(species_a).strip() else _normalize_species(species_a)
    )
    wanted_species_b = (
        None if species_b is None or not str(species_b).strip() else _normalize_species(species_b)
    )
    wanted_axis = None if axis is None or not str(axis).strip() else _normalize_axis(axis)
    profiles: list[CoordinationProfile] = []
    for datasets, metadata in payloads:
        required = (
            "frame_index",
            "step",
            "time_fs",
            "time_ps",
            "atom_indices",
            "distance_to_surface_A",
            "coordination_number",
        )
        missing = [name for name in required if name not in datasets]
        if allow_partial:
            missing = [
                name for name in ("atom_indices", "coordination_number") if name not in datasets
            ]
        if missing:
            raise ValueError(
                f"Coordination HDF5 '{source_path}' is missing required dataset(s): {', '.join(missing)}."
            )

        resolved_species_a = str(metadata.get("species_a", "")).strip() or "UNKNOWN"
        resolved_species_b = str(metadata.get("species_b", "")).strip() or resolved_species_a
        resolved_axis = str(metadata.get("axis", "z")).strip().lower()
        if resolved_axis not in {"x", "y", "z"}:
            resolved_axis = "z"

        if (
            wanted_species_a is not None
            and _normalize_species(resolved_species_a) != wanted_species_a
        ):
            continue
        if (
            wanted_species_b is not None
            and _normalize_species(resolved_species_b) != wanted_species_b
        ):
            continue
        if wanted_axis is not None and resolved_axis != wanted_axis:
            continue

        atom_indices = np.asarray(datasets["atom_indices"], dtype=int)
        coordination_values = np.asarray(datasets["coordination_number"], dtype=float)
        expected_shape = coordination_values.shape
        if "distance_to_surface_A" in datasets:
            distance_values = np.asarray(datasets["distance_to_surface_A"], dtype=float)
        elif allow_partial:
            distance_values = np.broadcast_to(np.nan, expected_shape)
        else:
            raise ValueError(
                f"Coordination HDF5 '{source_path}' is missing required dataset "
                "'distance_to_surface_A'."
            )
        n_frame_rows = int(expected_shape[0]) if len(expected_shape) == 2 else 0
        frame_index = np.asarray(datasets.get("frame_index", np.arange(n_frame_rows)), dtype=int)
        step = np.asarray(datasets.get("step", frame_index), dtype=float)
        if "time_fs" in datasets:
            time_fs = np.asarray(datasets["time_fs"], dtype=float)
        elif "time_ps" in datasets:
            time_fs = np.asarray(datasets["time_ps"], dtype=float) * 1000.0
        else:
            time_fs = np.asarray(frame_index, dtype=float)
        time_ps = np.asarray(datasets.get("time_ps", time_fs / 1000.0), dtype=float)
        if distance_values.ndim != 2:
            raise ValueError(
                f"Coordination HDF5 '{source_path}' dataset 'distance_to_surface_A' must be 2D."
            )
        if coordination_values.shape != distance_values.shape:
            raise ValueError(
                f"Coordination HDF5 '{source_path}' dataset 'coordination_number' shape mismatch: "
                f"expected {distance_values.shape}, got {coordination_values.shape}."
            )
        if atom_indices.size != distance_values.shape[1]:
            raise ValueError(
                f"Coordination HDF5 '{source_path}' has inconsistent atom index count "
                f"({atom_indices.size}) for matrix width {distance_values.shape[1]}."
            )
        if frame_index.size != distance_values.shape[0]:
            raise ValueError(
                f"Coordination HDF5 '{source_path}' has inconsistent frame index count "
                f"({frame_index.size}) for matrix height {distance_values.shape[0]}."
            )

        surface_per_frame = None
        if "surface_position_per_frame_A" in datasets:
            candidate = np.asarray(datasets["surface_position_per_frame_A"], dtype=float)
            if candidate.shape == (distance_values.shape[0],):
                surface_per_frame = candidate
        surface_estimate = _surface_estimate_from_payload(
            datasets=datasets,
            metadata=metadata,
        )
        surface_reference = _surface_reference_from_payload(
            datasets=datasets,
            metadata=metadata,
        )

        def optional_matrix(
            name: str,
            *,
            dtype: Any = float,
            _datasets: Mapping[str, np.ndarray] = datasets,
            _expected_shape: tuple[int, ...] = distance_values.shape,
        ) -> np.ndarray | None:
            if name not in _datasets:
                return None
            candidate = np.asarray(_datasets[name], dtype=dtype)
            if candidate.shape != _expected_shape:
                raise ValueError(
                    f"Coordination HDF5 '{source_path}' dataset '{name}' shape mismatch."
                )
            return candidate

        cutoff_rdf_bin_centers = (
            np.asarray(datasets["cutoff_rdf_bin_centers_A"], dtype=float)
            if "cutoff_rdf_bin_centers_A" in datasets
            else None
        )
        cutoff_rdf_g_r = (
            np.asarray(datasets["cutoff_rdf_g_r"], dtype=float)
            if "cutoff_rdf_g_r" in datasets
            else None
        )
        cutoff_rdf_g_r_smoothed = (
            np.asarray(datasets["cutoff_rdf_g_r_smoothed"], dtype=float)
            if "cutoff_rdf_g_r_smoothed" in datasets
            else None
        )
        cutoff_rdf_sampled_frame_index = (
            np.asarray(datasets["cutoff_rdf_sampled_frame_index"], dtype=int)
            if "cutoff_rdf_sampled_frame_index" in datasets
            else None
        )
        surface_metadata = _surface_metadata_view(metadata)
        profiles.append(
            CoordinationProfile(
                molecular_metadata=read_molecule_metadata(metadata),
                species_a=resolved_species_a,
                species_b=resolved_species_b,
                axis=resolved_axis,
                atom_indices=atom_indices,
                frame_index=frame_index,
                step=step,
                time_fs=time_fs,
                time_ps=time_ps,
                distance_to_surface=distance_values,
                coordination_number=coordination_values,
                n_frames=int(metadata.get("n_frames", distance_values.shape[0])),
                n_atoms=int(metadata.get("n_atoms", distance_values.shape[1])),
                coordinate_mode=str(metadata.get("coordinate_mode", "axis")).strip().lower()
                or "axis",
                surface_position=_optional_finite_float(
                    surface_metadata.get("position", metadata.get("surface_position"))
                ),
                surface_position_std=_optional_finite_float(
                    surface_metadata.get("position_std", metadata.get("surface_position_std"))
                ),
                surface_position_per_frame=surface_per_frame,
                surface_estimate=surface_estimate,
                surface_reference=surface_reference,
                distance_to_top_surface=optional_matrix("distance_to_top_surface_A"),
                distance_to_bottom_surface=optional_matrix("distance_to_bottom_surface_A"),
                interface_side=optional_matrix("interface_side", dtype=np.int8),
                axis_coordinate=optional_matrix("axis_coordinate_A"),
                cell_matrices_angstrom=datasets.get("cell_matrices_angstrom"),
                cell_origins_angstrom=datasets.get("cell_origins_angstrom"),
                cell_pbc=datasets.get("cell_pbc"),
                periodic_crossings=datasets.get("periodic_crossings"),
                cell_lengths_angstrom=(
                    _optional_cell_lengths(metadata.get("cell_lengths_angstrom"))
                    or _optional_cell_lengths(metadata.get("pbc_cell_angstrom"))
                    or _optional_cell_lengths(metadata.get("resolved_cell_angstrom"))
                ),
                cutoff_A=_optional_finite_float(metadata.get("cutoff_A")),
                cutoff_smoothing_width_A=_optional_finite_float(
                    metadata.get("cutoff_smoothing_width_A")
                ),
                cutoff_mode=str(metadata.get("cutoff_mode", "direct")).strip().lower() or "direct",
                cutoff_rdf_bin_centers_A=cutoff_rdf_bin_centers,
                cutoff_rdf_g_r=cutoff_rdf_g_r,
                cutoff_rdf_g_r_smoothed=cutoff_rdf_g_r_smoothed,
                cutoff_rdf_peak_A=_optional_finite_float(metadata.get("cutoff_rdf_peak_A")),
                cutoff_rdf_minimum_A=_optional_finite_float(metadata.get("cutoff_rdf_minimum_A")),
                cutoff_rdf_sampled_frame_index=cutoff_rdf_sampled_frame_index,
                cutoff_rdf_source_path=str(metadata.get("cutoff_rdf_source_path", "")).strip()
                or None,
                cutoff_diagnostic_plot_path=str(
                    metadata.get("cutoff_diagnostic_plot_path", "")
                ).strip()
                or None,
            )
        )
    return profiles


def load_coordination_profiles_by_index(
    path: str | Path,
    profile_indices: list[int] | tuple[int, ...],
    *,
    species_a: str | None = None,
    species_b: str | None = None,
    axis: str | None = None,
    dataset_names: list[str] | tuple[str, ...] | None = None,
) -> list[CoordinationProfile]:
    """Load selected coordination profiles by profile index from LiNaK HDF5."""
    source_path, payloads = read_profile_payloads_by_index(
        path,
        profile_indices,
        analysis="coordination",
        label="Coordination",
        dataset_names=dataset_names,
    )
    return _load_coordination_profiles_from_payloads(
        source_path,
        payloads,
        species_a=species_a,
        species_b=species_b,
        axis=axis,
        allow_partial=dataset_names is not None,
    )


def _coordination_time_data(
    profile: CoordinationProfile,
    *,
    time_axis: str,
) -> tuple[np.ndarray, str]:
    normalized = str(time_axis).strip().lower()
    if normalized == "ps":
        return profile.time_ps, "Time (ps)"
    if normalized == "fs":
        return profile.time_fs, "Time (fs)"
    if normalized == "step":
        return profile.step, "Timestep"
    if normalized == "frame":
        return profile.frame_index.astype(float), "Frame index"
    raise ValueError(
        f"Unsupported coordination time_axis '{time_axis}'. Choose 'ps', 'fs', 'step', or 'frame'."
    )


def _coordination_distance_label(profile: CoordinationProfile) -> str:
    if profile.coordinate_mode != "distance":
        return f"{profile.axis.upper()} (A)"
    return surface_distance_label(profile.surface_reference)


def _default_coordination_series_labels(profile: CoordinationProfile) -> list[str]:
    prefix = profile.species_a if profile.species_a != "ALL" else "A"
    suffix = " COM, anchor " if is_molecular(profile.species_a) else ""
    return [f"{prefix}[{suffix}{int(atom_index)}]" for atom_index in profile.atom_indices.tolist()]


def _plot_coordination_time_distance_projection(
    profiles: list[CoordinationProfile],
    *,
    time_axis: str,
    output: str | Path | None,
    show: bool,
    show_blocking: bool,
    preferred_backend: str | None,
    style: PlotStyle,
    title: str | None,
    x_label: str | None,
    y_label: str | None,
    x_scale: str,
    y_scale: str,
    x_lim: tuple[float | None, float | None] | list[float | None] | None,
    y_lim: tuple[float | None, float | None] | list[float | None] | None,
    x_ticks: list[float] | tuple[float, ...] | None,
    y_ticks: list[float] | tuple[float, ...] | None,
    x_tick_rotation: float | None,
    y_tick_rotation: float | None,
    x_label_font_size: int | None,
    y_label_font_size: int | None,
    x_label_pad: float | None,
    y_label_pad: float | None,
    title_pad: float | None,
    title_visible: bool | None,
    ticks_visible: bool | None,
    line_colors: list[str] | None,
    series_ids: list[str] | None,
    series_enabled: list[bool] | None,
    series_line_widths: list[float | None] | None,
    series_markers: list[str | None] | None,
    render_series_descriptors: list[dict[str, Any]] | None,
    series_normalization_modes: list[str | None] | None,
    series_normalization_values: list[float | None] | None,
    series_normalization_x_refs: list[float | None] | None,
    x_bin_width: float | None,
    x_bin_reducer: str | None,
    annotations: list[dict[str, Any]] | None,
    capture_state: dict[str, Any] | None,
    suppress_output_log: bool,
    matplotlib_rc: dict[str, Any] | None,
    figure_kwargs: dict[str, Any] | None,
    axes_kwargs: dict[str, Any] | None,
    line_kwargs: dict[str, Any] | None,
    grid_kwargs: dict[str, Any] | None,
    tick_params_kwargs: dict[str, Any] | None,
    tight_layout_kwargs: dict[str, Any] | None,
    savefig_kwargs: dict[str, Any] | None,
) -> Path | None:
    if not profiles:
        raise ValueError("At least one coordination profile is required.")

    (
        profiles,
        series_enabled,
        series_line_widths,
        series_markers,
        series_normalization_modes,
        series_normalization_values,
        series_normalization_x_refs,
    ) = _expand_time_distance_render_layers(
        profiles,
        series_ids=series_ids,
        render_series_descriptors=render_series_descriptors,
        series_enabled=series_enabled,
        series_line_widths=series_line_widths,
        series_markers=series_markers,
        series_normalization_modes=series_normalization_modes,
        series_normalization_values=series_normalization_values,
        series_normalization_x_refs=series_normalization_x_refs,
    )

    series_total = sum(max(0, int(profile.n_atoms)) for profile in profiles)
    if series_enabled is not None and len(series_enabled) != series_total:
        raise ValueError(
            "series_enabled count must match the number of plotted coordination atom series "
            f"({series_total})."
        )
    if line_colors is not None:
        LOGGER.warning(
            "Coordination 2D Heatmap ignores fixed line colors and uses coordination-number colors."
        )
    if series_markers is not None:
        LOGGER.warning("Coordination 2D Heatmap ignores per-series markers.")
    if series_normalization_modes is not None:
        LOGGER.warning("Coordination 2D Heatmap ignores per-series normalization settings.")
    if x_bin_width is not None:
        LOGGER.warning(
            "Coordination 2D Heatmap ignores x-bin settings (received %.6g; reducer=%s).",
            x_bin_width,
            x_bin_reducer or "mean",
        )

    from matplotlib.collections import LineCollection
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    segment_blocks: list[np.ndarray] = []
    segment_color_blocks: list[np.ndarray] = []
    point_x_values: list[float] = []
    point_y_values: list[float] = []
    point_color_values: list[float] = []
    series_index = 0
    default_x_label = "Time (ps)"
    default_y_label = _coordination_distance_label(profiles[0])
    for profile in profiles:
        x_values_template, resolved_x_label = _coordination_time_data(profile, time_axis=time_axis)
        default_x_label = resolved_x_label
        default_y_label = _coordination_distance_label(profile)
        for atom_column in range(profile.n_atoms):
            is_enabled = True if series_enabled is None else bool(series_enabled[series_index])
            series_index += 1
            if not is_enabled:
                continue
            x_values = np.asarray(x_values_template, dtype=float)
            y_values = np.asarray(profile.distance_to_surface[:, atom_column], dtype=float)
            color_values = np.asarray(profile.coordination_number[:, atom_column], dtype=float)
            if x_values.size == 0:
                continue
            if x_values.size == 1:
                point_x_values.append(float(x_values[0]))
                point_y_values.append(float(y_values[0]))
                point_color_values.append(float(color_values[0]))
                continue
            segments, segment_colors = _build_xy_segments(
                x_values,
                y_values,
                color_values,
                cell_lengths_xy=None,
            )
            if segments.size == 0:
                continue
            segment_blocks.append(segments)
            segment_color_blocks.append(segment_colors)

    if not segment_blocks and not point_x_values:
        raise ValueError(
            "No enabled atom trajectories available for coordination 2D Heatmap plotting."
        )

    color_values_flat: list[np.ndarray] = []
    if segment_color_blocks:
        color_values_flat.extend(segment_color_blocks)
    if point_color_values:
        color_values_flat.append(np.asarray(point_color_values, dtype=float))
    concatenated_colors = np.concatenate(color_values_flat, axis=0)
    color_min = float(np.min(concatenated_colors))
    color_max = float(np.max(concatenated_colors))
    if np.isclose(color_min, color_max):
        color_max = color_min + 1.0
    norm = mcolors.Normalize(vmin=color_min, vmax=color_max)

    line_collection_kwargs = _sanitize_line_collection_kwargs(line_kwargs)
    explicit_line_width = None
    if series_line_widths:
        for value in series_line_widths:
            if value is not None:
                explicit_line_width = float(value)
                break
    line_collection_kwargs.setdefault(
        "linewidths",
        style.line_width if explicit_line_width is None else explicit_line_width,
    )
    marker_size = max(9.0, (style.line_width * 7.0) ** 2)

    active_backend = configure_matplotlib_backend(
        interactive=show, preferred_backend=preferred_backend
    )
    del active_backend
    rc_context_args: dict[str, Any] = {"font.family": style.font_family, "text.parse_math": True}
    if matplotlib_rc is not None:
        rc_context_args.update(dict(matplotlib_rc))
    with plt.rc_context(rc_context_args):
        fig, ax = plt.subplots(figsize=style.figure_size, FigureClass=PlotFigure)
        if figure_kwargs is not None:
            fig.set(**dict(figure_kwargs))

        mappable = None
        if segment_blocks:
            segments_all = np.concatenate(segment_blocks, axis=0)
            segment_color_all = np.concatenate(segment_color_blocks, axis=0)
            collection = LineCollection(
                segments_all,
                cmap="turbo",
                norm=norm,
                **line_collection_kwargs,
            )
            collection.set_array(segment_color_all)
            ax.add_collection(collection)
            mappable = collection
        if point_x_values:
            scatter = ax.scatter(
                np.asarray(point_x_values, dtype=float),
                np.asarray(point_y_values, dtype=float),
                c=np.asarray(point_color_values, dtype=float),
                cmap="turbo",
                norm=norm,
                s=marker_size,
                edgecolors="none",
            )
            if mappable is None:
                mappable = scatter

        ax.autoscale()
        colorbar = fig.colorbar(mappable, ax=ax) if mappable is not None else None
        if colorbar is not None:
            colorbar.set_label("Coordination number", fontsize=style.label_font_size)
            colorbar.ax.tick_params(labelsize=style.tick_font_size)

        xlabel_kwargs: dict[str, Any] = {"fontsize": x_label_font_size or style.label_font_size}
        ylabel_kwargs: dict[str, Any] = {"fontsize": y_label_font_size or style.label_font_size}
        if x_label_pad is not None:
            xlabel_kwargs["labelpad"] = float(x_label_pad)
        if y_label_pad is not None:
            ylabel_kwargs["labelpad"] = float(y_label_pad)
        ax.set_xlabel(
            format_axis_label_units(resolve_explicit_plot_text(x_label, default_x_label)),
            **xlabel_kwargs,
        )
        ax.set_ylabel(
            format_axis_label_units(resolve_explicit_plot_text(y_label, default_y_label)),
            **ylabel_kwargs,
        )
        effective_title_pad = style.title_pad if title_pad is None else float(title_pad)
        if title_visible is False:
            ax.set_title("", fontsize=style.title_font_size, pad=effective_title_pad)
        else:
            ax.set_title(
                title
                or f"{profiles[0].species_a}-{profiles[0].species_b} distance vs time colored by CN",
                fontsize=style.title_font_size,
                pad=effective_title_pad,
            )

        ax.tick_params(axis="both", labelsize=style.tick_font_size)
        resolved_tick_params, tick_axis_hint, minor_ticks_mode = _extract_tick_controls(
            tick_params_kwargs
        )
        x_axis_tick_params = _axis_tick_params(tick_params_kwargs, "x")
        y_axis_tick_params = _axis_tick_params(tick_params_kwargs, "y")
        if x_tick_rotation is not None:
            x_axis_tick_params["rotation"] = float(x_tick_rotation)
        if y_tick_rotation is not None:
            y_axis_tick_params["rotation"] = float(y_tick_rotation)
        if resolved_tick_params:
            ax.tick_params(**resolved_tick_params)
        if x_axis_tick_params:
            ax.tick_params(axis="x", **x_axis_tick_params)
        if y_axis_tick_params:
            ax.tick_params(axis="y", **y_axis_tick_params)
        _apply_minor_tick_modes(
            ax,
            tick_params_kwargs=tick_params_kwargs,
            fallback_mode=minor_ticks_mode,
        )
        x_ticks_visible, y_ticks_visible = _resolve_tick_visibility(
            tick_params_kwargs,
            ticks_visible,
            tick_axis_hint,
        )
        if not x_ticks_visible:
            ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
        if not y_ticks_visible:
            ax.tick_params(axis="y", which="both", left=False, right=False, labelleft=False)

        _apply_plot_grid(ax, style=style, grid_kwargs=grid_kwargs)

        ax.set_xscale(x_scale)
        ax.set_yscale(y_scale)
        if x_ticks is not None:
            ax.set_xticks([float(value) for value in x_ticks])
        if y_ticks is not None:
            ax.set_yticks([float(value) for value in y_ticks])
        if x_lim is not None:
            left = None if x_lim[0] is None else float(x_lim[0])
            right = None if x_lim[1] is None else float(x_lim[1])
            ax.set_xlim(left=left, right=right)
        if y_lim is not None:
            bottom = None if y_lim[0] is None else float(y_lim[0])
            top = None if y_lim[1] is None else float(y_lim[1])
            ax.set_ylim(bottom=bottom, top=top)
        if axes_kwargs is not None:
            ax.set(**dict(axes_kwargs))
        annotation_summaries = _render_plot_annotations(ax, annotations)

        if tight_layout_kwargs is not None:
            fig.tight_layout(**dict(tight_layout_kwargs))
        else:
            fig.tight_layout()

        if capture_state is not None:
            capture_state.clear()
            capture_state.update(
                {
                    "title": str(ax.get_title()),
                    "title_visible": bool(
                        ax.title.get_visible() and bool(str(ax.get_title()).strip())
                    ),
                    "x_label": str(ax.get_xlabel()),
                    "y_label": str(ax.get_ylabel()),
                    "x_scale": str(ax.get_xscale()),
                    "y_scale": str(ax.get_yscale()),
                    "x_lim": [float(value) for value in ax.get_xlim()],
                    "y_lim": [float(value) for value in ax.get_ylim()],
                    "x_ticks": [float(value) for value in ax.get_xticks()],
                    "y_ticks": [float(value) for value in ax.get_yticks()],
                    "legend": False,
                    "legend_title": None,
                    "legend_loc": "best",
                    "series_labels": None,
                    "line_colors": None,
                    "markers": bool(point_x_values),
                    "component": "time-distance",
                    "time_axis": str(time_axis).strip().lower(),
                    "annotations_summary": annotation_summaries,
                }
            )

        output_path = None
        if output is not None:
            output_path = Path(output).expanduser().resolve()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            save_kwargs: dict[str, Any] = {}
            if savefig_kwargs is not None:
                save_kwargs.update(dict(savefig_kwargs))
            save_kwargs.setdefault("dpi", style.dpi)
            fig.savefig(output_path, **save_kwargs)
            if not suppress_output_log:
                LOGGER.info("Saved plot to '%s'.", output_path)

        if show:
            plt.show(block=show_blocking)
            if not show_blocking:
                plt.pause(0.001)

        if not (show and not show_blocking):
            plt.close(fig)
        return output_path


def _coordination_profile_for_interface_view(
    profile: CoordinationProfile,
    interface_view: str,
) -> CoordinationProfile:
    view = str(interface_view).strip().lower()
    if view not in {"full", "folded", "top", "bottom"}:
        raise ValueError("interface_view must be full, folded, top, or bottom.")
    if view == "full":
        if profile.axis_coordinate is None:
            raise ValueError(
                "This coordination profile has no raw surface-axis coordinates. "
                "Recompute the coordination analysis before plotting the full cell."
            )
        return replace(
            profile,
            distance_to_surface=np.asarray(profile.axis_coordinate, dtype=float),
            coordinate_mode="axis",
        )
    if view == "folded":
        return profile
    distances = (
        profile.distance_to_top_surface if view == "top" else profile.distance_to_bottom_surface
    )
    if distances is None or profile.interface_side is None:
        raise ValueError(f"The profile does not contain a {view} view.")
    side_value = 1 if view == "top" else -1
    mask = np.asarray(profile.interface_side) == side_value
    return replace(
        profile,
        distance_to_surface=np.where(mask, np.asarray(distances, dtype=float), np.nan),
        coordination_number=np.where(
            mask, np.asarray(profile.coordination_number, dtype=float), np.nan
        ),
    )


def plot_coordination_profile(
    profile: CoordinationProfile,
    output: str | Path | None = None,
    show: bool = True,
    show_blocking: bool = True,
    preferred_backend: str | None = None,
    series_id: str | None = None,
    style: PlotStyle = DEFAULT_PLOT_STYLE,
    data_contract: PlotDataContract | None = None,
    view_mapping: PlotViewMapping | None = None,
    component: str = "distance",
    time_axis: str = "ps",
    interface_view: str = "folded",
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    x_scale: str = "linear",
    y_scale: str = "linear",
    x_lim: tuple[float | None, float | None] | list[float | None] | None = None,
    y_lim: tuple[float | None, float | None] | list[float | None] | None = None,
    x_ticks: list[float] | tuple[float, ...] | None = None,
    y_ticks: list[float] | tuple[float, ...] | None = None,
    x_tick_rotation: float | None = None,
    y_tick_rotation: float | None = None,
    x_label_font_size: int | None = None,
    y_label_font_size: int | None = None,
    x_label_pad: float | None = None,
    y_label_pad: float | None = None,
    title_pad: float | None = None,
    x_axis_scale: float | None = None,
    x_axis_offset: float | None = None,
    title_visible: bool | None = None,
    ticks_visible: bool | None = None,
    markers: bool | None = None,
    legend: bool | None = None,
    legend_title: str | None = None,
    legend_loc: str = "best",
    line_label: str | None = None,
    line_colors: list[str] | None = None,
    error_config: dict[str, Any] | None = None,
    series_enabled: list[bool] | None = None,
    series_show_in_legend: list[bool] | None = None,
    series_line_widths: list[float | None] | None = None,
    series_markers: list[str | None] | None = None,
    series_fit_configs: list[dict[str, Any] | None] | None = None,
    series_cumulative_configs: list[dict[str, Any] | None] | None = None,
    render_series_descriptors: list[dict[str, Any]] | None = None,
    series_overrides_by_id: dict[str, dict[str, Any]] | None = None,
    cumulative_config: dict[str, Any] | None = None,
    series_normalization_modes: list[str | None] | None = None,
    series_normalization_values: list[float | None] | None = None,
    series_normalization_x_refs: list[float | None] | None = None,
    x_bin_width: float | None = None,
    x_bin_reducer: str | None = None,
    min_bin_points: int | None = None,
    annotations: list[dict[str, Any]] | None = None,
    integration_config: dict[str, Any] | None = None,
    capture_state: dict[str, Any] | None = None,
    suppress_output_log: bool = False,
    matplotlib_rc: dict[str, Any] | None = None,
    figure_kwargs: dict[str, Any] | None = None,
    axes_kwargs: dict[str, Any] | None = None,
    line_kwargs: dict[str, Any] | None = None,
    grid_kwargs: dict[str, Any] | None = None,
    legend_kwargs: dict[str, Any] | None = None,
    tick_params_kwargs: dict[str, Any] | None = None,
    tight_layout_kwargs: dict[str, Any] | None = None,
    savefig_kwargs: dict[str, Any] | None = None,
) -> Path | None:
    normalized_interface_view = str(interface_view).strip().lower()
    if normalized_interface_view == "all":
        raise ValueError(
            "interface_view='all' requires plot_coordination_profiles so the three views can be overlaid."
        )
    profile = _coordination_profile_for_interface_view(profile, normalized_interface_view)
    resolved_mapping = resolve_coordination_plot_mapping(
        contract=data_contract,
        profile=profile,
        mapping=view_mapping,
        component=component,
        time_axis=time_axis,
    )
    runtime_component = resolved_mapping.component
    runtime_time_axis = resolved_mapping.time_axis
    normalized_component = _normalize_component_token(runtime_component)
    if normalized_component == "time-distance":
        return _plot_coordination_time_distance_projection(
            [profile],
            time_axis=runtime_time_axis,
            output=output,
            show=show,
            show_blocking=show_blocking,
            preferred_backend=preferred_backend,
            style=style,
            title=title,
            x_label=x_label,
            y_label=y_label,
            x_scale=x_scale,
            y_scale=y_scale,
            x_lim=x_lim,
            y_lim=y_lim,
            x_ticks=x_ticks,
            y_ticks=y_ticks,
            x_tick_rotation=x_tick_rotation,
            y_tick_rotation=y_tick_rotation,
            x_label_font_size=x_label_font_size,
            y_label_font_size=y_label_font_size,
            x_label_pad=x_label_pad,
            y_label_pad=y_label_pad,
            title_pad=title_pad,
            title_visible=title_visible,
            ticks_visible=ticks_visible,
            line_colors=line_colors,
            series_ids=[series_id] if series_id is not None else None,
            series_enabled=series_enabled,
            series_line_widths=series_line_widths,
            series_markers=series_markers,
            render_series_descriptors=render_series_descriptors,
            series_normalization_modes=series_normalization_modes,
            series_normalization_values=series_normalization_values,
            series_normalization_x_refs=series_normalization_x_refs,
            x_bin_width=x_bin_width,
            x_bin_reducer=x_bin_reducer,
            annotations=annotations,
            capture_state=capture_state,
            suppress_output_log=suppress_output_log,
            matplotlib_rc=matplotlib_rc,
            figure_kwargs=figure_kwargs,
            axes_kwargs=axes_kwargs,
            line_kwargs=line_kwargs,
            grid_kwargs=grid_kwargs,
            tick_params_kwargs=tick_params_kwargs,
            tight_layout_kwargs=tight_layout_kwargs,
            savefig_kwargs=savefig_kwargs,
        )

    if normalized_component == "time":
        x_values, default_x = _coordination_time_data(profile, time_axis=runtime_time_axis)
        labels = _default_coordination_series_labels(profile)
        effective_legend = (profile.n_atoms <= 12) if legend is None else legend
        return plot_multi_line_series(
            [np.asarray(x_values, dtype=float) for _ in range(profile.n_atoms)],
            [
                np.asarray(profile.coordination_number[:, column], dtype=float)
                for column in range(profile.n_atoms)
            ],
            labels if line_label is None else [line_label, *labels[1:]],
            title=title or f"{profile.species_a}-{profile.species_b} coordination vs time",
            x_label=resolve_explicit_plot_text(x_label, default_x),
            y_label=resolve_explicit_plot_text(y_label, "Coordination number"),
            output=output,
            show=show,
            show_blocking=show_blocking,
            preferred_backend=preferred_backend,
            style=style,
            series_ids=[series_id] if series_id is not None else None,
            line_colors=line_colors,
            series_enabled=series_enabled,
            series_show_in_legend=series_show_in_legend,
            series_line_widths=series_line_widths,
            series_markers=series_markers,
            series_fit_configs=series_fit_configs,
            series_cumulative_configs=series_cumulative_configs,
            series_error_configs=[error_config] * profile.n_atoms
            if error_config is not None
            else None,
            series_raw_statistics=[True] * profile.n_atoms,
            series_frame_timestep_fs=[time_step_fs(profile.time_fs)] * profile.n_atoms,
            series_normalization_modes=series_normalization_modes,
            series_normalization_values=series_normalization_values,
            series_normalization_x_refs=series_normalization_x_refs,
            render_series_descriptors=render_series_descriptors,
            series_overrides_by_id=series_overrides_by_id,
            x_bin_width=x_bin_width,
            x_bin_reducer=x_bin_reducer,
            min_bin_points=min_bin_points,
            analysis_name="coordination",
            annotations=annotations,
            integration_config=integration_config,
            x_scale=x_scale,
            y_scale=y_scale,
            x_lim=x_lim,
            y_lim=y_lim,
            x_ticks=x_ticks,
            y_ticks=y_ticks,
            x_tick_rotation=x_tick_rotation,
            y_tick_rotation=y_tick_rotation,
            x_label_font_size=x_label_font_size,
            y_label_font_size=y_label_font_size,
            x_label_pad=x_label_pad,
            y_label_pad=y_label_pad,
            title_pad=title_pad,
            title_visible=title_visible,
            ticks_visible=ticks_visible,
            markers=markers,
            legend=effective_legend,
            legend_title=legend_title,
            legend_loc=legend_loc,
            capture_state=capture_state,
            matplotlib_rc=matplotlib_rc,
            figure_kwargs=figure_kwargs,
            axes_kwargs=axes_kwargs,
            line_kwargs=line_kwargs,
            grid_kwargs=grid_kwargs,
            legend_kwargs=legend_kwargs,
            tick_params_kwargs=tick_params_kwargs,
            tight_layout_kwargs=tight_layout_kwargs,
            savefig_kwargs=savefig_kwargs,
            suppress_output_log=suppress_output_log,
        )

    bin_width = _DEFAULT_DISTANCE_BIN_WIDTH_A if x_bin_width is None else float(x_bin_width)
    reducer = "mean" if x_bin_reducer is None else str(x_bin_reducer).strip().lower()
    x_values = np.asarray(profile.distance_to_surface, dtype=float).reshape(-1)
    y_values = np.asarray(profile.coordination_number, dtype=float).reshape(-1)
    line_label_resolved = line_label or f"{profile.species_a}-{profile.species_b}"
    effective_legend = False if legend is None else legend
    return plot_line_series(
        x_values,
        y_values,
        title=title or f"{profile.species_a}-{profile.species_b} coordination vs distance",
        x_label=resolve_explicit_plot_text(x_label, _coordination_distance_label(profile)),
        y_label=resolve_explicit_plot_text(y_label, "Coordination number"),
        output=output,
        show=show,
        show_blocking=show_blocking,
        preferred_backend=preferred_backend,
        series_id=series_id,
        line_label=line_label_resolved,
        line_color=line_colors[0] if line_colors else None,
        line_width_override=series_line_widths[0] if series_line_widths else None,
        line_marker=series_markers[0] if series_markers else None,
        line_visible=True if not series_enabled else bool(series_enabled[0]),
        show_in_legend=True if not series_show_in_legend else bool(series_show_in_legend[0]),
        fit_config=None if not series_fit_configs else series_fit_configs[0],
        cumulative_config=cumulative_config,
        raw_point_statistics=True,
        frame_timestep_fs=time_step_fs(profile.time_fs),
        frame_indices=np.repeat(np.arange(profile.n_frames), profile.n_atoms),
        error_config=error_config,
        normalization_mode=series_normalization_modes[0] if series_normalization_modes else None,
        normalization_value=series_normalization_values[0] if series_normalization_values else None,
        normalization_x_ref=series_normalization_x_refs[0] if series_normalization_x_refs else None,
        x_bin_width=bin_width,
        x_bin_reducer=reducer,
        min_bin_points=min_bin_points,
        analysis_name="coordination",
        annotations=annotations,
        integration_config=integration_config,
        style=style,
        x_scale=x_scale,
        y_scale=y_scale,
        x_lim=x_lim,
        y_lim=y_lim,
        x_ticks=x_ticks,
        y_ticks=y_ticks,
        x_tick_rotation=x_tick_rotation,
        y_tick_rotation=y_tick_rotation,
        x_label_font_size=x_label_font_size,
        y_label_font_size=y_label_font_size,
        x_label_pad=x_label_pad,
        y_label_pad=y_label_pad,
        title_pad=title_pad,
        x_axis_scale=x_axis_scale,
        x_axis_offset=x_axis_offset,
        title_visible=title_visible,
        ticks_visible=ticks_visible,
        markers=markers,
        legend=effective_legend,
        legend_title=legend_title,
        legend_loc=legend_loc,
        capture_state=capture_state,
        matplotlib_rc=matplotlib_rc,
        figure_kwargs=figure_kwargs,
        axes_kwargs=axes_kwargs,
        line_kwargs=line_kwargs,
        grid_kwargs=grid_kwargs,
        legend_kwargs=legend_kwargs,
        tick_params_kwargs=tick_params_kwargs,
        tight_layout_kwargs=tight_layout_kwargs,
        savefig_kwargs=savefig_kwargs,
        suppress_output_log=suppress_output_log,
    )


def plot_coordination_profiles(
    profiles: list[CoordinationProfile],
    output: str | Path | None = None,
    show: bool = True,
    show_blocking: bool = True,
    preferred_backend: str | None = None,
    style: PlotStyle = DEFAULT_PLOT_STYLE,
    data_contract: PlotDataContract | None = None,
    view_mapping: PlotViewMapping | None = None,
    component: str = "distance",
    time_axis: str = "ps",
    interface_view: str = "folded",
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    x_scale: str = "linear",
    y_scale: str = "linear",
    x_lim: tuple[float | None, float | None] | list[float | None] | None = None,
    y_lim: tuple[float | None, float | None] | list[float | None] | None = None,
    x_ticks: list[float] | tuple[float, ...] | None = None,
    y_ticks: list[float] | tuple[float, ...] | None = None,
    x_tick_rotation: float | None = None,
    y_tick_rotation: float | None = None,
    x_label_font_size: int | None = None,
    y_label_font_size: int | None = None,
    x_label_pad: float | None = None,
    y_label_pad: float | None = None,
    title_pad: float | None = None,
    x_axis_scale: float | None = None,
    x_axis_offset: float | None = None,
    title_visible: bool | None = None,
    ticks_visible: bool | None = None,
    markers: bool | None = None,
    legend: bool | None = None,
    legend_title: str | None = None,
    legend_loc: str = "best",
    series_ids: list[str] | None = None,
    series_labels: list[str] | None = None,
    line_colors: list[str] | None = None,
    series_error_configs: list[dict[str, Any] | None] | None = None,
    series_enabled: list[bool] | None = None,
    series_show_in_legend: list[bool] | None = None,
    series_line_widths: list[float | None] | None = None,
    series_markers: list[str | None] | None = None,
    series_fit_configs: list[dict[str, Any] | None] | None = None,
    series_cumulative_configs: list[dict[str, Any] | None] | None = None,
    render_series_descriptors: list[dict[str, Any]] | None = None,
    series_overrides_by_id: dict[str, dict[str, Any]] | None = None,
    series_normalization_modes: list[str | None] | None = None,
    series_normalization_values: list[float | None] | None = None,
    series_normalization_x_refs: list[float | None] | None = None,
    x_bin_width: float | None = None,
    x_bin_reducer: str | None = None,
    min_bin_points: int | None = None,
    annotations: list[dict[str, Any]] | None = None,
    integration_config: dict[str, Any] | None = None,
    capture_state: dict[str, Any] | None = None,
    suppress_output_log: bool = False,
    matplotlib_rc: dict[str, Any] | None = None,
    figure_kwargs: dict[str, Any] | None = None,
    axes_kwargs: dict[str, Any] | None = None,
    line_kwargs: dict[str, Any] | None = None,
    series_line_kwargs: list[dict[str, Any] | None] | None = None,
    grid_kwargs: dict[str, Any] | None = None,
    legend_kwargs: dict[str, Any] | None = None,
    tick_params_kwargs: dict[str, Any] | None = None,
    tight_layout_kwargs: dict[str, Any] | None = None,
    savefig_kwargs: dict[str, Any] | None = None,
) -> Path | None:
    normalized_interface_view = str(interface_view).strip().lower()
    if normalized_interface_view not in {"full", "folded", "top", "bottom", "all"}:
        raise ValueError("interface_view must be full, folded, top, bottom, or all.")
    original_profiles = profiles
    profile_view_names: list[str | None] = [None] * len(profiles)
    if normalized_interface_view in {"full", "top", "bottom"}:
        profiles = [
            _coordination_profile_for_interface_view(profile, normalized_interface_view)
            for profile in profiles
        ]
        axis_label = str(profiles[0].axis).upper() if profiles else "Z"
        view_label = (
            "Full cell (unfolded)"
            if normalized_interface_view == "full"
            else f"Positive-axis (+{axis_label})"
            if normalized_interface_view == "top"
            else f"Negative-axis (-{axis_label})"
        )
        profile_view_names = [view_label] * len(profiles)
    elif normalized_interface_view == "all":
        expanded_profiles: list[CoordinationProfile] = []
        expanded_views: list[str | None] = []
        for profile in profiles:
            for view in ("folded", "top", "bottom"):
                expanded_profiles.append(_coordination_profile_for_interface_view(profile, view))
                axis_label = str(profile.axis).upper()
                expanded_views.append(
                    "Combined interfaces (folded mean)"
                    if view == "folded"
                    else f"Positive-axis (+{axis_label})"
                    if view == "top"
                    else f"Negative-axis (-{axis_label})"
                )
        profiles = expanded_profiles
        profile_view_names = expanded_views
    if not profiles:
        raise ValueError("At least one coordination profile is required.")
    first_profile = profiles[0]
    resolved_mapping = resolve_coordination_plot_mapping(
        contract=data_contract,
        profile=first_profile,
        mapping=view_mapping,
        component=component,
        time_axis=time_axis,
    )
    runtime_component = resolved_mapping.component
    runtime_time_axis = resolved_mapping.time_axis
    normalized_component = _normalize_component_token(runtime_component)

    if normalized_interface_view == "all":
        # Each source contributes three interface curves. Preserve its styling
        # and give each rendered view a distinct ID, in the same profile order.
        source_views: list[tuple[int, str, str]] = []
        offset = 0
        for index, profile in enumerate(original_profiles):
            count = profile.n_atoms if normalized_component in {"time", "time-distance"} else 1
            for view_index, view in enumerate(("folded", "top", "bottom")):
                label = str(profile_view_names[3 * index + view_index])
                source_views.extend((offset + column, view, label) for column in range(count))
            offset += count

        def expand_options(values, *, labels=False, identifiers=False):
            if values is None:
                return None
            if len(values) != offset:
                raise ValueError(
                    "Series options must match the number of source coordination series."
                )
            return [
                f"{values[index]} ({label})"
                if labels
                else f"{values[index]}:{view}"
                if identifiers
                else values[index]
                for index, view, label in source_views
            ]

        series_ids = expand_options(series_ids, identifiers=True)
        series_labels = expand_options(series_labels, labels=True)
        line_colors = expand_options(line_colors)
        series_error_configs = expand_options(series_error_configs)
        series_enabled = expand_options(series_enabled)
        series_show_in_legend = expand_options(series_show_in_legend)
        series_line_widths = expand_options(series_line_widths)
        series_markers = expand_options(series_markers)
        series_fit_configs = expand_options(series_fit_configs)
        series_cumulative_configs = expand_options(series_cumulative_configs)
        series_normalization_modes = expand_options(series_normalization_modes)
        series_normalization_values = expand_options(series_normalization_values)
        series_normalization_x_refs = expand_options(series_normalization_x_refs)
        series_line_kwargs = expand_options(series_line_kwargs)
        if render_series_descriptors:
            render_series_descriptors = [
                {
                    **descriptor,
                    **{
                        key: f"{descriptor[key]}:{view}"
                        for key in ("series_id", "source_series_id", "source_id")
                        if descriptor.get(key)
                    },
                    "default_label": f"{descriptor.get('default_label', '')} ({view})",
                }
                for descriptor in render_series_descriptors
                for view in ("folded", "top", "bottom")
            ]
        if series_overrides_by_id:
            series_overrides_by_id = {
                f"{key}:{view}": value
                for key, value in series_overrides_by_id.items()
                for view in ("folded", "top", "bottom")
            }

    if normalized_component == "time-distance":
        return _plot_coordination_time_distance_projection(
            profiles,
            time_axis=runtime_time_axis,
            output=output,
            show=show,
            show_blocking=show_blocking,
            preferred_backend=preferred_backend,
            style=style,
            title=title,
            x_label=x_label,
            y_label=y_label,
            x_scale=x_scale,
            y_scale=y_scale,
            x_lim=x_lim,
            y_lim=y_lim,
            x_ticks=x_ticks,
            y_ticks=y_ticks,
            x_tick_rotation=x_tick_rotation,
            y_tick_rotation=y_tick_rotation,
            x_label_font_size=x_label_font_size,
            y_label_font_size=y_label_font_size,
            x_label_pad=x_label_pad,
            y_label_pad=y_label_pad,
            title_pad=title_pad,
            title_visible=title_visible,
            ticks_visible=ticks_visible,
            line_colors=line_colors,
            series_ids=series_ids,
            series_enabled=series_enabled,
            series_line_widths=series_line_widths,
            series_markers=series_markers,
            render_series_descriptors=render_series_descriptors,
            series_normalization_modes=series_normalization_modes,
            series_normalization_values=series_normalization_values,
            series_normalization_x_refs=series_normalization_x_refs,
            x_bin_width=x_bin_width,
            x_bin_reducer=x_bin_reducer,
            annotations=annotations,
            capture_state=capture_state,
            suppress_output_log=suppress_output_log,
            matplotlib_rc=matplotlib_rc,
            figure_kwargs=figure_kwargs,
            axes_kwargs=axes_kwargs,
            line_kwargs=line_kwargs,
            grid_kwargs=grid_kwargs,
            tick_params_kwargs=tick_params_kwargs,
            tight_layout_kwargs=tight_layout_kwargs,
            savefig_kwargs=savefig_kwargs,
        )

    if not use_multi_series_plot(
        profile_count=len(profiles),
        render_series_descriptors=render_series_descriptors,
        series_overrides_by_id=series_overrides_by_id,
    ):
        single_series_labels = series_labels
        if (
            normalized_component == "distance"
            and series_labels is not None
            and len(series_labels) == 1
        ):
            single_series_labels = [series_labels[0]]
        return plot_coordination_profile(
            profiles[0],
            output=output,
            show=show,
            show_blocking=show_blocking,
            preferred_backend=preferred_backend,
            style=style,
            data_contract=resolved_mapping.contract,
            view_mapping=resolved_mapping.mapping,
            component=runtime_component,
            time_axis=runtime_time_axis,
            title=title,
            x_label=x_label,
            y_label=y_label,
            x_scale=x_scale,
            y_scale=y_scale,
            x_lim=x_lim,
            y_lim=y_lim,
            x_ticks=x_ticks,
            y_ticks=y_ticks,
            x_tick_rotation=x_tick_rotation,
            y_tick_rotation=y_tick_rotation,
            x_label_font_size=x_label_font_size,
            y_label_font_size=y_label_font_size,
            x_label_pad=x_label_pad,
            y_label_pad=y_label_pad,
            title_pad=title_pad,
            x_axis_scale=x_axis_scale,
            x_axis_offset=x_axis_offset,
            title_visible=title_visible,
            ticks_visible=ticks_visible,
            markers=markers,
            legend=legend,
            legend_title=legend_title,
            legend_loc=legend_loc,
            series_id=None if not series_ids else str(series_ids[0]),
            line_label=None if not single_series_labels else single_series_labels[0],
            line_colors=line_colors,
            series_enabled=series_enabled,
            series_show_in_legend=series_show_in_legend,
            series_line_widths=series_line_widths,
            series_markers=series_markers,
            series_fit_configs=series_fit_configs,
            series_cumulative_configs=series_cumulative_configs,
            render_series_descriptors=render_series_descriptors,
            series_overrides_by_id=series_overrides_by_id,
            cumulative_config=None
            if not series_cumulative_configs
            else series_cumulative_configs[0],
            error_config=None if not series_error_configs else series_error_configs[0],
            series_normalization_modes=series_normalization_modes,
            series_normalization_values=series_normalization_values,
            series_normalization_x_refs=series_normalization_x_refs,
            x_bin_width=x_bin_width,
            x_bin_reducer=x_bin_reducer,
            min_bin_points=min_bin_points,
            annotations=annotations,
            integration_config=integration_config,
            capture_state=capture_state,
            suppress_output_log=suppress_output_log,
            matplotlib_rc=matplotlib_rc,
            figure_kwargs=figure_kwargs,
            axes_kwargs=axes_kwargs,
            line_kwargs=line_kwargs,
            grid_kwargs=grid_kwargs,
            legend_kwargs=legend_kwargs,
            tick_params_kwargs=tick_params_kwargs,
            tight_layout_kwargs=tight_layout_kwargs,
            savefig_kwargs=savefig_kwargs,
        )

    if normalized_component == "time":
        default_labels: list[str] = []
        x_series: list[np.ndarray] = []
        y_series: list[np.ndarray] = []
        default_x_label = "Time (ps)"
        for profile, view_name in zip(profiles, profile_view_names):
            x_values, default_x_label = _coordination_time_data(
                profile,
                time_axis=runtime_time_axis,
            )
            for column, atom_index in enumerate(profile.atom_indices.tolist()):
                x_series.append(np.asarray(x_values, dtype=float))
                y_series.append(np.asarray(profile.coordination_number[:, column], dtype=float))
                prefix = profile.species_a if profile.species_a != "ALL" else "A"
                label = f"{prefix}[{int(atom_index)}]"
                default_labels.append(label if view_name is None else f"{label} ({view_name})")
        labels = resolve_series_labels(default_labels, series_labels, series_kind="coordination")
        effective_legend = (len(labels) <= 12) if legend is None else legend
        return plot_multi_line_series(
            x_series,
            y_series,
            labels,
            title=title or "Continuous coordination vs time",
            x_label=resolve_explicit_plot_text(x_label, default_x_label),
            y_label=resolve_explicit_plot_text(y_label, "Coordination number"),
            output=output,
            show=show,
            show_blocking=show_blocking,
            preferred_backend=preferred_backend,
            series_ids=series_ids,
            style=style,
            line_colors=line_colors,
            series_enabled=series_enabled,
            series_show_in_legend=series_show_in_legend,
            series_line_widths=series_line_widths,
            series_markers=series_markers,
            series_fit_configs=series_fit_configs,
            series_cumulative_configs=series_cumulative_configs,
            series_error_configs=series_error_configs,
            series_raw_statistics=[True] * len(labels),
            series_frame_timestep_fs=[
                time_step_fs(p.time_fs) for p in profiles for _ in range(p.n_atoms)
            ],
            series_normalization_modes=series_normalization_modes,
            series_normalization_values=series_normalization_values,
            series_normalization_x_refs=series_normalization_x_refs,
            render_series_descriptors=render_series_descriptors,
            series_overrides_by_id=series_overrides_by_id,
            x_bin_width=x_bin_width,
            x_bin_reducer=x_bin_reducer,
            min_bin_points=min_bin_points,
            analysis_name="coordination",
            annotations=annotations,
            integration_config=integration_config,
            x_scale=x_scale,
            y_scale=y_scale,
            x_lim=x_lim,
            y_lim=y_lim,
            x_ticks=x_ticks,
            y_ticks=y_ticks,
            x_tick_rotation=x_tick_rotation,
            y_tick_rotation=y_tick_rotation,
            x_label_font_size=x_label_font_size,
            y_label_font_size=y_label_font_size,
            x_label_pad=x_label_pad,
            y_label_pad=y_label_pad,
            x_axis_scale=x_axis_scale,
            x_axis_offset=x_axis_offset,
            title_visible=title_visible,
            ticks_visible=ticks_visible,
            markers=markers,
            legend=effective_legend,
            legend_title=legend_title,
            legend_loc=legend_loc,
            capture_state=capture_state,
            matplotlib_rc=matplotlib_rc,
            figure_kwargs=figure_kwargs,
            axes_kwargs=axes_kwargs,
            line_kwargs=line_kwargs,
            series_line_kwargs=series_line_kwargs,
            grid_kwargs=grid_kwargs,
            legend_kwargs=legend_kwargs,
            tick_params_kwargs=tick_params_kwargs,
            tight_layout_kwargs=tight_layout_kwargs,
            savefig_kwargs=savefig_kwargs,
            suppress_output_log=suppress_output_log,
        )

    reducer = "mean" if x_bin_reducer is None else str(x_bin_reducer).strip().lower()
    bin_width = _DEFAULT_DISTANCE_BIN_WIDTH_A if x_bin_width is None else float(x_bin_width)
    x_series = []
    y_series = []
    default_labels = []
    default_x_label = _coordination_distance_label(profiles[0])
    for profile, view_name in zip(profiles, profile_view_names):
        x_series.append(np.asarray(profile.distance_to_surface, dtype=float).reshape(-1))
        y_series.append(np.asarray(profile.coordination_number, dtype=float).reshape(-1))
        label = f"{profile.species_a}-{profile.species_b}"
        default_labels.append(label if view_name is None else f"{label} ({view_name})")
        default_x_label = _coordination_distance_label(profile)
    labels = resolve_series_labels(default_labels, series_labels, series_kind="coordination")
    effective_legend = True if legend is None else legend
    return plot_multi_line_series(
        x_series,
        y_series,
        labels,
        title=title or "Continuous coordination vs distance",
        x_label=resolve_explicit_plot_text(x_label, default_x_label),
        y_label=resolve_explicit_plot_text(y_label, "Coordination number"),
        output=output,
        show=show,
        show_blocking=show_blocking,
        preferred_backend=preferred_backend,
        series_ids=series_ids,
        style=style,
        line_colors=line_colors,
        series_enabled=series_enabled,
        series_show_in_legend=series_show_in_legend,
        series_line_widths=series_line_widths,
        series_markers=series_markers,
        series_fit_configs=series_fit_configs,
        series_cumulative_configs=series_cumulative_configs,
        series_error_configs=series_error_configs,
        series_raw_statistics=[True] * len(labels),
        series_frame_timestep_fs=[time_step_fs(p.time_fs) for p in profiles],
        series_frame_indices=[np.repeat(np.arange(p.n_frames), p.n_atoms) for p in profiles],
        series_normalization_modes=series_normalization_modes,
        series_normalization_values=series_normalization_values,
        series_normalization_x_refs=series_normalization_x_refs,
        render_series_descriptors=render_series_descriptors,
        series_overrides_by_id=series_overrides_by_id,
        x_bin_width=bin_width,
        x_bin_reducer=reducer,
        min_bin_points=min_bin_points,
        analysis_name="coordination",
        annotations=annotations,
        integration_config=integration_config,
        x_scale=x_scale,
        y_scale=y_scale,
        x_lim=x_lim,
        y_lim=y_lim,
        x_ticks=x_ticks,
        y_ticks=y_ticks,
        x_tick_rotation=x_tick_rotation,
        y_tick_rotation=y_tick_rotation,
        title_visible=title_visible,
        ticks_visible=ticks_visible,
        markers=markers,
        legend=effective_legend,
        legend_title=legend_title,
        legend_loc=legend_loc,
        capture_state=capture_state,
        matplotlib_rc=matplotlib_rc,
        figure_kwargs=figure_kwargs,
        axes_kwargs=axes_kwargs,
        line_kwargs=line_kwargs,
        series_line_kwargs=series_line_kwargs,
        grid_kwargs=grid_kwargs,
        legend_kwargs=legend_kwargs,
        tick_params_kwargs=tick_params_kwargs,
        tight_layout_kwargs=tight_layout_kwargs,
        savefig_kwargs=savefig_kwargs,
        suppress_output_log=suppress_output_log,
    )
