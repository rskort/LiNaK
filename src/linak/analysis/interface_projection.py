"""Conservative interface transfer directly into requested projection bins.

Only bounded remapping batches and the requested 1D/2D outputs are materialized;
there is no intermediate registered four-dimensional sparse grid to sort.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..cache import PREVIEW_CACHE
from ..cancellation import check_cancelled
from ..cell_geometry import cartesian_bounds
from .interface_alignment import validate_alignment
from .interface_density import _bottom_active, _lateral_ids, _reindex
from .interface_remap import (
    LateralTransfer,
    expansion_budget,
    interval_compatible,
    transfer_operator,
)

BASE_CHANNELS = (
    "mass_sum_g",
    "entity_sum",
    "top_mass_sum_g",
    "bottom_mass_sum_g",
    "top_entity_sum",
    "bottom_entity_sum",
)


@dataclass(frozen=True)
class ProjectionRegistration:
    source: Any
    alignment: Any


def _bounded_lateral_operator(operator, budget):
    """Compile small 2D stencils once for all normal bins and geometry groups.

    Large/sparse lateral domains keep the original streamed interval operator.
    This never constructs the product with the normal or distance dimensions.
    """
    if operator.intervals is None:
        return operator
    first, second = operator.intervals
    nx, ny = np.diff(first.offsets), np.diff(second.offsets)
    cells = int(np.prod(operator.source_shape))
    entries = int(nx.sum()) * int(ny.sum())
    # Include output buffers, offsets, masks, and bounded expansion temporaries.
    if 48 * entries + 32 * cells > budget:
        return operator
    key = id(operator), budget
    cached = PREVIEW_CACHE.get("interface.projection_transfer", key)
    if cached is not None:
        return cached[1]
    valid: list[Any] = [None, None]
    valid[operator.source_axes[0]] = nx > 0
    valid[operator.source_axes[1]] = ny > 0
    source_bins = np.flatnonzero(valid[0][:, None] & valid[1][None, :])
    targets = np.empty(entries, dtype=np.int64)
    weights = np.empty(entries, dtype=float)
    counts = np.zeros(len(source_bins), dtype=np.int64)
    written = 0
    for owners, destinations, fractions in operator.expand(source_bins, max(1, budget // 256)):
        check_cancelled()
        stop = written + len(owners)
        targets[written:stop], weights[written:stop] = destinations, fractions
        counts += np.bincount(owners, minlength=len(counts))
        written = stop
    compiled = LateralTransfer(
        operator.source_shape,
        operator.target_shape,
        source_bins=source_bins,
        offsets=np.r_[0, np.cumsum(counts)],
        targets=targets[:written],
        weights=weights[:written],
    )
    for array in (compiled.source_bins, compiled.offsets, compiled.targets, compiled.weights):
        assert array is not None
        array.flags.writeable = False
    check_cancelled()
    PREVIEW_CACHE.put("interface.projection_transfer", key, (operator, compiled))
    return compiled


def defer_density_alignment(profile, alignment, *, cache_identity=None):
    """A display-only adapter; materialized registration remains a separate API."""
    from .interface_density import align_density_grid

    if profile.interface_reference is None or not profile.geometry_groups:
        return align_density_grid(profile, alignment)  # retain original diagnostics
    validate_alignment(profile.interface_reference, alignment)
    if profile.interface_alignment_metadata is not None:
        raise ValueError("Apply alignment to the original density grid only.")
    if any(
        group.get(name) is None for group in profile.geometry_groups for name in BASE_CHANNELS[2:]
    ):
        return align_density_grid(profile, alignment)
    cache_key = (
        None
        if cache_identity is None
        else (
            cache_identity,
            alignment.matrix,
            tuple(float(x) for x in np.asarray(alignment.translation) % 1),
        )
    )
    if cache_key is not None:
        cached = PREVIEW_CACHE.get("interface.registration", cache_key)
        if cached is not None:
            check_cancelled()
            return replace(
                cached,
                interface_alignment_metadata={
                    **cached.interface_alignment_metadata,
                    **alignment.to_dict(),
                },
            )
    axes = profile.interface_reference.lateral_indices
    names = ("x", "y", "z", "distance")
    old_edges = [np.asarray(getattr(profile, f"{name}_bin_edges")) for name in names]
    new_edges = list(old_edges)
    offsets = np.zeros(4, dtype=int)
    for axis in axes:
        lower = min(
            cartesian_bounds(g["cell"], g["origin"])[axis, 0] for g in profile.geometry_groups
        )
        upper = max(
            cartesian_bounds(g["cell"], g["origin"])[axis, 1] for g in profile.geometry_groups
        )
        edge = old_edges[axis]
        width = edge[1] - edge[0]
        start = min(0, int(np.floor((lower - edge[0]) / width + 1e-9)))
        stop = max(len(edge) - 1, int(np.ceil((upper - edge[0]) / width - 1e-9)))
        new_edges[axis] = edge[0] + np.arange(start, stop + 1) * width
        offsets[axis] = -start
    shape = tuple(len(e) - 1 for e in new_edges)
    old_shape = tuple(len(e) - 1 for e in old_edges)
    result = replace(
        profile,
        **{f"{name}_bin_edges": edge for name, edge in zip(names, new_edges)},
        flat_indices=_reindex(profile.flat_indices, old_shape, shape, offsets),
        interface_alignment_metadata={
            **alignment.to_dict(),
            "source_grid_resolution_A": [float(e[1] - e[0]) for e in old_edges[:3]],
            "remapping": "conservative periodic footprint overlap",
        },
        _projection_registration=ProjectionRegistration(profile, alignment),
    )
    if cache_key is not None:
        check_cancelled()
        PREVIEW_CACHE.put("interface.registration", cache_key, result)
    return result


def _project_groups(template, axes, edges, filters, extra_channels):
    """Yield one geometry's extensive projected fields; share each transfer batch."""
    from .density import _density_grid_sparse_mask_and_indices, _density_grid_target_indices

    registration = template._projection_registration
    source, alignment = registration.source, registration.alignment
    lateral = list(source.interface_reference.lateral_indices)
    names = ("x", "y", "z", "distance")
    old_edges = [np.asarray(getattr(source, f"{name}_bin_edges")) for name in names]
    new_edges = [np.asarray(getattr(template, f"{name}_bin_edges")) for name in names]
    old_shape, new_shape = (tuple(len(e) - 1 for e in ee) for ee in (old_edges, new_edges))
    offsets = np.array([round((a[0] - b[0]) / (b[1] - b[0])) for a, b in zip(old_edges, new_edges)])
    strides = [int(np.prod(new_shape[a + 1 :], dtype=object)) for a in range(4)]
    channels = (*BASE_CHANNELS, *extra_channels)
    shape = tuple(len(edge) - 1 for edge in edges)
    size = int(np.prod(shape))
    max_entries = max(1, expansion_budget() // (2 * (16 + 8 * len(channels)) + 128))
    batch = min(65536, max_entries)
    # Tilted-cell clipping must use one union of occupied lateral bins per
    # geometry, independently of its normal shifts, as materialized registration
    # does. Retain only bounded 2D unions; large domains keep streaming.
    geometry_keys = []
    unions: dict[Any, Any] = {}
    union_bytes = 0
    union_budget = expansion_budget() // 4
    for group in source.geometry_groups:
        check_cancelled()
        basis = np.asarray(group["cell"])[np.ix_(lateral, lateral)]
        origin = np.asarray(group["origin"])[lateral]
        key = basis.tobytes(), origin.tobytes()
        geometry_keys.append(key)
        if interval_compatible(basis, alignment.matrix) or (key in unions and unions[key] is None):
            continue
        active = _bottom_active(group, extra_channels)
        bins = np.unique(
            _lateral_ids(np.asarray(group["flat_indices"])[active], old_shape, lateral)
        )
        previous = unions.get(key)
        merged = bins if previous is None else np.union1d(previous, bins)
        old_bytes = 0 if previous is None else previous.nbytes
        if union_bytes - old_bytes + merged.nbytes <= union_budget:
            unions[key] = merged
            union_bytes += merged.nbytes - old_bytes
        else:
            unions[key] = None
            union_bytes -= old_bytes
    operators: dict[Any, Any] = {}
    for group, geometry_key in zip(source.geometry_groups, geometry_keys):
        check_cancelled()
        original = np.asarray(group["flat_indices"], dtype=np.int64)
        output = {name: np.zeros(size) for name in channels}

        def accumulate(flat, source_rows, weights, bottom, *, group=group, output=output):
            probe = replace(template, flat_indices=flat)
            mask, indices = _density_grid_sparse_mask_and_indices(probe, filters=filters)
            if not np.any(mask):
                return
            target = tuple(
                _density_grid_target_indices(
                    probe,
                    axis,
                    indices[axis][mask],
                    target_edges=edge,
                    target_bin_width=float(edge[1] - edge[0]),
                )
                for axis, edge in zip(axes, edges)
            )
            destination = np.ravel_multi_index(target, shape)
            selected = source_rows[mask]
            ww = weights[mask] if bottom else None
            for name in channels:
                if bottom:
                    if name.startswith("top_"):
                        continue
                    channel = name if name.startswith("bottom_") else f"bottom_{name}"
                    values = np.asarray(group[channel])[selected] * ww
                else:
                    if name.startswith("bottom_"):
                        continue
                    values = np.asarray(group[name])[selected]
                    if not name.startswith("top_"):
                        values = values - np.asarray(group[f"bottom_{name}"])[selected]
                output[name] += np.bincount(destination, weights=values, minlength=size)

        for start in range(0, len(original), batch):
            check_cancelled()
            selected = np.arange(start, min(start + batch, len(original)))
            accumulate(
                _reindex(original[selected], old_shape, new_shape, offsets), selected, None, False
            )
        active = np.flatnonzero(_bottom_active(group, extra_channels))
        basis = np.asarray(group["cell"])[np.ix_(lateral, lateral)]
        origin = np.asarray(group["origin"])[lateral]
        bins = _lateral_ids(original[active], old_shape, lateral)
        operator = operators.get(geometry_key)
        if operator is None:
            analytical = interval_compatible(basis, alignment.matrix)
            union = unions.get(geometry_key)
            operator = transfer_operator(
                tuple(old_edges[a] for a in lateral),
                tuple(new_edges[a] for a in lateral),
                basis,
                origin,
                alignment,
                source_bins=None if analytical else union if union is not None else np.unique(bins),
            )
            operator = _bounded_lateral_operator(operator, expansion_budget())
            if analytical or union is not None:
                operators[geometry_key] = operator
        for start in range(0, len(active), batch):
            check_cancelled()
            selected = active[start : start + batch]
            local_bins = bins[start : start + batch]
            base = _reindex(original[selected], old_shape, new_shape, offsets)
            base -= (local_bins // old_shape[lateral[1]] + offsets[lateral[0]]) * strides[
                lateral[0]
            ]
            base -= (local_bins % old_shape[lateral[1]] + offsets[lateral[1]]) * strides[lateral[1]]
            for rows, target, weights in operator.expand(local_bins, max_entries):
                flat = (
                    base[rows]
                    + target // new_shape[lateral[1]] * strides[lateral[0]]
                    + target % new_shape[lateral[1]] * strides[lateral[1]]
                )
                accumulate(flat, selected[rows], weights, True)
        yield group, {name: values.reshape(shape) for name, values in output.items()}


def project_registered_fields(
    template, axes, edges, filters, *, extra_channels=(), with_density=True
):
    """Return raw extensive channels and all per-interface physical densities."""
    from .density import (
        _generic_geometry_volumes,
        _prismatic_geometry_volumes,
        ANGSTROM3_TO_CM3,
        ANGSTROM3_TO_NM3,
    )

    registration = template._projection_registration
    from .density import _normalized_density_grid_filters

    filters = _normalized_density_grid_filters(filters)
    key = (
        id(registration),
        tuple(axes),
        tuple(np.asarray(e).tobytes() for e in edges),
        tuple(sorted((key, tuple(value)) for key, value in filters.items())),
        tuple(extra_channels),
        with_density,
    )
    cached = PREVIEW_CACHE.get("interface.projected", key)
    if cached is not None:
        check_cancelled()
        return cached[1]
    shape = tuple(len(e) - 1 for e in edges)
    totals = {name: np.zeros(shape) for name in (*BASE_CHANNELS, *extra_channels)}
    densities = {side: [np.zeros(shape) for _ in range(3)] for side in ("full", "top", "bottom")}
    areas: dict[tuple[float, ...], np.ndarray] = {}
    for group, channels in _project_groups(template, axes, edges, filters, extra_channels):
        for name, values in channels.items():
            totals[name] += values
        if not with_density:
            continue
        for side in densities:
            single_bottom = (
                template.surface_reference is not None
                and template.surface_reference.resolved_layout == "single-bottom"
            )
            distance_side = (
                "bottom" if side == "bottom" or (side == "full" and single_bottom) else "top"
            )
            volumes = _prismatic_geometry_volumes(
                template, group, axes, edges, filters, area_cache=areas, distance_side=distance_side
            )
            if volumes is None:
                volumes = _generic_geometry_volumes(
                    template, group, axes, edges, filters, distance_side=distance_side
                )
            valid = volumes > 0
            prefix = "" if side == "full" else side + "_"
            mass, number, coverage = densities[side]
            mass += np.divide(
                channels[prefix + "mass_sum_g"], volumes, out=np.zeros(shape), where=valid
            )
            number += np.divide(
                channels[prefix + "entity_sum"], volumes, out=np.zeros(shape), where=valid
            )
            coverage[valid] += group["n_frames"]
    result: dict[str, Any] = {}
    if with_density:
        for side, (mass, number, coverage) in densities.items():
            divisor = np.where(coverage > 0, coverage, np.nan)
            result[side] = (
                mass / divisor / ANGSTROM3_TO_CM3,
                number / divisor / ANGSTROM3_TO_NM3,
                coverage,
            )
        symmetric = bool(template.surface_reference and template.surface_reference.is_symmetric)
        if symmetric:
            top, bottom = result["top"], result["bottom"]
            coverage = np.minimum(top[2], bottom[2])
            result["folded"] = (
                np.where(coverage > 0, 0.5 * (top[0] + bottom[0]), np.nan),
                np.where(coverage > 0, 0.5 * (top[1] + bottom[1]), np.nan),
                coverage,
            )
        else:
            result["folded"] = result["full"]
    result["channels"] = totals
    for value in result.values():
        for array in value.values() if isinstance(value, dict) else value:
            assert array is not None
        array.flags.writeable = False
    check_cancelled()
    PREVIEW_CACHE.put("interface.projected", key, (registration, result))
    return result
