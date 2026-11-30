"""Direct registration/projection against materialized scientific oracles."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from linak.analysis.interface_alignment import alignment_for_reference
from linak.analysis.interface_density import align_density_grid
from linak.analysis.interface_projection import defer_density_alignment, project_registered_fields
from linak.analysis.orientation_spatial import (
    BOTTOM_MOMENT_CHANNELS,
    _density_adapter,
    aligned_orientation_profile,
    spatial_orientation_map,
)
from linak.analysis.density import _geometry_project_density
from linak.cache import PREVIEW_CACHE
from linak.cancellation import ComputationCancelled, cancellation_scope
from tests.support.orientation_performance import orientation_case
from tests.test_orientation_alignment import _setting


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64, np.int64])
@pytest.mark.parametrize("expanded", [False, True])
def test_reindex_stored_sparse_indices_uses_exact_signed_integer_arithmetic(dtype, expanded):
    from linak.analysis.interface_density import _reindex

    old_shape = (2, 3, 4, 5)
    new_shape = (4, 5, 4, 5) if expanded else old_shape
    offsets = np.array([1, 2, 0, 0] if expanded else [0, 0, 0, 0], dtype=np.int64)
    coordinates = np.array([[0, 0, 0, 0], [1, 2, 3, 4], [1, 0, 2, 1]])
    flat = np.ravel_multi_index(coordinates.T, old_shape).astype(dtype)
    original = flat.copy()
    actual = _reindex(flat, old_shape, new_shape, offsets)
    expected = np.ravel_multi_index((coordinates + offsets).T, new_shape)
    assert actual.dtype == np.int64
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(flat, original)
    assert not np.shares_memory(actual, flat)


def test_reindex_preserves_integer_precision_above_float64_exact_range():
    from linak.analysis.interface_density import _reindex

    old_shape = (2, 2, 2**27, 2**27)
    new_shape = (3, 3, 2**27, 2**27)
    coordinate = (1, 0, 0, 17)
    flat = np.array([np.ravel_multi_index(coordinate, old_shape)], dtype=np.uint64)
    actual = _reindex(flat, old_shape, new_shape, np.array([1, 1, 0, 0]))
    assert actual[0] == np.ravel_multi_index((2, 1, 0, 17), new_shape)


@pytest.mark.parametrize("axes", [("x", "y"), ("x", "distance")])
def test_averaged_density_heatmap_registers_unsigned_indices_when_grid_expands(axes):
    from linak.analysis.density import density_grids_to_averaged_heatmap_profile

    profile = orientation_case(6, 1)
    source = replace(
        _density_adapter(profile),
        x_bin_edges=np.linspace(2.0, 10.0, 7),
        y_bin_edges=np.linspace(2.0, 10.0, 7),
    )
    stored = replace(
        source,
        flat_indices=source.flat_indices.astype(np.uint64),
        geometry_groups=[
            dict(group, flat_indices=group["flat_indices"].astype(np.uint64))
            for group in source.geometry_groups
        ],
    )
    settings = _setting(profile, translation=(0.173, 0.267))
    alignment = alignment_for_reference(source.interface_reference, settings)
    materialized = align_density_grid(source, alignment)
    assert len(materialized.x_bin_edges) > len(source.x_bin_edges)
    expected = density_grids_to_averaged_heatmap_profile(
        [materialized], x_axis=axes[0], y_axis=axes[1]
    )
    actual = density_grids_to_averaged_heatmap_profile(
        [stored], x_axis=axes[0], y_axis=axes[1], interface_alignments=settings
    )
    np.testing.assert_array_equal(actual.x_bin_edges, expected.x_bin_edges)
    np.testing.assert_array_equal(actual.y_bin_edges, expected.y_bin_edges)
    for name in ("density", "number_density", "top_number_density", "bottom_number_density"):
        np.testing.assert_allclose(
            getattr(actual, name), getattr(expected, name), rtol=1e-10, atol=1e-12, equal_nan=True
        )
    assert stored.flat_indices.dtype == np.uint64


@pytest.mark.parametrize("axes", [("x", "y"), ("y", "x"), ("x", "distance"), ("distance", "y")])
@pytest.mark.parametrize(
    "filters", [{}, {"x": (1.1, 8.7), "distance": (3.1, 5.8)}, {"z": (40.0, 50.0)}]
)
def test_all_registered_channels_and_densities_match_materialized_grids(axes, filters):
    p = orientation_case(9, 3)
    setting = _setting(p, matrix=((0, -1), (1, 0)), translation=(0.173, 0.267))
    source = _density_adapter(p)
    alignment = alignment_for_reference(p.interface_reference, setting)
    lazy = defer_density_alignment(source, alignment)
    materialized = align_density_grid(source, alignment, bottom_channels=BOTTOM_MOMENT_CHANNELS)
    edges = tuple(getattr(lazy, f"{axis}_bin_edges") for axis in axes)
    direct = project_registered_fields(
        lazy, axes, edges, filters, extra_channels=BOTTOM_MOMENT_CHANNELS
    )
    for side in ("folded", "top", "bottom", "full"):
        expected = _geometry_project_density(
            materialized, axes, edges, filters, interface_view=side
        )
        for actual, reference in zip(direct[side], expected):
            np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("quantity", ["average", "density", "density-weighted"])
@pytest.mark.parametrize("view", ["folded", "bottom"])
@pytest.mark.parametrize("axes", [("x", "y"), ("x", "distance")])
def test_spatial_means_pool_sources_and_interfaces_before_deriving_quantity(quantity, view, axes):
    profiles = [
        replace(orientation_case(8, groups), spatial_interface_view=view) for groups in (2, 3)
    ]
    setting = _setting(profiles[0], translation=(0.173, 0.267))
    filters = {"y": (2.0, 9.0)}
    aligned = [aligned_orientation_profile(p, axes, filters, setting) for p in profiles]
    expected = spatial_orientation_map(
        aligned,
        x_axis=axes[0],
        y_axis=axes[1],
        quantity=quantity,
        filters=filters,
        x_bin_width=3.0,
        y_bin_width=3.0,
        angle="azimuthal",
    )
    actual = spatial_orientation_map(
        profiles,
        x_axis=axes[0],
        y_axis=axes[1],
        quantity=quantity,
        filters=filters,
        x_bin_width=3.0,
        y_bin_width=3.0,
        angle="azimuthal",
        interface_alignments=setting,
    )
    np.testing.assert_allclose(
        actual.values, expected.values, rtol=1e-10, atol=1e-12, equal_nan=True
    )


def test_direct_projection_uses_bounded_batches_and_cancellation(monkeypatch):
    import linak.analysis.interface_projection as projection

    p = orientation_case(16, 2)
    alignment = alignment_for_reference(
        p.interface_reference, _setting(p, translation=(0.173, 0.267))
    )
    template = defer_density_alignment(_density_adapter(p), alignment)
    edges = (template.x_bin_edges, template.y_bin_edges)
    expected = project_registered_fields(template, ("x", "y"), edges, {})
    PREVIEW_CACHE.clear()
    monkeypatch.setattr(projection, "expansion_budget", lambda: 512)
    bounded = project_registered_fields(template, ("x", "y"), edges, {})
    for name in expected["channels"]:
        np.testing.assert_allclose(
            bounded["channels"][name], expected["channels"][name], atol=1e-12
        )
    PREVIEW_CACHE.clear()
    with pytest.raises(ComputationCancelled), cancellation_scope(lambda: True):
        project_registered_fields(template, ("x", "y"), edges, {})
    assert PREVIEW_CACHE.stats()["entry_count"] == 0


@pytest.mark.parametrize("axis", ["x", "distance"])
@pytest.mark.parametrize("angle", ["polar", "azimuthal"])
def test_registered_lines_match_materialized_moments(axis, angle):
    from linak.analysis.orientation import orientation_sparse_grid_to_line

    profile = orientation_case(12, 3)
    setting = _setting(profile, translation=(0.173, 0.267))
    filters = {"y": (2.0, 9.0)}
    moved = aligned_orientation_profile(profile, (axis,), filters, setting)
    expected = orientation_sparse_grid_to_line(moved, x_axis=axis, angle=angle, filters=filters)
    records: dict[str, Any] = {}
    actual = orientation_sparse_grid_to_line(
        profile,
        x_axis=axis,
        angle=angle,
        filters=filters,
        interface_alignments=setting,
        capture_registration=records,
    )
    for value, reference in zip(actual, expected):
        np.testing.assert_allclose(value, reference, atol=1e-12, rtol=1e-10, equal_nan=True)
    assert profile.interface_reference.reference_id in records
