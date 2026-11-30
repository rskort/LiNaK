"""Density coordinates survive profile population and collection."""

import pytest

from tests.test_plot_state_updates import exercise_panel
from linak.plot.mappings.density_mapping import density_plot_options_to_view_mapping
from linak.plot.profile_persistence import serialize_plot_view_mapping


@pytest.mark.parametrize("mode", ["distance", "x", "y", "z"])
@pytest.mark.parametrize("view", ["full", "folded"])
@pytest.mark.parametrize("symmetric", [False, True])
def test_density_coordinate_roundtrip(monkeypatch, mode, view, symmetric):
    mapping = serialize_plot_view_mapping(density_plot_options_to_view_mapping(x_mode=mode))
    settings = {
        "view_mapping": mapping,
        "x_mode": mode,
        "interface_view": view,
        "_profile_filter_options": {
            "surface_axis": "x",
            "surface_layout_resolved": "symmetric" if symmetric else "single",
            "surface_view_capabilities": ["full", "top", "bottom", "folded", "all"],
        },
    }

    def inspect(window, app):
        assert window._selected_density_x_mode() == mode
        saved = window._collect_settings()
        assert saved["view_mapping"] == mapping
        window._populate(saved)
        assert window._selected_density_x_mode() == mode
        assert window._collect_settings()["view_mapping"] == saved["view_mapping"]

    exercise_panel(monkeypatch, "density", inspect, settings_updates=settings)


def test_density_coordinate_defaults_to_distance(monkeypatch):
    def inspect(window, app):
        assert window._selected_density_x_mode() == "distance"
        assert window._current_density_mapping().x == "distance_to_surface"

    exercise_panel(monkeypatch, "density", inspect)


@pytest.mark.parametrize("view", ["full", "folded", "top", "bottom", "all"])
@pytest.mark.parametrize("mode", ["distance", "x", "y", "z"])
def test_density_renderer_preserves_requested_coordinate(view, mode):
    from linak.cli import _density_surface_representation_mode

    assert (
        _density_surface_representation_mode(
            interface_view=view,
            requested_mode=mode,
            axis="x",
            filter_options={"surface_axis": "x", "surface_layout_resolved": "symmetric"},
        )
        == mode
    )


@pytest.mark.parametrize("mode", ["distance", "x", "y", "z"])
def test_gui_mapping_wins_over_legacy_coordinate(mode):
    from argparse import Namespace
    from linak.cli import _apply_gui_settings_to_args, _coerce_runtime_view_mapping
    from linak.plot.mappings.density_mapping import density_view_mapping_to_plot_options

    args = Namespace(view_mapping=None, x_mode="x", quantity="mass")
    mapping = serialize_plot_view_mapping(density_plot_options_to_view_mapping(x_mode=mode))
    _apply_gui_settings_to_args(args, {"view_mapping": mapping, "x_mode": "x"})
    restored = _coerce_runtime_view_mapping(args.view_mapping)
    assert density_view_mapping_to_plot_options(restored)["x_mode"] == mode
