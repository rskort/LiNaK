"""Behavioral checks for quantitative density masks and their GUI state."""

import csv
import os
from copy import deepcopy
from dataclasses import replace
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib import pyplot as plt

from linak import cli
from linak.analysis.density import (
    DensityHeatmapProfile,
    plot_density_profiles,
    save_density_profiles,
)
from linak.plot.density_masks import prepare_density_mask
from linak.plot.mappings.density_mapping import density_plot_options_to_view_mapping

pytestmark = pytest.mark.usefixtures("prepared_studio")


def field(species="H", values=None, frames=1):
    values = (
        np.array([[0.0, 2.0], [1.0, 4.0]]) if values is None else np.asarray(values, dtype=float)
    )
    return DensityHeatmapProfile(
        plane="xy",
        plane_axes=("x", "y"),
        species=species,
        x_bin_edges=np.array([0.0, 1.0, 3.0]),
        y_bin_edges=np.array([0.0, 2.0, 3.0]),
        x_bin_centers=np.array([0.5, 2.0]),
        y_bin_centers=np.array([1.0, 2.5]),
        density=values,
        units="g/cm^3",
        n_frames=frames,
    )


def layer(values=None, **options):
    profile = field(values=values)
    return {
        "series_id": "H",
        "series_label": "H",
        "species": "H",
        "color": "red",
        "x_edges": profile.x_bin_edges,
        "y_edges": profile.y_bin_edges,
        "values": profile.density,
        "heatmap": options,
    }


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("raw", [[0, 2], [1, 4]]),
        ("peak", [[0, 0.5], [0.25, 1]]),
        ("integral", [[0, 2 / 14], [1 / 14, 4 / 14]]),
        ("factor", [[0, 6], [3, 12]]),
    ],
)
def test_density_mask_normalization_uses_bin_areas(mode, expected):
    prepared = prepare_density_mask(layer(normalization=mode, factor=3))
    np.testing.assert_allclose(prepared["values"], expected)


@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("values", [np.zeros((2, 2)), np.ones((2, 2)), np.full((2, 2), np.nan)])
def test_empty_and_constant_fields_have_safe_limits(log, values):
    prepared = prepare_density_mask(layer(values, log_scale=log, normalization="integral"))
    assert np.isfinite(prepared["vmin"]) and prepared["vmin"] < prepared["vmax"]
    assert np.ma.count(prepared["masked_values"]) == (4 if np.all(values == 1) else 0)


@pytest.mark.parametrize(
    "options", [{"log_scale": True, "vmin": 0}, {"vmin": 5, "vmax": 1}, {"factor": -1}]
)
def test_invalid_mask_settings_identify_the_layer(options):
    with pytest.raises(ValueError, match="H:"):
        prepare_density_mask(layer(**options))


def render(profiles, **options):
    state: dict[str, Any] = {}
    plot_density_profiles(
        profiles,
        view_mapping=density_plot_options_to_view_mapping(view_type="heatmap_2d"),
        show=False,
        keep_figure_open=True,
        preferred_backend="Agg",
        capture_state=state,
        **options,
    )
    return state


def test_mask_transparency_legend_multiple_colorbars_and_quantitative_export(tmp_path):
    state = render(
        [field(), field("O")],
        series_overrides_by_id={
            "density-mask:H": {"alpha": 0.5, "color": "red", "heatmap": {"colorbar_enabled": True}},
            "density-mask:O": {
                "color": "blue",
                "heatmap": {"render_mode": "colormap", "cmap": "turbo", "colorbar_enabled": True},
            },
        },
    )
    try:
        state["figure"].canvas.draw()
        h, o = state["heatmap_layers"].values()
        np.testing.assert_allclose(h["artist"].get_facecolors()[:, 3], [0, 0.125, 0.25, 0.5])
        assert o["artist"].get_cmap().name == "turbo"
        assert len(state["figure"].axes) == 3
        assert [t.get_text() for t in state["axes"].get_legend().get_texts()] == ["H"]
        assert o["colorbar"].ax.yaxis.label.get_text().startswith("O:")
        assert not np.ma.getmaskarray(o["masked_values"])[0, 0]
        output = cli._write_plotted_data_export(state, tmp_path / "masks.csv")
        with output.open() as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 8
        assert {row["species"] for row in rows} == {"H", "O"}
        assert [float(row["value"]) for row in rows[:4]] == [0, 2, 1, 4]
    finally:
        plt.close(state["figure"])


def test_hidden_layer_retains_other_layer_color_and_no_default_colorbars():
    state = render(
        [field(), field("O")], series_overrides_by_id={"density-mask:H": {"enabled": False}}
    )
    try:
        assert list(state["heatmap_layers"]) == ["density-mask:O"]
        assert len(state["figure"].axes) == 1
        assert state["heatmap_layers"]["density-mask:O"]["color"] != ""
    finally:
        plt.close(state["figure"])


def test_stored_sources_remain_independent_layers(tmp_path):
    sources = []
    for index, frames in enumerate((1, 3)):
        sources.append(
            str(
                save_density_profiles(
                    [
                        replace(
                            field(species, np.full((2, 2), value), frames),
                            x_bin_edges=np.array([0.0, 1.0, 2.0]),
                            y_bin_edges=np.array([0.0, 1.0, 2.0]),
                            x_bin_centers=np.array([0.5, 1.5]),
                            y_bin_centers=np.array([0.5, 1.5]),
                        )
                        for species, value in (("H", index + 1), ("O", 10 * (index + 1)))
                    ],
                    tmp_path / f"source{index}.h5",
                )
            )
        )
    args = cli.build_parser().parse_args(["plot", "density", *sources, "--no-show"])
    args.view_mapping = density_plot_options_to_view_mapping(view_type="heatmap_2d")
    args.density_enabled_species = ["H", "O"]
    catalog = cli._build_density_gui_lazy_catalog(args, sources=sources)
    descriptors = catalog.series_descriptors
    assert [d["density_species"] for d in descriptors] == ["H", "H", "O", "O"]
    assert len({d["series_id"] for d in descriptors}) == 4
    assert all(len(d["density_heatmap_sources"]) == 1 for d in descriptors)
    context = catalog.build_render_context(args)
    for profile, value in zip(context.profile, (1, 2, 10, 20)):
        np.testing.assert_allclose(profile.density, value)
    assert [p.n_frames for p in context.profile] == [1, 3, 1, 3]
    args.density_enabled_species = ["O"]
    filtered = cli._build_density_gui_lazy_catalog(args, sources=sources)
    assert len(filtered.series_descriptors) == 4  # Hidden species remain discoverable.
    args.series_overrides = {
        descriptor["series_id"]: {"enabled": index == 3}
        for index, descriptor in enumerate(descriptors)
    }
    remaining = filtered.build_render_context(args)
    assert len(remaining.profile) == 1
    np.testing.assert_allclose(remaining.profile[0].density, 20)


def test_layer_visibility_and_mask_controls_survive_view_switch_and_profiles(monkeypatch):
    from tests.test_plot_state_updates import exercise_panel
    from linak.plot.profile_persistence import (
        build_plot_profile_payload,
        flatten_plot_profile_payload,
    )

    def inspect(window, _app):
        assert not hasattr(window, "_density_species_checkboxes")
        assert window._series_enabled_data == [True, False]
        window.density_view_type.setCurrentIndex(1)
        assert window._series_enabled_data == [True, True]
        editor = window._density_mask_editor
        editor.fields["normalization"].setCurrentIndex(1)
        editor.fields["colorbar_enabled"].setChecked(True)
        window._set_layer_indices_enabled([0], False)
        settings = window._collect_settings()
        assert "density_enabled_species" not in settings
        payload = build_plot_profile_payload("plot:density", settings)
        window._populate(flatten_plot_profile_payload("plot:density", payload))
        assert window._series_enabled_data == [False, True]
        window.density_view_type.setCurrentIndex(0)
        assert window._series_enabled_data == [True, False]
        window.density_view_type.setCurrentIndex(1)
        assert window._series_enabled_data == [False, True]
        assert window._density_mask_editor.fields["normalization"].currentData() == "peak"
        assert window._density_mask_editor.fields["colorbar_enabled"].isChecked()

    exercise_panel(
        monkeypatch, "density", inspect, settings_updates={"density_enabled_species": ["H"]}
    )


@pytest.mark.parametrize("axis", ["distance", "x", "y", "z"])
def test_file_profile_reopening_preserves_saved_coordinate(monkeypatch, tmp_path, axis):
    from ase import Atoms
    from linak.analysis.density import compute_all_density_profiles
    from linak.plot.mappings.density_mapping import density_view_mapping_to_plot_options
    from linak.plot.profile_persistence import serialize_plot_view_mapping

    frame = Atoms("HO", positions=[[1, 1, 1], [3, 3, 3]], cell=[5, 5, 5], pbc=True)
    source = save_density_profiles(
        compute_all_density_profiles(
            [frame], species="all", surface_mode="none", bin_width=1, grid_bin_width=1
        ),
        tmp_path / "density.h5",
    )
    callbacks = {}
    monkeypatch.setattr(
        cli, "_open_plot_settings_gui", lambda **kwargs: callbacks.update(kwargs) or 0
    )
    assert cli.main(["plot", str(source), "--gui"]) == 0
    initial = callbacks["initial_settings"]
    assert (
        density_view_mapping_to_plot_options(
            cli._coerce_runtime_view_mapping(initial["view_mapping"])
        )["x_mode"]
        == "distance"
    )
    settings = deepcopy(initial)
    settings["view_mapping"] = serialize_plot_view_mapping(
        density_plot_options_to_view_mapping(x_mode=axis)
    )
    callbacks["on_save"]("Saved axis", settings)
    assert cli.main(["plot", str(source), "--gui"]) == 0
    reopened = callbacks["initial_settings"]
    assert callbacks["initial_profile_name"] == "Saved axis"
    assert (
        density_view_mapping_to_plot_options(
            cli._coerce_runtime_view_mapping(reopened["view_mapping"])
        )["x_mode"]
        == axis
    )


def test_real_gui_preview_bridge_keeps_species_masks_and_styles(monkeypatch, tmp_path):
    from ase import Atoms
    from linak.analysis.density import compute_all_density_profiles
    from linak.plot.profile_persistence import serialize_plot_view_mapping

    frame = Atoms("HO", positions=[[1, 1, 1], [3, 3, 3]], cell=[5, 5, 5], pbc=True)
    source = save_density_profiles(
        compute_all_density_profiles(
            [frame], species="all", surface_mode="none", bin_width=1, grid_bin_width=1
        ),
        tmp_path / "density.h5",
    )
    callbacks = {}
    monkeypatch.setattr(
        cli, "_open_plot_settings_gui", lambda **kwargs: callbacks.update(kwargs) or 0
    )
    assert cli.main(["plot", str(source), "--gui"]) == 0
    settings = deepcopy(callbacks["initial_settings"])
    settings.update(
        view_mapping=serialize_plot_view_mapping(
            density_plot_options_to_view_mapping(view_type="heatmap_2d")
        ),
        density_enabled_species=["H", "O"],
        density_2d_x_axis="x",
        density_2d_y_axis="y",
        legend=True,
    )
    resolved = callbacks["on_resolve_series_defaults"](settings)
    settings["series_descriptors"] = resolved["series_descriptors"]
    settings["series_labels"] = resolved["series_labels"]
    ids = [d["series_id"] for d in resolved["series_descriptors"]]
    settings["series_overrides"] = {
        ids[0]: {"color": "#771122", "alpha": 0.4, "heatmap": {"normalization": "peak"}}
    }
    state = callbacks["on_preview_figure"](settings)
    try:
        assert len(state["heatmap_layers"]) == 2
        assert {layer["species"] for layer in state["heatmap_layers"].values()} == {"H", "O"}
        assert state["heatmap_layers"][ids[0]]["color"] == "#771122"
        assert state["heatmap_layers"][ids[0]]["alpha"] == 0.4
        assert state["heatmap_layers"][ids[0]]["values"].max() == pytest.approx(1)
        callbacks["on_save"]("Masks", settings)
        reloaded = callbacks["on_load_profile"]("Masks")
        assert reloaded["series_overrides"][ids[0]]["heatmap"]["normalization"] == "peak"
    finally:
        plt.close(state["figure"])


@pytest.mark.parametrize(
    "analysis",
    [
        "density",
        "position",
        "orientation",
        "rdf",
        "temperature",
        "coordination",
        "potential",
        "table",
    ],
)
def test_plot_settings_import_defaults_to_all_files(monkeypatch, analysis):
    from PySide6.QtWidgets import QFileDialog, QLineEdit
    from tests.test_plot_state_updates import exercise_panel

    def inspect(window, _app):
        calls = []
        monkeypatch.setattr(window, "_confirm_context_change", lambda **kwargs: True)

        def open_file(*args):
            calls.append(args)
            return "", ""

        monkeypatch.setattr(QFileDialog, "getOpenFileName", open_file)
        window._handle_import_json()
        assert calls[0][3].split(";;")[0] == "All files (*)"
        for widget in window.findChildren(QLineEdit):
            # Editable combo boxes display their selected option themselves.
            if widget.parent() is not None and widget.parent().inherits("QComboBox"):
                continue
            assert widget.text() or widget.placeholderText(), widget.objectName()

    exercise_panel(monkeypatch, analysis, inspect)


def test_mask_auto_controls_follow_canvas_without_becoming_overrides(monkeypatch, tmp_path):
    from tests.test_plot_state_updates import exercise_panel

    def inspect(window, app):
        window.density_view_type.setCurrentIndex(1)
        for row in range(window._nav_list.count()):
            if window._nav_list.item(row).text() == "Layers":
                window._nav_list.setCurrentRow(row)
                break
        settings = window._collect_settings()
        ids = [descriptor["series_id"] for descriptor in window._series_descriptors_data]
        state = render(
            [field(), field("O")],
            series_ids=ids,
            series_overrides_by_id=settings["series_overrides"],
        )
        window._install_preview_figure(state["figure"])
        window._apply_preview_state_to_synced_fields(state)
        window._preview_canvas.draw()
        app.processEvents()
        editor = window._density_mask_editor
        window._series_style_group.set_expanded(True, animate=False)
        app.processEvents()
        from PySide6.QtTest import QTest

        QTest.qWait(100)
        window._layers_scroll.ensureWidgetVisible(editor.fields["render_mode"])
        app.processEvents()
        assert editor.isVisible()
        assert window._layers_scroll.verticalScrollBar().maximum() > 0, (
            editor.sizeHint().height(),
            editor.height(),
            window._series_style_group.height(),
        )
        assert editor.fields["render_mode"].height() > 10
        assert editor.fields["vmax"].placeholderText() == "auto (4)"
        assert editor.fields["vmax"].text() == ""
        assert window._collect_settings()["series_overrides"][ids[0]]["heatmap"]["vmax"] is None
        state["heatmap_layers"][ids[0]]["artist"].set_clim(0, 8)
        window._preview_canvas.draw()
        assert editor.fields["vmax"].placeholderText() == "auto (8)"
        assert window._collect_settings()["series_overrides"][ids[0]]["heatmap"]["vmax"] is None
        window.grab().save(str(tmp_path / "density-mask-controls.png"))
        editor.fields["vmax"].setText("-")
        _settings, error = window._safe_collect_settings()
        assert error
        assert window._preview_figure is state["figure"]

    exercise_panel(monkeypatch, "density", inspect)


def test_creating_profile_uses_distance_without_changing_open_profile(monkeypatch):
    from tests.test_plot_state_updates import exercise_panel
    from linak.plot.mappings.density_mapping import density_view_mapping_to_plot_options
    from linak.plot.profile_persistence import serialize_plot_view_mapping

    def inspect(window, _app):
        assert window._selected_density_x_mode() == "x"
        defaults = window._resolved_default_profile_settings()
        options = density_view_mapping_to_plot_options(
            cli._coerce_runtime_view_mapping(defaults["view_mapping"])
        )
        assert options["x_mode"] == "distance"
        assert window._selected_density_x_mode() == "x"

    exercise_panel(
        monkeypatch,
        "density",
        inspect,
        settings_updates={
            "view_mapping": serialize_plot_view_mapping(
                density_plot_options_to_view_mapping(x_mode="x")
            )
        },
    )


def test_invalid_multi_mask_export_does_not_overwrite_existing_file(tmp_path):
    output = tmp_path / "masks.csv"
    output.write_text("existing data", encoding="utf-8")
    masks = [{"x_edges": [0, 1], "y_edges": [0, 1], "values": [[1, 2]]}] * 2
    with pytest.raises(ValueError, match="matching 2D"):
        cli._write_plotted_data_export({"plotted_heatmaps": masks}, output)
    assert output.read_text(encoding="utf-8") == "existing data"


def test_visible_auto_marker_controls_preserve_global_inheritance(monkeypatch):
    from tests.test_plot_state_updates import exercise_panel

    def inspect(window, _app):
        assert window.series_marker.currentText() == "auto"
        assert window.marker_type.currentText() == "o"
        window.marker_type.setCurrentText("auto")
        window.markers_mode.setCurrentText("on")
        settings = window._collect_settings()
        assert settings["markers"] is True
        assert "marker" not in (settings.get("line_kwargs") or {})
        assert all("marker" not in override for override in settings["series_overrides"].values())
        window.series_marker.setCurrentText("none")
        settings = window._collect_settings()
        selected_id = window._series_descriptor(window._series_active_index)["series_id"]
        assert settings["series_overrides"][selected_id]["marker"] == "none"

    exercise_panel(monkeypatch, "density", inspect)


def test_mask_construction_avoids_per_cell_color_conversion_and_legend_paths(monkeypatch):
    from matplotlib import colors
    from matplotlib.collections import QuadMesh

    calls = []
    original = colors.to_rgba

    def count_colors(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    def no_cell_paths(self):
        raise AssertionError("Automatic mask legends must not materialize mesh cell paths")

    monkeypatch.setattr(colors, "to_rgba", count_colors)
    monkeypatch.setattr(QuadMesh, "get_paths", no_cell_paths)
    n = 128
    profile = replace(
        field(), x_bin_edges=np.arange(n + 1), y_bin_edges=np.arange(n + 1), density=np.ones((n, n))
    )
    state = render([profile, replace(profile, species="O")])
    try:
        state["figure"].canvas.draw()
        assert len(calls) < 2000  # Previously tens of thousands, proportional to cell count.
        assert all(
            layer["artist"].get_alpha() is None for layer in state["heatmap_layers"].values()
        )
    finally:
        plt.close(state["figure"])


def test_retained_mask_normalization_starts_from_raw_data_and_layout_changes_fall_back():
    from linak.plot.density_masks import update_density_masks
    from linak.plot.plotting import DEFAULT_PLOT_STYLE

    state = render([field(), field("O")])
    try:
        layers = state["heatmap_layers"]
        order = list(layers)
        artist = layers[order[0]]["artist"]
        assert update_density_masks(
            layers,
            {order[0]: {"heatmap": {"normalization": "peak"}}},
            order,
            style=DEFAULT_PLOT_STYLE,
        )
        assert layers[order[0]]["values"].max() == 1
        assert update_density_masks(
            layers,
            {order[0]: {"alpha": 0.3, "heatmap": {"normalization": "factor", "factor": 2}}},
            order,
            style=DEFAULT_PLOT_STYLE,
        )
        np.testing.assert_allclose(layers[order[0]]["values"], field().density * 2)
        assert layers[order[0]]["artist"] is artist
        assert not update_density_masks(
            layers,
            {order[0]: {"heatmap": {"colorbar_enabled": True}}},
            order,
            style=DEFAULT_PLOT_STYLE,
        )
        with pytest.raises(ValueError):
            update_density_masks(
                layers,
                {order[0]: {"heatmap": {"vmin": 10, "vmax": 1}}},
                order,
                style=DEFAULT_PLOT_STYLE,
            )
        np.testing.assert_allclose(layers[order[0]]["values"], field().density * 2)
    finally:
        plt.close(state["figure"])


def test_mask_gui_appearance_edits_reuse_canvas_and_refresh_export(monkeypatch):
    from tests.test_plot_state_updates import exercise_panel

    def inspect(window, app):
        window.density_view_type.setCurrentIndex(1)
        ids = [d["series_id"] for d in window._series_descriptors_data]
        settings = window._collect_settings()
        state = render(
            [field(), field("O")],
            series_ids=ids,
            series_overrides_by_id=settings["series_overrides"],
        )
        window._install_preview_figure(state["figure"])
        window._apply_preview_state_to_synced_fields(state)
        window._preview_canvas.draw()
        app.processEvents()

        def no_rebuild(*args, **kwargs):
            raise AssertionError("Appearance edits must reuse retained meshes")

        monkeypatch.setattr(window, "_schedule_preview_update", no_rebuild)
        artist = state["heatmap_layers"][ids[0]]["artist"]
        from linak.plot import density_masks

        prepare = density_masks.prepare_density_mask
        monkeypatch.setattr(density_masks, "prepare_density_mask", no_rebuild)
        original_values = state["heatmap_layers"][ids[0]]["values"]
        window.series_alpha.setText("0.5")
        window.series_color.setText("#114477")
        assert state["heatmap_layers"][ids[0]]["values"] is original_values
        window.series_alpha.clear()
        assert state["heatmap_layers"][ids[0]]["alpha"] == 1.0
        window.series_alpha.setText("0.5")
        monkeypatch.setattr(density_masks, "prepare_density_mask", prepare)
        editor = window._density_mask_editor
        editor.fields["normalization"].setCurrentIndex(1)
        assert state["heatmap_layers"][ids[0]]["artist"] is artist
        assert state["heatmap_layers"][ids[0]]["color"] == "#114477"
        assert state["heatmap_layers"][ids[0]]["alpha"] == 0.5
        assert window._last_preview_state["plotted_heatmaps"][0]["values"].max() == 1
        assert window._preview_debounce_ms_for_sender(editor) == 100

    exercise_panel(monkeypatch, "density", inspect)
