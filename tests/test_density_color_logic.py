"""Density transfer functions, compositing, and the single visibility model."""

from copy import deepcopy

import numpy as np
import pytest
from matplotlib import pyplot as plt

from linak.plot.density_masks import prepare_density_mask, update_density_masks
from linak.plot.layer_state import consolidate_layer_visibility
from linak.plot.plotting import DEFAULT_PLOT_STYLE
from linak.plot.preview_data import PreviewRenderContext, preview_rendering
from tests.test_density_masks import field, layer, render

pytestmark = pytest.mark.usefixtures("prepared_studio")


@pytest.mark.parametrize("log", [False, True])
def test_colormap_zero_is_lowest_color_and_missing_stays_transparent(log):
    prepared = prepare_density_mask(
        layer([[0, 1], [4, np.nan]], render_mode="colormap", cmap="viridis", log_scale=log)
    )
    rgba = prepared["cmap"](prepared["norm"](prepared["masked_values"]))
    np.testing.assert_allclose(rgba[0, 0], prepared["cmap"](0.0))
    assert rgba[1, 1, 3] == 0
    assert not prepared["mask_nonpositive"]
    assert prepared["vmin"] == (1 if log else 0)


def test_negative_density_identifies_layer_and_mask_zeros_are_transparent():
    with pytest.raises(ValueError, match="H:.*nonnegative"):
        prepare_density_mask(layer([[0, -1], [2, 3]]))
    prepared = prepare_density_mask(layer([[0, 1], [2, np.nan]]))
    assert np.ma.getmaskarray(prepared["masked_values"])[0, 0]
    assert prepared["mask_nonpositive"]


@pytest.mark.parametrize("log", [False, True])
def test_background_is_below_masks_and_preview_zero_matches_full_render(log):
    overrides = {
        "density-mask:H": {"color": "red"},
        "density-mask:O": {
            "heatmap": {
                "render_mode": "colormap",
                "cmap": "viridis",
                "log_scale": log,
                "colorbar_enabled": True,
            }
        },
    }
    for preview in (False, True):
        with preview_rendering(PreviewRenderContext() if preview else None):
            state = render(
                [field(values=[[0, 1], [0, 0]]), field("O", [[0, 2], [1, np.nan]])],
                series_overrides_by_id=overrides,
            )
            try:
                state["figure"].canvas.draw()
                masks = state["heatmap_layers"]
                mask, background = masks.values()
                assert background["artist"].get_zorder() < mask["artist"].get_zorder()
                assert background["legend_proxy"] is None
                assert [t.get_text() for t in state["axes"].get_legend().get_texts()] == ["H"]
                if log:
                    assert "outside log scale" in background["colorbar"].ax.yaxis.label.get_text()
                expected = np.asarray(background["cmap"](0.0))
                if preview:
                    image = state["axes"]._linak_heatmap_composite._image.get_array()
                    np.testing.assert_allclose(
                        image[image.shape[0] // 4, image.shape[1] // 6] / 255,
                        expected,
                        atol=1 / 255,
                    )
                else:
                    np.testing.assert_allclose(background["artist"].get_facecolors()[0], expected)
            finally:
                plt.close(state["figure"])


def test_two_visible_colormaps_are_rejected_and_mode_changes_rebuild_layout():
    options = {
        f"density-mask:{species}": {"heatmap": {"render_mode": "colormap"}}
        for species in ("H", "O")
    }
    with pytest.raises(ValueError, match="one background"):
        render([field(), field("O")], series_overrides_by_id=options)
    plt.close("all")
    state = render([field()], series_overrides_by_id={})
    try:
        masks = state["heatmap_layers"]
        assert not update_density_masks(
            masks,
            {"density-mask:H": {"heatmap": {"render_mode": "colormap"}}},
            list(masks),
            style=DEFAULT_PLOT_STYLE,
        )
        assert masks["density-mask:H"]["heatmap"]["render_mode"] == "mask"
    finally:
        plt.close(state["figure"])


def test_old_visibility_filters_are_consumed_without_losing_layers_or_view_state():
    descriptors = [
        {"series_id": species, "density_species": species}
        for species in ("species:Pt_top", "H", "mol:H2O")
    ]
    settings = {
        "density_enabled_species": ["Pt", "mol:H2O"],
        "series_descriptors": descriptors,
        "series_overrides": {"mol:H2O": {"enabled": False, "color": "blue"}},
        "density_view_states": {"plot_2d_heatmap": {"series_descriptors": descriptors}},
    }
    before = deepcopy(settings)
    updated = consolidate_layer_visibility(settings, "density")
    assert settings == before
    assert "density_enabled_species" not in updated
    assert len(updated["series_descriptors"]) == 3
    assert updated["series_overrides"]["H"]["enabled"] is False
    assert updated["series_overrides"]["mol:H2O"]["color"] == "blue"
    nested = updated["density_view_states"]["plot_2d_heatmap"]
    assert "density_enabled_species" not in nested
    assert nested["series_overrides"]["H"]["enabled"] is False
    assert consolidate_layer_visibility(updated, "density") == updated
    empty = consolidate_layer_visibility({**settings, "density_enabled_species": []}, "density")
    assert all(not row["enabled"] for row in empty["series_overrides"].values())


def test_gui_background_switch_is_atomic_and_hides_ineffective_controls(monkeypatch):
    from tests.test_plot_state_updates import exercise_panel, _open_layers

    def inspect(window, app):
        window.density_view_type.setCurrentIndex(1)
        _open_layers(window, app)
        ids = window._current_series_id_order()
        editor = window._density_mask_editor
        editor.fields["render_mode"].setCurrentIndex(1)
        assert editor.fields["colorbar_enabled"].isChecked()
        assert window._series_color_row[1].isHidden()
        assert window.series_show_in_legend.isHidden()
        window.series_list.setCurrentRow(window._display_row_for_selection(1))
        assert not window._series_color_row[1].isHidden()
        editor.fields["render_mode"].setCurrentIndex(1)
        saved = window._collect_settings()
        maps = window._density_heatmap_options_by_id
        assert maps[ids[0]]["render_mode"] == "mask"
        assert maps[ids[1]]["render_mode"] == "colormap"
        assert window._current_series_id_order()[0] == ids[1]
        assert window._series_descriptor(window._series_active_index)["series_id"] == ids[1]
        window._handle_undo()
        assert window._density_heatmap_options_by_id[ids[0]]["render_mode"] == "colormap"
        assert window._density_heatmap_options_by_id[ids[1]]["render_mode"] == "mask"
        window._handle_redo()
        assert window._density_heatmap_options_by_id[ids[1]]["render_mode"] == "colormap"
        window._populate(saved)
        assert window._collect_settings()["series_overrides"] == saved["series_overrides"]
        window._move_series_by_delta(ids[1], 5)
        assert window._current_series_id_order()[0] == ids[1]

    exercise_panel(monkeypatch, "density", inspect)


def test_old_multiple_colormaps_are_normalized_on_load(monkeypatch):
    from tests.test_plot_state_updates import exercise_panel

    def inspect(window, _app):
        window.density_view_type.setCurrentIndex(1)
        saved = window._collect_settings()
        for descriptor in saved["series_descriptors"]:
            saved["series_overrides"][descriptor["series_id"]]["heatmap"]["render_mode"] = (
                "colormap"
            )
        saved["density_view_states"] = {}
        window._populate(saved)
        assert (
            sum(
                options["render_mode"] == "colormap"
                for options in window._density_heatmap_options_by_id.values()
            )
            == 1
        )
        assert "converted" in window._status_label.text()

    exercise_panel(monkeypatch, "density", inspect)


def test_density_grouping_preserves_custom_interleaved_order(monkeypatch):
    from tests.test_plot_state_updates import exercise_panel

    def inspect(window, _app):
        descriptors = [
            {"series_id": name, "default_label": name, "density_species": species}
            for name, species in (("h1", "H"), ("h2", "H"), ("o", "O"))
        ]
        window._apply_series_defaults(
            [d["default_label"] for d in descriptors], descriptors=descriptors
        )
        assert [row["kind"] for row in window._series_display_rows] == [
            "species",
            "base",
            "base",
            "base",
        ]
        window._move_series_by_delta("h2", 1)
        assert window._current_series_id_order() == ["h1", "o", "h2"]
        assert all(row["kind"] == "base" for row in window._series_display_rows)
        assert window._collect_settings()["series_order"] == ["h1", "o", "h2"]

    exercise_panel(monkeypatch, "density", inspect)


def test_reopen_old_filters_expands_hidden_layers_in_both_density_views(monkeypatch, tmp_path):
    from ase import Atoms
    from linak import cli
    from linak.analysis.density import compute_all_density_profiles, save_density_profiles
    from linak.plot.mappings.density_mapping import density_plot_options_to_view_mapping
    from linak.plot.profile_persistence import (
        build_plot_profile_payload,
        serialize_plot_view_mapping,
    )
    from linak.plot.plot_settings import write_plot_profile

    atoms = Atoms("HO", positions=[[1, 1, 1], [2, 2, 2]], cell=[4, 4, 4], pbc=True)
    source = save_density_profiles(
        compute_all_density_profiles(
            [atoms], species="all", surface_mode="none", bin_width=1, grid_bin_width=1
        ),
        tmp_path / "old.density.h5",
    )
    args = cli.build_parser().parse_args(["plot", str(source)])
    args.view_mapping = density_plot_options_to_view_mapping(view_type="heatmap_2d")
    catalog = cli._build_density_gui_lazy_catalog(args, sources=[str(source)])
    oxygen = next(d for d in catalog.series_descriptors if d["density_species"] == "O")
    state = {
        "view_mapping": serialize_plot_view_mapping(args.view_mapping),
        "_density_view_state_initialized": True,
        "series_descriptors": [oxygen],
        "series_overrides": {oxygen["series_id"]: {"color": "#123456"}},
    }
    write_plot_profile(
        source,
        "plot:density",
        build_plot_profile_payload(
            "plot:density",
            {
                "density_enabled_species": ["O"],
                "density_view_states": {"plot_2d_heatmap": state},
            },
        ),
    )
    before = source.read_bytes()
    captured = {}
    monkeypatch.setattr(
        cli, "_open_plot_settings_gui", lambda **kwargs: captured.update(kwargs) or 0
    )
    assert cli.main(["plot", str(source), "--gui"]) == 0
    settings = captured["initial_settings"]
    nested = settings["density_view_states"]["plot_2d_heatmap"]
    for view in (settings, nested):
        assert "density_enabled_species" not in view
        assert {d["density_species"] for d in view["series_descriptors"]} >= {"H", "O"}
        for descriptor in view["series_descriptors"]:
            enabled = view["series_overrides"].get(descriptor["series_id"], {}).get("enabled", True)
            assert enabled == (descriptor["density_species"] == "O")
    assert nested["series_overrides"][oxygen["series_id"]]["color"] == "#123456"
    assert source.read_bytes() == before
