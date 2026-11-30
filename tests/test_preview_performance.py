"""Scientific and bounded-work contracts for resolution-aware Studio previews."""

import io
import os
from dataclasses import replace
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from linak.plot.density_masks import draw_density_masks, update_density_masks
from linak.plot.plotting import PlotStyle, plot_multi_line_series
from linak.plot.preview_data import (
    PreviewRenderContext,
    ViewportLine,
    envelope_indices,
    preview_rendering,
    reduce_field,
)
from linak.plot.rendering import PlotFigure
from linak.plot.studio_state import RequestedPlotState, SettingsEdit


@pytest.mark.parametrize("log", [False, True])
def test_curve_envelope_preserves_extrema_order_gaps_and_boundary_segments(log):
    x = np.geomspace(1, 100, 100000) if log else np.linspace(1, 100, 100000)
    y = np.sin(x)
    y[4567], y[5678] = 100, -100
    y[6000:7000] = np.nan
    indices = envelope_indices(x, y, 1, 100, 128, log_x=log)
    assert len(indices) < 4 * 128 + 10
    assert {0, len(x) - 1, 4567, 5678, 5999, 6000, 6999, 7000} <= set(indices)
    assert np.all(np.diff(indices) > 0)
    zoom = envelope_indices(x, y, x[5000], x[7500], 32, log_x=log)
    assert zoom[0] <= 5000 and zoom[-1] >= 7500
    assert {5678, 6000, 6999} <= set(zoom)


def test_nonmonotonic_curves_keep_original_vertex_semantics():
    x = np.array([0, 1, 0, 2, 3] * 100)
    np.testing.assert_array_equal(envelope_indices(x, np.ones_like(x), 0, 3, 2), np.arange(len(x)))


def test_field_reduction_conserves_unequal_bin_areas_and_missing_coverage():
    values = np.array([[2.0, 0.0], [4.0, np.nan]])
    x, y = np.array([0.0, 1.0, 4.0]), np.array([0.0, 2.0, 5.0])
    reduced, coverage = reduce_field(values, x, y, [0.0, 4.0], [0.0, 5.0])
    integral = 2 * 2 + 4 * 6
    area = 2 + 3 + 6
    assert reduced[0, 0] == pytest.approx(integral / area)
    assert coverage[0, 0] == pytest.approx(area / 20)
    assert reduced[0, 0] * coverage[0, 0] * 20 == pytest.approx(integral)
    empty, covered = reduce_field(values, x, y, [10.0, 20.0], [0.0, 5.0])
    assert np.isnan(empty).all() and not covered.any()


def test_orientation_preview_pools_moments_before_division():
    values = np.array([[1.0], [-1.0]])
    moments = np.array([[10.0], [-1.0]]), np.array([[10.0], [1.0]])
    reduced, _ = reduce_field(
        values, [0.0, 1.0, 4.0], [0.0, 1.0], [0.0, 4.0], [0.0, 1.0], moments=moments
    )
    assert reduced[0, 0] == pytest.approx(9 / 11)


def test_numeric_preparation_cache_reuses_only_immutable_inputs():
    from linak.cache import PREVIEW_CACHE
    from linak.analysis.statistics import SeriesStatistics
    from linak.plot.plotting import _prepare_line_render_series

    PREVIEW_CACHE.clear()
    x, y = np.arange(20.0, dtype=float), np.arange(20.0, dtype=float)
    x.flags.writeable = y.flags.writeable = False
    with preview_rendering(PreviewRenderContext()):
        first, _ = _prepare_line_render_series(x_series=[x], y_series=[y], labels=["first"])
        second, _ = _prepare_line_render_series(x_series=[x], y_series=[y], labels=["renamed"])
        assert first[0] is second[0]
        assert not first[0].x.flags.writeable and not first[0].y.flags.writeable
        stats = SeriesStatistics(*(np.ones(20) for _ in range(4)))
        a, _ = _prepare_line_render_series(
            x_series=[x], y_series=[y], labels=["mutable stats"], series_statistics_data=[stats]
        )
        stats.sample_std[0] = 4.0
        b, _ = _prepare_line_render_series(
            x_series=[x], y_series=[y], labels=["mutable stats"], series_statistics_data=[stats]
        )
        assert a[0] is not b[0]
        assert stats.sample_std.flags.writeable
        mutable_y = y.copy()
        _prepare_line_render_series(x_series=[x], y_series=[mutable_y], labels=["mutable data"])
        assert mutable_y.flags.writeable
        mutable_y[0] = 7.0
        fresh, _ = _prepare_line_render_series(
            x_series=[x], y_series=[mutable_y], labels=["mutable data"]
        )
        assert fresh[0].y[0] == 7.0


def test_preview_curve_keeps_quantitative_arrays_and_exports_full_detail(monkeypatch):
    x = np.linspace(0, 100, 100000)
    y = np.sin(x)
    state: dict[str, Any] = {}
    plot_multi_line_series(
        [x],
        [y],
        ["signal"],
        title="",
        x_label="x",
        y_label="y",
        show=False,
        preferred_backend="Agg",
        keep_figure_open=True,
        capture_state=state,
        legend_loc="upper right",
        style=replace(PlotStyle(), figure_size=(8, 6)),
        render_context=PreviewRenderContext(),
    )
    fig = state["figure"]
    try:
        line = state["line_artists"][0] if "line_artists" in state else state["axes"].lines[0]
        assert isinstance(line, ViewportLine)
        fig.canvas.draw()
        assert len(line._display_line.get_xdata()) <= 4 * int(state["axes"].bbox.width) + 8
        np.testing.assert_array_equal(line.get_xdata(), x)
        payload = state["plotted_xy_series"][0]
        assert isinstance(payload["x"], np.ndarray) and len(payload["x"]) == len(x)
        full = []
        from matplotlib.lines import Line2D

        original = Line2D.draw

        def draw(artist, renderer):
            if artist is line:
                full.append(len(artist.get_xdata()))
            return original(artist, renderer)

        monkeypatch.setattr(Line2D, "draw", draw)
        fig.savefig(io.BytesIO(), format="png")
        assert full and all(size == len(x) for size in full)
    finally:
        from matplotlib import pyplot as plt

        plt.close(fig)


def test_export_array_capture_does_not_enable_preview_reduction(tmp_path):
    from linak import cli
    from linak.plot.preview_data import array_capture
    from matplotlib import pyplot as plt

    state: dict[str, Any] = {}
    x = np.linspace(0, 10, 10001)
    with array_capture():
        plot_multi_line_series(
            [x],
            [np.sin(x)],
            ["signal"],
            title="",
            x_label="x",
            y_label="y",
            show=False,
            preferred_backend="Agg",
            keep_figure_open=True,
            capture_state=state,
        )
    try:
        assert not isinstance(state["axes"].lines[0], ViewportLine)
        payload = state["plotted_xy_series"][0]
        assert isinstance(payload["x"], np.ndarray) and len(payload["x"]) == len(x)
        output = cli._write_plotted_data_export(state, tmp_path / "full.csv")
        assert len(output.read_text().splitlines()) == len(x) + 1
    finally:
        plt.close(state["figure"])


def test_composite_reuses_reductions_and_retains_layer_mappables(monkeypatch):
    from matplotlib.collections import QuadMesh
    import linak.plot.preview_data as presentation

    figure = PlotFigure(figsize=(4, 3))
    canvas = FigureCanvasAgg(figure)
    ax = figure.subplots()
    n = 256
    fields = [
        dict(
            series_id=str(i),
            series_label=str(i),
            values=np.ones((n, n)),
            x_edges=np.arange(n + 1),
            y_edges=np.arange(n + 1),
            color=color,
            heatmap={"vmin": 0, "vmax": 2},
        )
        for i, color in enumerate(("red", "blue"))
    ]
    with preview_rendering(PreviewRenderContext()):
        states, _ = draw_density_masks(ax, fields, style=PlotStyle())
    canvas.draw()
    composite = ax._linak_heatmap_composite
    assert composite._image.get_array().shape[0] <= ax.bbox.height + 1
    assert len(composite.layers) == 2
    cached = {key: values[0] for key, values in composite._reductions.items()}
    monkeypatch.setattr(
        presentation, "reduce_field", lambda *a, **kw: pytest.fail("appearance reprojected")
    )
    assert update_density_masks(
        states,
        {
            "0": {"alpha": 0.3, "heatmap": {"vmin": 0, "vmax": 2}},
            "1": {"heatmap": {"vmin": 0, "vmax": 2}},
        },
        ["1", "0"],
        style=PlotStyle(),
    )
    canvas.draw()
    assert all(composite._reductions[key][0] is value for key, value in cached.items())
    calls = []
    original = QuadMesh.draw

    def draw(mesh, renderer):
        calls.append(mesh.get_array().size)
        return original(mesh, renderer)

    monkeypatch.setattr(QuadMesh, "draw", draw)
    figure.savefig(io.BytesIO(), format="png")
    assert calls == [n * n, n * n]


def test_edit_commands_share_unchanged_layers_and_restore_nested_views():
    layers = {str(i): {"color": "red", "alpha": 1.0} for i in range(1000)}
    before = {"series_overrides": layers, "position_view_states": {"line_1d": {"x_mode": "x"}}}
    after = {**before, "series_overrides": {**layers, "42": {"color": "blue", "alpha": 0.5}}}
    edit = SettingsEdit.between(before, after)
    assert len(edit.changes) == 2
    applied = edit.apply(before)
    assert applied == after
    assert applied["series_overrides"]["43"] is layers["43"]
    assert applied["position_view_states"] is before["position_view_states"]
    assert edit.apply(applied, forward=False) == before
    state = RequestedPlotState()
    state.replace(before)
    revision = state.revisions
    state.replace(after)
    assert state.data_revision == revision[0]
    assert state.appearance_revision == revision[1] + 1
    assert state.signature(applied) == state.signature(after)
    assert state.signature(before) != state.signature(after)


def test_actual_layer_signals_update_only_the_active_row_and_undo(monkeypatch):
    from tests.test_plot_state_updates import exercise_panel

    def inspect(window, app):
        ds = [
            dict(
                series_id=f"atom:{i}", default_label=f"O [{i}]", position_species="O", atom_index=i
            )
            for i in range(1000)
        ]
        window._apply_series_defaults([d["default_label"] for d in ds], descriptors=ds)
        window._reset_undo_history()
        app.processEvents()
        active = window._series_active_index
        rows, collected = [], []
        original_row = window._apply_series_list_item_visuals
        original_collect = window._collect_layer_override

        def restyle(item, row):
            rows.append(row)
            return original_row(item, row)

        def collect(index):
            collected.append(index)
            return original_collect(index)

        monkeypatch.setattr(window, "_apply_series_list_item_visuals", restyle)
        monkeypatch.setattr(window, "_collect_layer_override", collect)
        monkeypatch.setattr(
            window,
            "_clear_series_list_widget_items",
            lambda: pytest.fail("appearance rebuilt all rows"),
        )
        window.series_show_in_legend.setCurrentText("off")
        assert len(rows) < 20 and set(collected) == {active}
        assert (
            window._requested_state.settings["series_overrides"][f"atom:{active}"]["show_in_legend"]
            is False
        )
        assert isinstance(window._undo_stack[-1], SettingsEdit)
        # Structural restoration may refresh the browser; lift the rebuild guard.
        monkeypatch.undo()
        window._handle_undo()
        assert window.series_show_in_legend.currentText() == "on"
        window._handle_redo()
        assert window.series_show_in_legend.currentText() == "off"
        # A second signal from the same widget is a new edit, not a duplicate
        # history notification from the first signal's connections.
        window.series_show_in_legend.setCurrentText("on")
        assert len(window._undo_stack) == 2
        window._handle_undo()
        assert window.series_show_in_legend.currentText() == "off"

    exercise_panel(monkeypatch, "position", inspect)


def test_canvas_retains_widget_and_blit_matches_full_draw():
    from PySide6.QtWidgets import QApplication
    from linak.plot.preview_canvas import PlotPreviewCanvas

    app = QApplication.instance() or QApplication([])
    figure = PlotFigure(figsize=(4, 3))
    ax = figure.subplots()
    layer = dict(
        series_id="signal",
        series_label="signal",
        color="red",
        values=np.arange(16, dtype=float).reshape(4, 4),
        x_edges=np.arange(5),
        y_edges=np.arange(5),
    )
    with preview_rendering(PreviewRenderContext()):
        states, _ = draw_density_masks(ax, [layer], style=PlotStyle())
    failures: list[Exception] = []
    canvas = PlotPreviewCanvas(figure, on_error=failures.append, on_recovered=lambda: None)
    canvas.draw()
    assert canvas._backgrounds is not None
    update_density_masks(states, {"signal": {"alpha": 0.4}}, ["signal"], style=PlotStyle())
    canvas.draw_incremental()
    incremental = np.asarray(canvas.buffer_rgba()).copy()
    canvas.draw()
    full = np.asarray(canvas.buffer_rgba()).copy()
    np.testing.assert_array_equal(incremental, full)
    assert not failures
    replacement = PlotFigure(figsize=(4, 3))
    replacement.subplots().plot([0, 1], [0, 1])
    canvas.replace_figure(replacement)
    canvas.draw()
    assert canvas.figure is replacement and replacement.canvas is canvas
    canvas.deleteLater()
    app.processEvents()


def test_canvas_auto_legend_uses_bounded_paths_without_changing_public_data():
    from inspect import signature

    from linak.plot.plotting import _update_legend

    figure = PlotFigure(figsize=(4, 3))
    canvas = FigureCanvasAgg(figure)
    ax = figure.subplots()
    x = np.linspace(0, 10, 100000)
    line = ViewportLine(x, np.sin(x), label="curve")
    ax.add_line(line)
    ax.autoscale_view()
    legend = _update_legend(ax, style=PlotStyle())
    canvas.draw()
    # Matplotlib versions supported on Python 3.9 predate the renderer argument.
    takes_renderer = "renderer" in signature(type(legend)._auto_legend_data).parameters
    _, paths, _ = (
        legend._auto_legend_data(canvas.get_renderer())
        if takes_renderer
        else legend._auto_legend_data()
    )
    assert len(paths[0].vertices) <= 4 * int(ax.bbox.width) + 8
    assert len(line.get_path().vertices) == len(x)
    assert len(line.get_xdata()) == len(x)


def test_preview_revision_guard_and_canvas_replacement(monkeypatch):
    from tests.test_plot_state_updates import exercise_panel

    def inspect(window, app):
        window._active_preview_generation = 123
        window._active_preview_revisions = window._requested_state.revisions[:3]
        window._pending_preview_request = None
        assert not window._preview_worker_result_is_stale(123)
        window.series_alpha.setText("0.5")
        assert window._preview_worker_result_is_stale(123)
        first, second = PlotFigure(), PlotFigure()
        first.subplots().plot([0, 1], [0, 1])
        second.subplots().plot([0, 1], [1, 0])
        window._install_preview_figure(first)
        canvas, toolbar = window._preview_canvas, window._preview_toolbar
        window._install_preview_figure(second)
        assert window._preview_canvas is canvas
        assert window._preview_toolbar is toolbar
        assert canvas.figure is second
        window._last_preview_state = {
            "figure": second,
            "axes": second.axes[0],
            "series_artists": {"current": second.axes[0].lines[0]},
        }
        window._apply_export_state_to_synced_fields({"figure": first, "axes": first.axes[0]})
        assert window._last_preview_state["figure"] is second
        assert window._last_preview_state["series_artists"]["current"].axes is second.axes[0]

    exercise_panel(monkeypatch, "density", inspect)


def test_viewport_preview_guard_uses_layer_count_instead_of_raw_point_count():
    from linak.cli import _PlotComplexityEstimate, _raise_or_warn_for_plot_complexity

    estimate = _PlotComplexityEstimate("density", 3, 10_000_000)
    _raise_or_warn_for_plot_complexity(estimate, interactive_gui=True, viewport_reduced=True)
    with pytest.raises(ValueError, match="too large"):
        _raise_or_warn_for_plot_complexity(estimate, interactive_gui=True)
    with pytest.raises(ValueError, match="too large"):
        _raise_or_warn_for_plot_complexity(
            replace(estimate, series_count=1000), interactive_gui=True, viewport_reduced=True
        )
