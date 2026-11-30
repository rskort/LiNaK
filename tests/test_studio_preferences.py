"""Application navigation, start-screen behavior, and extended preferences."""

from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QBoxLayout, QDialog, QFileDialog, QToolBar

from linak.gui.application import StudioWindow
from linak.gui.export_dialogs import choose_export_path
from linak.gui.preferences import Preferences, PreferencesDialog, PreferencesStore
from tests.test_studio_application import app as app, ready, store, wait_for


def test_single_menu_bar_and_result_tabs_only(app, tmp_path, monkeypatch):
    window = StudioWindow(preferences=store(tmp_path))
    window.show_restored()
    app.processEvents()
    assert [action.text().replace("&", "") for action in window.menuBar().actions()] == [
        "File",
        "View",
        "Settings…",
        "Help",
    ]
    assert not window.findChildren(QToolBar)
    assert window.tabs.count() == 0
    assert window.pages.currentWidget() is window.home
    assert not window.home.recent_section.isVisible()
    assert not window.save_action.isEnabled() and not window.detach_action.isEnabled()
    view = window.menuBar().actions()[1].menu()
    assert view.actions() == [window.detach_action]
    window.next_tab()  # Safe when there are no documents.
    panel = window.add_panel(
        dict(
            title="Plot",
            initial_settings={},
            on_preview=lambda settings: {},
            on_save=lambda *args: "saved",
        )
    )
    assert window.tabs.count() == 1
    assert window.pages.currentWidget() is window.result_area
    assert window.tabs.widget(0) is panel
    monkeypatch.setattr(panel, "confirm_close", lambda: True)
    assert window.close_panel(panel)
    assert window.pages.currentWidget() is window.home
    assert window.tabs.count() == 0


def test_start_screen_recent_display_activation_and_removal(app, tmp_path, monkeypatch):
    preferences = store(tmp_path)
    source = tmp_path / "a long result name.density.h5"
    source.write_text("untouched")
    preferences.add_recent(source)
    window = StudioWindow(preferences=preferences)
    window.show_restored()
    app.processEvents()
    assert window.home.recent_section.isVisible()
    item = window.recent_list.item(0)
    assert item.toolTip() == str(source)
    assert item.data(Qt.ItemDataRole.UserRole + 1) == tmp_path.name
    opened = []
    monkeypatch.setattr(window, "open_paths", lambda paths: opened.extend(paths))
    window.recent_list.setFocus()
    window.recent_list.setCurrentRow(0)
    QTest.keyClick(window.recent_list, Qt.Key.Key_Return)
    assert opened == [str(source)]
    preferences.save(replace(preferences.load(), recent_paths="full"))
    window.refresh_recents()
    assert window.recent_list.item(0).data(Qt.ItemDataRole.UserRole + 1) == str(tmp_path)
    window.recent_list.setCurrentRow(0)
    window.home.remove_selected()
    assert preferences.recents() == []
    assert source.read_text() == "untouched"
    assert not window.home.recent_section.isVisible()
    preferences.add_recent(source)
    preferences.save(replace(preferences.load(), show_recent_files=False))
    window.refresh_recents()
    assert not window.home.recent_section.isVisible()
    assert window.recent_menu.isEnabled()
    assert preferences.recents() == [str(source)]


def test_start_screen_stacks_without_resizing_the_window(app, tmp_path):
    preferences = store(tmp_path)
    preferences.add_recent(tmp_path / ("a" * 180 + ".h5"))
    window = StudioWindow(preferences=preferences)
    window.showNormal()
    window.resize(800, 600)
    app.processEvents()
    assert window.home.columns.direction() == QBoxLayout.Direction.TopToBottom
    geometry = window.geometry()
    window.refresh_recents()
    app.processEvents()
    assert window.geometry() == geometry
    assert window.home.horizontalScrollBar().maximum() == 0


def test_extended_preferences_roundtrip_and_invalid_values(app, tmp_path):
    preferences = store(tmp_path)
    chosen = replace(
        Preferences(),
        open_folder_mode="custom",
        open_folder=str(tmp_path),
        recent_paths="full",
        title_font_size=21,
        label_font_size=17,
        grid=False,
        grid_alpha=0,
        legend="off",
        figure_format="svg",
        data_format="tsv",
        data_include_metadata=True,
    )
    preferences.save(chosen)
    reopened = PreferencesStore(preferences.settings)
    assert reopened.load() == chosen
    assert reopened.load().plot_defaults()["legend"] is False
    assert reopened.load().plot_defaults()["grid_alpha"] == 0
    for key, value in {
        "grid_alpha": float("inf"),
        "title_font_size": -4,
        "figure_format": "invalid",
        "legend": "unknown",
    }.items():
        preferences.settings.setValue("preferences/" + key, value)
    restored = preferences.load()
    assert restored.grid_alpha == Preferences().grid_alpha
    assert restored.title_font_size is None
    assert restored.figure_format == "png" and restored.legend == "auto"


def test_settings_categories_reset_cancel_and_custom_folder_validation(app, tmp_path):
    preferences = store(tmp_path)
    preferences.save(replace(Preferences(), figure_width=11, figure_format="pdf"))
    dialog = PreferencesDialog(preferences.load())
    assert dialog.sections == ("General", "Plot Defaults", "Export")
    dialog.editors["recent_limit"].setValue(4)
    dialog.categories.setCurrentRow(1)
    dialog.restore_defaults()
    assert dialog.preferences().figure_width == Preferences().figure_width
    assert dialog.preferences().figure_format == "pdf"
    assert dialog.preferences().recent_limit == 4
    dialog.editors["open_folder_mode"].setCurrentIndex(1)
    dialog.editors["open_folder"].setText(str(tmp_path / "missing"))
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert not dialog.error.isHidden()
    assert dialog.categories.currentRow() == 0
    dialog.editors["open_folder"].setText(str(tmp_path))
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert preferences.load().figure_width == 11  # The dialog never persists on its own.
    dialog.reject()
    assert preferences.load().figure_format == "pdf"


def test_directory_modes_and_missing_custom_folders(app, tmp_path):
    preferences = store(tmp_path)
    original = tmp_path / "original"
    original.mkdir()
    exports = tmp_path / "exports"
    exports.mkdir()
    paths = (str(original / "traj.density.h5"),)
    assert preferences.export_directory(paths) == (str(original), None)
    preferences.save(
        replace(
            Preferences(),
            open_folder_mode="custom",
            open_folder=str(exports),
            export_folder_mode="custom",
            export_folder=str(exports),
        )
    )
    assert preferences.opening_directory() == (str(exports), None)
    assert preferences.export_directory(paths) == (str(exports), None)
    exports.rmdir()
    folder, warning = preferences.opening_directory()
    assert folder == str(Path.home()) and warning
    folder, warning = preferences.export_directory(paths)
    assert folder == str(original) and warning
    preferences.save(replace(Preferences(), export_folder_mode="last"))
    preferences.record_export(str(tmp_path / "success.png"))
    assert preferences.export_directory(paths) == (str(tmp_path), None)


@pytest.mark.parametrize("kind,extension", [("figure", "svg"), ("data", "tsv")])
def test_export_dialog_uses_current_preferences_and_original_filename(
    app, tmp_path, monkeypatch, kind, extension
):
    preferences = store(tmp_path)
    preferences.save(replace(Preferences(), figure_format="svg"))
    captured = {}

    def inspect(dialog):
        captured["suggestion"] = dialog.selectedFiles()[0]
        captured["filter"] = dialog.selectedNameFilter()
        assert dialog.defaultSuffix() == extension
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QFileDialog, "exec", inspect)
    assert (
        choose_export_path(
            None,
            preferences,
            (str(tmp_path / "traj.density.h5"),),
            kind,
            {"plot_data_format": "tsv"},
            warning=lambda message: pytest.fail(message),
        )
        == ""
    )
    ending = "_data" if kind == "data" else ""
    assert Path(captured["suggestion"]) == tmp_path / f"traj.density{ending}.{extension}"
    assert "*." + extension in captured["filter"]
    assert preferences.settings.value("history/last_export_directory") is None


def test_changed_defaults_wait_for_explicit_reset_and_preserve_saved_styles(
    app, tmp_path, monkeypatch
):
    from tests.test_studio_startup import _source

    source = tmp_path / "style.rdf.h5"
    _source(source, "rdf")
    preferences = store(tmp_path)
    preferences.save(
        replace(
            Preferences(),
            grid=False,
            grid_alpha=0,
            border=False,
            line_width=3.5,
            title_font_size=22,
            label_font_size=16,
            tick_font_size=14,
            legend_font_size=15,
            legend="off",
            data_format="tsv",
            data_include_metadata=True,
        )
    )
    window = StudioWindow(preferences=preferences)
    window.show_restored()
    window.open_paths([source])
    panel = next(iter(window.results))
    wait_for(app, lambda: ready(panel))
    chosen = panel._collect_settings()
    assert chosen["grid"] is False and chosen["legend"] is False and chosen["border"] is False
    assert chosen["grid_alpha"] == 0
    assert chosen["line_width"] == 3.5
    assert chosen["title_font_size"] == 22
    assert chosen["x_label_font_size"] == 16
    assert chosen["x_tick_font_size"] == 14
    assert chosen["legend_font_size"] == 15
    assert chosen["plot_data_format"] == "tsv" and chosen["plot_data_include_metadata"] is True
    window.save_current()
    before = source.read_bytes()
    preferences.save(replace(Preferences(), grid=True, line_width=7, title_font_size=40))
    assert panel._collect_settings()["line_width"] == 3.5
    assert window.close_panel(panel)
    window.open_paths([source])
    panel = next(iter(window.results))
    wait_for(app, lambda: ready(panel))
    assert panel._collect_settings()["line_width"] == 3.5
    assert panel._collect_settings()["title_font_size"] == 22
    assert panel._collect_settings()["grid"] is False
    assert source.read_bytes() == before
    monkeypatch.setattr(panel, "_confirm_reset_defaults", lambda: True)
    panel._handle_reset()
    assert panel._collect_settings()["line_width"] == 7
    assert panel._collect_settings()["title_font_size"] == 40
    assert source.read_bytes() == before
    monkeypatch.setattr(panel, "confirm_close", lambda: True)


def test_data_export_can_include_disabled_layers_without_changing_profile(tmp_path):
    from copy import deepcopy
    import numpy as np
    from linak.analysis.rdf import RDFProfile, save_rdf_profiles
    from linak.gui.sessions import OpenRequest, prepare_result_session

    source = tmp_path / "pairs.rdf.h5"
    save_rdf_profiles(
        [
            RDFProfile(
                "O", element, np.array([0.0, 1.0, 2.0]), np.array([0.5, 1.5]), np.array(values), 2
            )
            for element, values in (("H", [1.0, 2.0]), ("Na", [3.0, 4.0]))
        ],
        source,
    )
    before = source.read_bytes()
    session = prepare_result_session(OpenRequest.from_paths([source]), {})
    settings = deepcopy(session.initial_settings)
    descriptors = settings["series_descriptors"]
    assert len(descriptors) == 2
    hidden_id = descriptors[1]["series_id"]
    settings["series_overrides"] = {hidden_id: {"enabled": False}}
    settings["plot_data_enabled_only"] = True
    _, enabled = session.callbacks["on_save_data"](settings, str(tmp_path / "enabled.csv"))
    assert len(enabled["plotted_xy_series"]) == 1
    settings["plot_data_enabled_only"] = None
    _, automatic = session.callbacks["on_save_data"](settings, str(tmp_path / "automatic.csv"))
    assert len(automatic["plotted_xy_series"]) == 1
    settings["plot_data_enabled_only"] = False
    snapshot = deepcopy(settings)
    _, all_layers = session.callbacks["on_save_data"](settings, str(tmp_path / "all.csv"))
    assert len(all_layers["plotted_xy_series"]) == 2
    assert settings == snapshot
    assert source.read_bytes() == before
    session.discard()


def test_export_success_records_folder_but_cancel_and_failure_do_not(app, tmp_path, monkeypatch):
    from tests.test_studio_startup import _source

    source = tmp_path / "export.rdf.h5"
    _source(source, "rdf")
    preferences = store(tmp_path)
    preferences.save(replace(Preferences(), figure_format="svg", export_folder_mode="last"))
    window = StudioWindow(preferences=preferences)
    window.show_restored()
    window.open_paths([source])
    panel = next(iter(window.results))
    wait_for(app, lambda: ready(panel))
    destination = tmp_path / "exports"
    destination.mkdir()
    output = destination / "chosen.svg"

    def choose(dialog):
        assert dialog.defaultSuffix() == "svg"
        dialog.selectFile(str(output))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QFileDialog, "exec", choose)
    panel._handle_save_figure()
    wait_for(app, output.is_file)
    assert "<svg" in output.read_text(encoding="utf-8")
    assert preferences.export_directory((str(source),)) == (str(destination), None)
    before = source.read_bytes()
    monkeypatch.setattr(QFileDialog, "exec", lambda dialog: QDialog.DialogCode.Rejected)
    panel._handle_save_figure()
    app.processEvents()
    assert source.read_bytes() == before
    output = tmp_path / "bad.unsupported"
    monkeypatch.setattr(QFileDialog, "exec", choose)
    errors = []
    monkeypatch.setattr(panel, "_report_error", lambda title, error: errors.append(error))
    panel._handle_save_figure()
    wait_for(app, lambda: bool(errors))
    assert not output.exists()
    assert preferences.export_directory((str(source),)) == (str(destination), None)


@pytest.mark.parametrize("size", [(800, 600), (1200, 800)])
def test_loading_result_preserves_window_size_and_scrolls_when_needed(app, tmp_path, size):
    from tests.test_studio_startup import _source

    source = tmp_path / "size.rdf.h5"
    _source(source, "rdf")
    window = StudioWindow(preferences=store(tmp_path))
    window.showNormal()
    window.resize(*size)
    app.processEvents()
    before = window.geometry()
    window.open_paths([source])
    panel = next(iter(window.results))
    wait_for(app, lambda: ready(panel))
    app.processEvents()
    assert window.geometry() == before
    if size[0] == 800:
        assert window.result_area.horizontalScrollBar().maximum() > 0
    else:
        assert window.result_area.horizontalScrollBar().maximum() == 0
