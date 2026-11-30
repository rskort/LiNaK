"""Desktop lifecycle, preferences, and independent computed-result tabs."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from time import perf_counter, sleep
from uuid import uuid4

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QFileDialog

from linak.gui.application import StudioWindow
from linak.gui.preferences import Preferences, PreferencesDialog, PreferencesStore
from linak.gui.sessions import OpenRequest, prepare_result_session
from linak.gui.single_instance import StudioInstance
from linak.plot.render_coordinator import RenderCoordinator


@pytest.fixture
def app():
    application = QApplication.instance() or QApplication([])
    yield application
    for window in list(application.topLevelWidgets()):
        if isinstance(window, StudioWindow):
            for panel in list(window.results):
                window._remove_panel(panel)
            window.close()
            window.deleteLater()
    application.processEvents()


def wait_for(app, condition, timeout=25):
    deadline = perf_counter() + timeout
    while perf_counter() < deadline:
        app.processEvents()
        if condition():
            return
        sleep(0.005)
    raise AssertionError("Studio did not reach the expected state before the deadline")


def store(tmp_path):
    return PreferencesStore(QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat))


def ready(panel):
    assert not panel._startup_failed, panel._startup_label.text()
    if panel._session_ready:
        assert panel._preview_error is None
    return panel._session_ready and panel._preview_canvas is not None


def test_preferences_are_validated_extensible_and_separate_from_results(app, tmp_path):
    preferences = store(tmp_path)
    preferences.save(replace(Preferences(), figure_width=9.5, recent_limit=2))
    assert preferences.load().figure_width == 9.5
    preferences.settings.setValue("preferences/export_dpi", "nan")
    preferences.settings.setValue("preferences/font_size", -3)
    assert preferences.load().export_dpi == Preferences().export_dpi
    assert preferences.load().font_size == Preferences().font_size
    dialog = PreferencesDialog(preferences.load())
    dialog.editors["figure_width"].setValue(13)
    dialog.reject()
    assert preferences.load().figure_width == 9.5
    dialog.editors["recent_limit"].setValue(17)
    dialog.categories.setCurrentRow(dialog.sections.index("Plot Defaults"))
    dialog.restore_defaults()
    assert dialog.preferences() == replace(Preferences(), recent_limit=17)


def test_recent_paths_are_deduplicated_limited_and_not_relocated(app, tmp_path):
    preferences = store(tmp_path)
    preferences.save(replace(Preferences(), recent_limit=2))
    first, second, third = [tmp_path / name for name in ("first.h5", "second.h5", "third.h5")]
    for path in (first, second, first, third):
        preferences.add_recent(path)
    assert preferences.recents() == [str(third), str(first)]
    window = StudioWindow(preferences=preferences)
    window.show_restored()
    relocated = tmp_path / "somewhere-else" / first.name
    relocated.parent.mkdir()
    relocated.write_text("This must not be discovered or opened.")
    window.open_paths([first])
    assert not window.results
    assert "File not found:" in window.warning_label.text()
    assert str(first) in window.warning_label.text()
    assert preferences.recents() == [str(third), str(first)]
    preferences.remove_recent(str(first))
    assert preferences.recents() == [str(third)]
    preferences.clear_recents()
    assert preferences.recents() == []


@pytest.mark.parametrize(
    "analysis",
    ["density", "position", "rdf", "coordination", "potential", "orientation", "temperature"],
)
def test_opens_every_computed_result_without_modifying_it(app, tmp_path, analysis):
    from tests.test_studio_startup import _source

    source = tmp_path / f"result.{analysis}.h5"
    _source(source, analysis)
    before = source.read_bytes()
    window = StudioWindow(preferences=store(tmp_path))
    window.show_restored()
    window.open_paths([source])
    panel = next(iter(window.results))
    wait_for(app, lambda: ready(panel))
    assert panel._analysis_name == analysis
    assert window.preferences.recents() == [str(source)]
    assert source.read_bytes() == before
    assert not list(tmp_path.glob("*project*"))
    window.open_paths([source])
    assert len(window.results) == 1
    assert window.current_panel() is panel


def test_mixed_tabs_preserve_edits_and_close_independently(app, tmp_path, monkeypatch):
    from tests.test_studio_startup import _source

    paths = [tmp_path / "a.density.h5", tmp_path / "b.position.h5"]
    for path, analysis in zip(paths, ("density", "position")):
        _source(path, analysis)
    window = StudioWindow(preferences=store(tmp_path))
    window.show_restored()
    window.open_paths(paths)
    first, second = list(window.results)
    wait_for(app, lambda: ready(first) and ready(second))
    window.tabs.setCurrentWidget(first)
    first._set_synced_field_mode("title", "manual")
    first.title_text.setText("Retained density title")
    app.processEvents()
    window.tabs.setCurrentWidget(second)
    second._set_synced_field_mode("title", "manual")
    second.title_text.setText("Different position title")
    window.tabs.setCurrentWidget(first)
    assert first.title_text.text() == "Retained density title"
    assert second.title_text.text() == "Different position title"
    assert "*" in window.tabs.tabText(window.tabs.indexOf(first))
    monkeypatch.setattr(first, "confirm_close", lambda: False)
    assert not window.close_panel(first)
    assert len(window.results) == 2
    monkeypatch.setattr(first, "confirm_close", lambda: True)
    assert window.close_panel(first)
    assert first._closing
    assert second in window.results and not second._closing
    monkeypatch.setattr(second, "confirm_close", lambda: True)
    window.close_panel(second)
    assert window.current_panel() is None
    assert window.tabs.count() == 0
    assert window.pages.currentWidget() is window.home
    assert window.isVisible()


def test_quit_cancellation_does_not_dispose_other_tabs(app, monkeypatch):
    window = StudioWindow()
    window.show_restored()
    parameters = dict(
        title="Test",
        initial_settings={},
        on_preview=lambda settings: {},
        on_save=lambda *args: "saved",
    )
    first, second = window.add_panel(parameters), window.add_panel(parameters)
    monkeypatch.setattr(first, "confirm_close", lambda: True)
    monkeypatch.setattr(second, "confirm_close", lambda: False)
    assert not window.close()
    assert first in window.results and second in window.results
    assert not first._closing and not second._closing
    monkeypatch.setattr(second, "confirm_close", lambda: True)
    assert window.close()
    assert not window.results


def test_picker_opens_each_selected_file_in_a_tab(app, tmp_path, monkeypatch):
    paths = [str(tmp_path / "one.h5"), str(tmp_path / "two.h5")]
    for path in paths:
        Path(path).touch()
    window = StudioWindow(preferences=store(tmp_path))
    opened = []
    monkeypatch.setattr(window, "open_paths", lambda values: opened.extend(values))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: (paths, ""))
    window.choose_files()
    assert opened == paths
    assert window.preferences.last_directory == str(tmp_path)


def test_preferences_do_not_override_saved_density_mapping_or_style(app, tmp_path):
    from linak.plot.mappings.density_mapping import density_plot_options_to_view_mapping
    from linak.plot.plot_settings import write_plot_profile
    from linak.plot.profile_persistence import (
        build_plot_profile_payload,
        serialize_plot_view_mapping,
    )

    source = tmp_path / "saved.density.h5"
    from tests.test_cli import _write_density_collection_hdf5

    _write_density_collection_hdf5(source, species="O")
    write_plot_profile(
        source,
        "plot:density",
        build_plot_profile_payload(
            "plot:density",
            {
                "view_mapping": serialize_plot_view_mapping(
                    density_plot_options_to_view_mapping(x_mode="y")
                ),
                "figsize": [9, 5],
                "dpi": 250,
                "font_size": 13,
            },
        ),
    )
    preferences = store(tmp_path)
    preferences.save(
        replace(Preferences(), figure_width=14, figure_height=8, export_dpi=400, font_size=18)
    )
    before = source.read_bytes()
    window = StudioWindow(preferences=preferences)
    window.show_restored()
    window.open_paths([source])
    panel = next(iter(window.results))
    wait_for(app, lambda: ready(panel))
    assert panel._selected_density_x_mode() == "y"
    assert float(panel.fig_width.text()) == 9
    assert float(panel.fig_height.text()) == 5
    assert int(panel.dpi.text()) == 250
    assert int(panel.base_font_size.text()) == 13
    assert panel._collect_settings()["plot_data_enabled_only"] is True
    assert source.read_bytes() == before


def test_new_result_uses_user_defaults_but_saves_only_on_request(app, tmp_path):
    from tests.test_studio_startup import _source

    source = tmp_path / "new.density.h5"
    _source(source, "density")
    before = source.read_bytes()
    preferences = store(tmp_path)
    preferences.save(replace(Preferences(), figure_width=10, export_dpi=300))
    window = StudioWindow(preferences=preferences)
    window.show_restored()
    window.open_paths([source])
    panel = next(iter(window.results))
    wait_for(app, lambda: ready(panel))
    assert panel._selected_density_x_mode() == "distance"
    assert float(panel.fig_width.text()) == 10
    assert int(panel.dpi.text()) == 300
    assert source.read_bytes() == before
    panel._set_synced_field_mode("title", "manual")
    panel.title_text.setText("Saved from Studio")
    window.save_current()
    assert source.read_bytes() != before
    assert not panel._save_button.isEnabled()


def test_non_result_hdf5_is_rejected_without_generic_fallback(tmp_path):
    import h5py

    path = tmp_path / "not-a-result.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("arbitrary", data=[1, 2])
    with pytest.raises(ValueError, match="not a supported computed LiNaK result"):
        prepare_result_session(OpenRequest.from_paths([path]), {})


def test_renderer_jobs_are_serialized_and_cancellable():
    from linak.cancellation import ComputationCancelled

    coordinator = RenderCoordinator()
    entered, release = threading.Event(), threading.Event()

    def hold():
        entered.set()
        release.wait(5)

    thread = threading.Thread(target=lambda: coordinator.run(hold))
    thread.start()
    assert entered.wait(3)
    with pytest.raises(ComputationCancelled):
        coordinator.run(lambda: None, cancelled=lambda: True)
    release.set()
    thread.join(3)
    assert not thread.is_alive()


def test_session_diagnostics_do_not_leak_between_tabs(caplog):
    from linak.plot.session_log import SessionLog
    import logging

    caplog.set_level(logging.WARNING, logger="linak")
    first, second = SessionLog(scoped=True), SessionLog(scoped=True)
    first.start()
    second.start()
    try:
        with first.scope():
            logging.getLogger("linak").warning("First tab only")
        assert [entry.message for entry in first.snapshot()] == ["First tab only"]
        assert second.snapshot() == []
    finally:
        first.close()
        second.close()


def test_running_instance_receives_files_and_activation(app, tmp_path):
    name = "linak-ipc-test-" + uuid4().hex
    primary = StudioInstance(name=name)
    assert primary.acquire_or_forward([])
    received: list[list[OpenRequest]] = []
    primary.received.connect(received.append)
    path = str(tmp_path / "file with spaces.density.h5")
    code = (
        "from PySide6.QtCore import QCoreApplication; "
        "from linak.gui.single_instance import StudioInstance; "
        "from linak.gui.sessions import OpenRequest; "
        "import sys; app=QCoreApplication([]); "
        "instance=StudioInstance(name=sys.argv[1]); "
        "assert not instance.acquire_or_forward([OpenRequest.from_paths([sys.argv[2]])])"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code, name, path], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    try:
        wait_for(app, lambda: child.poll() is not None, timeout=15)
        stdout, stderr = child.communicate(timeout=3)
        assert child.returncode == 0, (stdout + stderr).decode()
        assert len(received) == 1 and received[0][0].paths == (path,)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        primary.close()


def test_open_requests_are_roundtrippable_and_do_not_accept_commands(tmp_path):
    request = OpenRequest.from_paths([tmp_path / "a.position.h5"])
    assert OpenRequest.from_payload(json.loads(json.dumps(request.payload()))) == request
    with pytest.raises(ValueError):
        OpenRequest.from_payload({"paths": ["compute density"], "options": {}})


def test_project_api_and_command_are_removed():
    from importlib.util import find_spec
    from linak.cli import build_parser

    assert "project" not in build_parser().format_help()
    with pytest.raises(SystemExit):
        build_parser().parse_args(["project", "folder"])
    for name in ("model", "workspace", "actions", "tasks", "detection", "settings"):
        assert find_spec(f"linak.gui.{name}") is None


def test_detached_preview_is_a_window_and_closes_with_its_tab(app, tmp_path):
    from tests.test_studio_startup import _source

    path = tmp_path / "preview.rdf.h5"
    _source(path, "rdf")
    before = path.read_bytes()
    window = StudioWindow(preferences=store(tmp_path))
    window.show_restored()
    window.open_paths([path])
    panel = next(iter(window.results))
    wait_for(app, lambda: ready(panel))
    geometry = window.geometry()
    figure = panel._preview_figure
    window.toggle_detach()
    detached = panel._detached_preview_window
    assert detached.isWindow() and detached.isVisible()
    assert panel._preview_figure is figure
    assert window.geometry() == geometry
    assert window.detach_action.text() == "Dock Preview"
    window.close_panel(panel)
    assert not detached.isVisible()
    assert path.read_bytes() == before


def test_closing_tab_discards_results_waiting_for_another_tabs_renderer(app, monkeypatch):
    from matplotlib import pyplot as plt

    window = StudioWindow()
    window.show_restored()
    panel = window.add_panel(
        dict(
            title="Pending result",
            initial_settings={},
            on_preview=lambda settings: {},
            on_save=lambda *args: "saved",
        )
    )
    panel._preview_worker_stop.set()
    panel._preview_worker_queue.put(None)
    panel._preview_worker_thread.join(3)
    panel._preview_timer.stop()
    panel._active_preview_generation = 123
    panel._active_preview_revisions = panel._requested_state.revisions[:3]
    figure = plt.figure()
    entered, release = threading.Event(), threading.Event()

    def hold():
        entered.set()
        release.wait(5)

    worker = threading.Thread(target=lambda: window.render_coordinator.run(hold))
    worker.start()
    try:
        assert entered.wait(3)
        panel._handle_preview_worker_finished(123, {"figure": figure})
        assert 123 in panel._completed_preview_payloads
        monkeypatch.setattr(panel, "confirm_close", lambda: True)
        assert window.close_panel(panel)
        assert not plt.fignum_exists(figure.number)
        assert not panel._completed_preview_payloads
    finally:
        release.set()
        worker.join(3)
