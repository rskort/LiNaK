"""Trajectory and computed-result documents share Studio safely."""

from time import perf_counter, sleep

import pytest
from PySide6.QtTest import QTest

from linak.gui.application import StudioWindow
from linak.gui.sessions import OpenRequest, prepare_document_session
from linak.gui.trajectory_view import TrajectoryPanel
from tests.test_studio_application import app as app, store, wait_for
from tests.test_trajectory_inspection import trajectory_file


def trajectory_panel(window):
    return next((panel for panel in window.results if isinstance(panel, TrajectoryPanel)), None)


def test_mixed_documents_navigation_and_read_only_playback(app, tmp_path):
    from tests.test_studio_startup import _source

    source = trajectory_file(tmp_path / "input.traj.h5")
    result = tmp_path / "result.rdf.h5"
    _source(result, "rdf")
    before = source.read_bytes()
    window = StudioWindow(preferences=store(tmp_path))
    window.showNormal()
    window.resize(800, 600)
    app.processEvents()
    geometry = window.geometry()
    window.open_paths([source, result])
    wait_for(app, lambda: trajectory_panel(window) is not None)
    panel = trajectory_panel(window)
    window.tabs.setCurrentWidget(panel)
    wait_for(app, lambda: panel.frame is not None)
    assert window.geometry() == geometry
    assert not window.save_action.isEnabled() and not window.detach_action.isEnabled()
    assert window.open_action.icon().isNull() and window.save_action.icon().isNull()
    assert window.open_action.shortcut().toString() == "Ctrl+O"
    assert len(window.results) == 2
    window.open_paths([source])
    assert len(window.results) == 2
    panel.seek(5)
    wait_for(app, lambda: panel.frame.index == 5)
    assert "19.5" in panel.frame_details.text()
    panel.wrap.setChecked(True)
    wait_for(app, lambda: "Wrapped display" in panel.status.text())
    assert panel.rendered_atoms == 7
    panel.seek(0)
    wait_for(app, lambda: panel.frame.index == 0)
    panel.play.setChecked(True)
    wait_for(app, lambda: panel.frame.index >= 1)
    other = next(p for p in window.results if p is not panel)
    window.tabs.setCurrentWidget(other)
    assert not panel.play.isChecked()
    assert window.close_panel(panel)
    assert source.read_bytes() == before


def test_seeking_and_camera_rendering_keep_events_responsive(app, tmp_path):
    window = StudioWindow(preferences=store(tmp_path))
    window.show_restored()
    source = trajectory_file(tmp_path / "large.traj.h5", frames=2, atoms=21001)
    window.open_paths([source])
    wait_for(app, lambda: trajectory_panel(window) is not None)
    panel = trajectory_panel(window)
    ticks = 0
    deadline = perf_counter() + 25
    while panel.frame is None and panel.error is None and perf_counter() < deadline:
        app.processEvents()
        ticks += 1
        # Release Python's GIL so the all-atom renderer can make progress.
        sleep(0.005)
    assert panel.error is None, panel.error
    assert panel.frame is not None and panel.rendered_atoms == 21001 and ticks > 1, (
        panel.status.text()
    )
    for i in range(20):
        panel.seek(i % 2)
    wait_for(app, lambda: panel.frame.index == 1 and panel.status.text().startswith("Frame 2"))
    assert panel.rendered_atoms == 21001
    panel.fit()
    assert window.close_panel(panel)


def test_trajectory_plot_requests_remain_result_only(tmp_path):
    source = trajectory_file(tmp_path / "input.traj.h5")
    with pytest.raises(ValueError):
        prepare_document_session(OpenRequest((str(source),), {"gui": True}), {})


def test_closing_loading_document_cancels_safely(app, tmp_path):
    source = trajectory_file(tmp_path / "input.traj.h5")
    window = StudioWindow(preferences=store(tmp_path))
    window.show_restored()
    window.open_paths([source])
    panel = next(iter(window.results))
    assert window.close_panel(panel)
    for _ in range(10):
        app.processEvents()
        QTest.qWait(10)
    assert not window.results
