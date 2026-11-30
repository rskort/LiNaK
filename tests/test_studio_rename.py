"""File renaming must retarget sessions as well as tab labels."""

from pathlib import Path

import pytest
from PySide6.QtWidgets import QInputDialog

from linak.gui.application import StudioWindow
from tests.test_studio_application import app as studio_app, ready, store, wait_for
from tests.test_studio_startup import _source
from tests.test_trajectory_inspection import trajectory_file

app = studio_app


@pytest.mark.parametrize(
    "kind,filename,base,ending",
    [
        ("rdf", "old.rdf.h5", "old", ".rdf.h5"),
        ("trajectory", "old.traj.h5", "old", ".traj.h5"),
        ("rdf", "old.position.h5", "old", ".position.h5"),
        ("rdf", "old.density.h5", "old", ".density.h5"),
        ("trajectory", "old.v2.TRAJ.HDF5", "old.v2", ".TRAJ.HDF5"),
        ("trajectory", "old.h5", "old", ".h5"),
    ],
)
def test_rename_reopens_at_new_path_and_preserves_file(
    app, tmp_path, monkeypatch, kind, filename, base, ending
):
    source = tmp_path / filename
    if kind == "trajectory":
        trajectory_file(source)
    else:
        _source(source, kind)
    before = source.read_bytes()
    window = StudioWindow(preferences=store(tmp_path))
    window.show_restored()
    assert not window.rename_action.isEnabled()
    window.open_paths([source])
    wait_for(app, lambda: all(tab.document.ready for tab in window.results.values()))
    if kind == "rdf":
        wait_for(app, lambda: ready(window.current_panel()))

    def rename_dialog(*args, **kwargs):
        assert kwargs["text"] == base
        assert ending in args[2]
        return "renamed", True

    monkeypatch.setattr(QInputDialog, "getText", rename_dialog)
    assert window.rename_action.isEnabled()
    window.rename_action.trigger()
    target = tmp_path / ("renamed" + ending)
    wait_for(app, lambda: all(tab.document.ready for tab in window.results.values()))
    assert not source.exists()
    assert target.read_bytes() == before
    assert window.results[window.current_panel()].paths == (str(target),)
    assert window.preferences.recents() == [str(target)]
    assert target.name in window.tabs.tabText(0)
    window.open_paths([target])
    assert len(window.results) == 1
    if kind == "rdf":
        wait_for(app, lambda: ready(window.current_panel()))
        window.save_current()
        assert target.is_file() and not source.exists()


@pytest.mark.parametrize(
    "name,accepted",
    [("taken", True), ("../escape", True), ("", True), ("bad?name", True), ("cancel", False)],
)
def test_rename_rejects_collision_invalid_name_and_cancel(
    app, tmp_path, monkeypatch, name, accepted
):
    source = trajectory_file(tmp_path / "old.traj.h5")
    target = tmp_path / "taken.traj.h5"
    target.write_bytes(b"unrelated")
    window = StudioWindow(preferences=store(tmp_path))
    window.show_restored()
    window.open_paths([source])
    wait_for(app, lambda: all(tab.document.ready for tab in window.results.values()))
    panel = window.current_panel()
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: (name, accepted))
    window.rename_current()
    assert window.current_panel() is panel
    assert source.is_file() and target.read_bytes() == b"unrelated"


def test_rename_failure_reopens_original(app, tmp_path, monkeypatch):
    source = trajectory_file(tmp_path / "old.traj.h5")
    window = StudioWindow(preferences=store(tmp_path))
    window.show_restored()
    window.open_paths([source])
    wait_for(app, lambda: all(tab.document.ready for tab in window.results.values()))
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("new", True))

    def fail(*args):
        raise PermissionError("File is locked")

    monkeypatch.setattr(Path, "rename", fail)
    window.rename_current()
    wait_for(app, lambda: all(tab.document.ready for tab in window.results.values()))
    assert window.results[window.current_panel()].paths == (str(source),)
    assert "locked" in window.warning_label.text()


def test_rename_respects_unsaved_changes_cancellation_and_combined_tabs(app, tmp_path, monkeypatch):
    source = trajectory_file(tmp_path / "old.traj.h5")
    window = StudioWindow(preferences=store(tmp_path))
    window.show_restored()
    window.open_paths([source])
    wait_for(app, lambda: all(tab.document.ready for tab in window.results.values()))
    panel = window.current_panel()
    tab = window.results[panel]
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("new", True))
    monkeypatch.setattr(tab.document, "confirm_close", lambda: False)
    window.rename_current()
    assert window.current_panel() is panel and source.is_file()
    tab.paths = (str(source), str(source))
    window._update_actions()
    assert not window.rename_action.isEnabled()
    window.rename_current()
    assert window.current_panel() is panel and not (tmp_path / "new.traj.h5").exists()
