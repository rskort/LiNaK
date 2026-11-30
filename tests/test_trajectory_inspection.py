"""Read-only trajectory inspection and complete-frame rendering."""

from dataclasses import replace
import hashlib

import h5py
import numpy as np
import pytest

from linak.trajectory.inspection import TrajectorySource
from linak.gui.trajectory_renderer import Camera, render_frame
from linak.cancellation import ComputationCancelled


def trajectory_file(path, frames=6, atoms=7, variable=False):
    with h5py.File(path, "w") as h:
        h.attrs.update(
            linak_format="linak-trajectory-hdf5",
            kind="trajectory",
            linak_trajectory_version=1,
            frame_count=frames,
            topology_mode="variable" if variable else "fixed",
        )
        positions = np.arange(frames * atoms * 3, dtype=float).reshape(frames, atoms, 3) / 10
        h.create_dataset("positions", data=positions)
        h.create_dataset(
            "atomic_numbers", data=np.full((frames, atoms) if variable else (atoms,), 8)
        )
        if variable:
            h.create_dataset("atom_counts", data=np.arange(frames) % (atoms + 1))
        h.create_dataset(
            "cell", data=np.tile([[10.0, 0, 0], [2.0, 9.0, 0], [0, 0, 12.0]], (frames, 1, 1))
        )
        h.create_dataset("pbc", data=np.tile([True, False, True], (frames, 1)))
        h.create_dataset("cell_origin_angstrom", data=np.tile([1.0, 2.0, 3.0], (frames, 1)))
        info = h.create_group("frame_info")
        info.create_dataset("time_fs", data=np.arange(frames) * 2.5 + 7)
        metadata = h.create_group("metadata")
        metadata.attrs["frame_timestep_fs"] = 2.5
        metadata.attrs["coordinate_basis"] = "stored"
    return path


def test_header_and_random_frames_read_only_requested_positions(tmp_path, monkeypatch):
    path = trajectory_file(tmp_path / "arbitrary-name.h5")
    before = path.read_bytes()
    reads = []
    getitem = h5py.Dataset.__getitem__

    def tracked(dataset, key):
        if dataset.name == "/positions":
            reads.append(key[0])
        return getitem(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", tracked)
    source = TrajectorySource(path)
    assert reads == [] and source.header.frames == 6
    first = source.read_frame(0)
    last = source.read_frame(5)
    assert source.read_frame(0) is first
    assert reads == [0, 5]
    assert last.info["time_fs"] == 19.5
    np.testing.assert_array_equal(last.pbc, [True, False, True])
    assert not first.positions.flags.writeable
    for i in range(6):
        source.read_frame(i)
    assert len(source._cache) <= 3
    source.close()
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.lock"))


def test_variable_and_empty_frames_do_not_display_padding(tmp_path):
    source = TrajectorySource(trajectory_file(tmp_path / "variable.h5", variable=True))
    assert source.read_frame(0).positions.shape == (0, 3)
    assert len(source.read_frame(3).numbers) == 3
    empty = TrajectorySource(trajectory_file(tmp_path / "empty.h5", frames=0))
    assert empty.header.frames == 0
    with pytest.raises(IndexError):
        empty.read_frame(0)


def test_missing_cells_and_metadata_do_not_prevent_reading(tmp_path):
    path = trajectory_file(tmp_path / "missing.h5", frames=1)
    with h5py.File(path, "r+") as h:
        for name in ("metadata", "cell", "pbc", "cell_origin_angstrom"):
            del h[name]
    source = TrajectorySource(path)
    frame = source.read_frame(0)
    assert not frame.pbc.any()
    image, _, count = render_frame(frame, Camera(), (300, 200))
    assert not image.isNull() and count == 7


def test_bad_schema_and_changed_source_report_errors(tmp_path):
    path = trajectory_file(tmp_path / "bad.h5")
    with h5py.File(path, "r+") as h:
        h.attrs["linak_trajectory_version"] = 99
    with pytest.raises(ValueError, match="version"):
        TrajectorySource(path)
    path = trajectory_file(tmp_path / "changed.h5")
    source = TrajectorySource(path)
    with h5py.File(path, "r+") as h:
        h.attrs["modified"] = "changed"
    with pytest.raises(OSError, match="changed"):
        source.read_frame(0)


def test_changing_cells_and_context_angles_keep_stored_geometry(tmp_path):
    path = trajectory_file(tmp_path / "geometry.h5", frames=2)
    with h5py.File(path, "r+") as h:
        h["cell"][1] = np.diag([11.0, 12.0, 13.0])
        h["cell_origin_angstrom"][1] = [4.0, 5.0, 6.0]
        h["pbc"][1] = [False, True, False]
    source = TrajectorySource(path)
    frame = source.read_frame(1)
    np.testing.assert_array_equal(frame.cell, np.diag([11.0, 12.0, 13.0]))
    np.testing.assert_array_equal(frame.origin, [4.0, 5.0, 6.0])
    np.testing.assert_array_equal(frame.pbc, [False, True, False])
    with h5py.File(path, "r+") as h:
        h["cell"][0] = 0
        h["metadata"].create_dataset("cell_angstrom", data=[10.0, 10.0, 20.0])
        h["metadata"].create_dataset("cell_angles_deg", data=[90.0, 90.0, 60.0])
    frame = TrajectorySource(path).read_frame(0)
    assert frame.cell_source == "Stored context metadata"
    assert frame.cell[1, 0] == pytest.approx(5)
    assert frame.cell[1, 1] == pytest.approx(np.sqrt(75))


def test_all_atoms_render_and_wrapping_does_not_change_coordinates(tmp_path, monkeypatch):
    from PySide6.QtGui import QPainter

    painted = []
    draw = QPainter.drawEllipse

    def tracked(painter, *args):
        painted.append(1)
        return draw(painter, *args)

    monkeypatch.setattr(QPainter, "drawEllipse", tracked)
    path = trajectory_file(tmp_path / "large.h5", frames=1, atoms=21001)
    before = hashlib.sha256(path.read_bytes()).digest()
    source = TrajectorySource(path)
    frame = source.read_frame(0)
    positions = frame.positions.copy()
    image, _, count = render_frame(frame, Camera(), (400, 300), wrap=True)
    assert count == 21001 and not image.isNull()
    assert len(painted) == 21001
    np.testing.assert_array_equal(frame.positions, positions)
    assert hashlib.sha256(path.read_bytes()).digest() == before
    with pytest.raises(ComputationCancelled):
        render_frame(frame, Camera(), (400, 300), cancelled=lambda: True)
    image, _, count = render_frame(
        replace(frame, positions=frame.positions[:0], numbers=frame.numbers[:0]),
        Camera(),
        (100, 100),
    )
    assert count == 0 and not image.isNull()
