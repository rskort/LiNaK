"""Read-only, bounded-memory trajectory inspection for viewers and future tools."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from ..cell_geometry import cell_matrix

FORMAT = "linak-trajectory-hdf5"


def _plain(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _frozen(value, dtype):
    array = np.array(value, dtype=dtype, copy=True)
    array.flags.writeable = False
    return array


@dataclass(frozen=True)
class TrajectoryHeader:
    path: Path
    frames: int
    max_atoms: int
    variable_atoms: bool
    file_bytes: int
    metadata: dict[str, Any]
    origin_stored: bool = False
    pbc_stored: bool = False
    fixed_mask_stored: bool = False


@dataclass(frozen=True)
class TrajectoryFrame:
    index: int
    positions: np.ndarray
    numbers: np.ndarray
    cell: np.ndarray
    origin: np.ndarray
    pbc: np.ndarray
    info: dict[str, Any]
    fixed_count: int
    cell_source: str

    @property
    def nbytes(self):
        return sum(
            a.nbytes for a in (self.positions, self.numbers, self.cell, self.origin, self.pbc)
        )


class TrajectorySource:
    """Own an original path, not an open HDF5 handle or a computational cache."""

    def __init__(self, path):
        self.path = Path(path).expanduser().absolute()
        self._stamp = self._revision()
        self._cache: OrderedDict[int, TrajectoryFrame] = OrderedDict()
        self._cache_bytes = 0
        with h5py.File(self.path, "r") as handle:
            if (
                _plain(handle.attrs.get("linak_format")) != FORMAT
                or _plain(handle.attrs.get("kind")) != "trajectory"
            ):
                raise ValueError("This is not a LiNaK trajectory HDF5 file.")
            if int(handle.attrs.get("linak_trajectory_version", -1)) != 1:
                raise ValueError("Unsupported trajectory HDF5 version.")
            positions = handle.get("positions")
            if (
                not isinstance(positions, h5py.Dataset)
                or positions.ndim != 3
                or positions.shape[2] != 3
            ):
                raise ValueError("Trajectory positions must have shape (frames, atoms, 3).")
            frames, atoms, _ = positions.shape
            if int(handle.attrs.get("frame_count", frames)) != frames:
                raise ValueError("Trajectory frame count does not match its positions.")
            numbers = handle.get("atomic_numbers")
            if not isinstance(numbers, h5py.Dataset) or numbers.shape not in {
                (atoms,),
                (frames, atoms),
            }:
                raise ValueError("Trajectory atomic numbers do not match its positions.")
            if numbers.dtype.kind not in "iu":
                raise ValueError("Trajectory atomic numbers must be integers.")
            variable = numbers.ndim == 2
            if variable and (
                "atom_counts" not in handle or handle["atom_counts"].shape != (frames,)
            ):
                raise ValueError("Variable trajectories require one atom count per frame.")
            for name, shape in (
                ("cell", (frames, 3, 3)),
                ("pbc", (frames, 3)),
                ("cell_origin_angstrom", (frames, 3)),
            ):
                if name in handle and handle[name].shape != shape:
                    raise ValueError(f"Trajectory {name} does not match its frames.")
            metadata = {str(k): _plain(v) for k, v in handle.attrs.items()}
            group = handle.get("metadata")
            if isinstance(group, h5py.Group):
                metadata.update({str(k): _plain(v) for k, v in group.attrs.items()})
                for name in ("cell_matrix_angstrom", "cell_angstrom", "cell_angles_deg"):
                    if name in group:
                        metadata[name] = _plain(group[name][()])
                if "fixed_atom_indices" in group:
                    metadata["fixed_atom_count"] = int(group["fixed_atom_indices"].size)
                cache = group.get("surface_cache")
                if isinstance(cache, h5py.Group):
                    metadata["surface_cache"] = {str(k): _plain(v) for k, v in cache.attrs.items()}
            topology = handle.get("molecular_topology/oh")
            metadata["topology_cache_profiles"] = (
                list(topology.keys()) if isinstance(topology, h5py.Group) else []
            )
            self.header = TrajectoryHeader(
                self.path,
                frames,
                atoms,
                variable,
                self._stamp[0],
                metadata,
                "cell_origin_angstrom" in handle,
                "pbc" in handle,
                "fixed_atom_mask" in handle,
            )
        self._check_revision()

    def _revision(self):
        stat = self.path.stat()
        return stat.st_size, stat.st_mtime_ns

    def _check_revision(self):
        if self._revision() != self._stamp:
            self.close()
            raise OSError("The trajectory changed on disk. Close and reopen this tab.")

    def read_frame(self, index: int) -> TrajectoryFrame:
        self._check_revision()
        if not 0 <= index < self.header.frames:
            raise IndexError("Trajectory frame is out of range.")
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        with h5py.File(self.path, "r") as handle:
            count = (
                int(handle["atom_counts"][index])
                if self.header.variable_atoms
                else self.header.max_atoms
            )
            if not 0 <= count <= self.header.max_atoms:
                raise ValueError("Invalid stored atom count.")
            numbers = handle["atomic_numbers"]
            numbers = numbers[index, :count] if numbers.ndim == 2 else numbers[:count]
            if np.any((numbers < 1) | (numbers > 118)):
                raise ValueError("Trajectory contains invalid atomic numbers.")
            positions = np.asarray(handle["positions"][index, :count], dtype=float)
            if not np.all(np.isfinite(positions)):
                raise ValueError("This frame contains non-finite atom coordinates.")
            cell = (
                np.asarray(handle["cell"][index], dtype=float)
                if "cell" in handle
                else np.zeros((3, 3))
            )
            cell_source = "Stored frame"
            if not usable_cell(cell):
                context = self.header.metadata.get(
                    "cell_matrix_angstrom", self.header.metadata.get("cell_angstrom")
                )
                if context is not None:
                    cell = np.asarray(context, dtype=float)
                    if cell.shape == (3,):
                        cell = cell_matrix(cell, self.header.metadata.get("cell_angles_deg"))
                    cell_source = "Stored context metadata"
            origin = (
                handle["cell_origin_angstrom"][index]
                if "cell_origin_angstrom" in handle
                else np.zeros(3)
            )
            if not np.all(np.isfinite(origin)):
                raise ValueError("This frame contains a non-finite cell origin.")
            pbc = handle["pbc"][index] if "pbc" in handle else np.zeros(3, dtype=bool)
            group = handle.get("frame_info")
            info = (
                {str(k): _plain(v[index]) for k, v in group.items()}
                if isinstance(group, h5py.Group)
                else {}
            )
            fixed = (
                int(np.count_nonzero(handle["fixed_atom_mask"][index, :count]))
                if "fixed_atom_mask" in handle
                else int(self.header.metadata.get("fixed_atom_count", 0))
            )
            frame = TrajectoryFrame(
                index,
                _frozen(positions, float),
                _frozen(numbers, np.int64),
                _frozen(cell, float),
                _frozen(origin, float),
                _frozen(pbc, bool),
                info,
                fixed,
                cell_source,
            )
        self._check_revision()
        self._cache[index] = frame
        self._cache_bytes += frame.nbytes
        while len(self._cache) > 1 and (len(self._cache) > 3 or self._cache_bytes > 64 * 1024**2):
            _, removed = self._cache.popitem(last=False)
            self._cache_bytes -= removed.nbytes
        return frame

    def close(self):
        self._cache.clear()
        self._cache_bytes = 0

    def discard(self):
        self.close()


def usable_cell(cell):
    return (
        np.shape(cell) == (3, 3)
        and np.all(np.isfinite(cell))
        and abs(float(np.linalg.det(cell))) > 1e-12
    )
