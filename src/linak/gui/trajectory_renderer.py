"""All-atom orthographic rendering using only the existing NumPy and Qt GUI."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from ase.data.colors import jmol_colors
from ase.data import covalent_radii

from ..cancellation import ComputationCancelled
from ..cell_geometry import wrap_points
from ..trajectory.inspection import usable_cell


@dataclass(frozen=True)
class Camera:
    yaw: float = -35
    pitch: float = 25
    zoom: float = 1
    pan: tuple[float, float] = (0, 0)


def rotation(camera):
    yaw, pitch = np.radians([camera.yaw, camera.pitch])
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.array([[cy, -sy, 0], [sy * sp, cy * sp, -cp], [sy * cp, cy * cp, sp]])


def render_frame(
    frame, camera, size, *, wrap=False, show_cell=True, cancelled=lambda: False, fit_bounds=None
):
    if cancelled():
        raise ComputationCancelled()
    positions = frame.positions
    valid_cell = usable_cell(frame.cell)
    if wrap and valid_cell and np.any(frame.pbc):
        positions = wrap_points(positions, frame.cell, frame.pbc, frame.origin)
    corners = (
        np.array(list(product((0, 1), repeat=3)), dtype=float) @ frame.cell + frame.origin
        if valid_cell
        else np.empty((0, 3))
    )
    bounds = positions
    if show_cell and len(corners):
        bounds = np.vstack((bounds, corners))
    if fit_bounds is None:
        if len(bounds):
            lower, upper = bounds.min(axis=0), bounds.max(axis=0)
            center = (lower + upper) / 2
            radius = max(float(np.linalg.norm(upper - lower)) / 2, 1)
        else:
            center, radius = np.zeros(3), 1
    else:
        center, radius = fit_bounds
    width, height = max(1, size[0]), max(1, size[1])
    scale = min(width, height) * 0.42 / radius * camera.zoom
    matrix = rotation(camera)
    projected = (positions - center) @ matrix.T
    screen = projected[:, :2] * [scale, -scale] + [
        width / 2 + camera.pan[0],
        height / 2 + camera.pan[1],
    ]
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor("#ffffff"))
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if show_cell and len(corners):
            points = (corners - center) @ matrix.T
            points = points[:, :2] * [scale, -scale] + [
                width / 2 + camera.pan[0],
                height / 2 + camera.pan[1],
            ]
            painter.setPen(QPen(QColor("#93a4b8"), 1))
            for i in range(8):
                for bit in (1, 2, 4):
                    j = i ^ bit
                    if i < j:
                        painter.drawLine(QPointF(*points[i]), QPointF(*points[j]))
        colors = {int(n): QColor.fromRgbF(*jmol_colors[int(n)]) for n in np.unique(frame.numbers)}
        painter.setPen(QPen(QColor("#64748b"), 0.5))
        order = np.argsort(projected[:, 2], kind="stable")
        for batch in range(0, len(order), 1024):
            if cancelled():
                raise ComputationCancelled()
            for index in order[batch : batch + 1024]:
                number = int(frame.numbers[index])
                painter.setBrush(colors[number])
                radius_px = max(2.0, min(14.0, covalent_radii[number] * scale * 0.32))
                painter.drawEllipse(QPointF(*screen[index]), radius_px, radius_px)
    finally:
        painter.end()
    return image, (center, radius), len(positions)
