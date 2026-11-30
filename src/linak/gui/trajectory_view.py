"""Read-only trajectory document and all-atom viewer."""

from __future__ import annotations

from dataclasses import replace
import json
import threading

import numpy as np
from ase.data import chemical_symbols
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..cancellation import ComputationCancelled
from ..cell_geometry import cell_angles, cell_lengths
from ..trajectory.inspection import usable_cell
from .trajectory_renderer import Camera, render_frame


class _Bridge(QObject):
    finished = Signal(int, object)
    failed = Signal(int, str)


class TrajectoryCanvas(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image = None
        self.camera = Camera()
        self._position = None
        self.setMinimumSize(160, 140)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip("Drag to rotate · Shift-drag to pan · Wheel to zoom")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.white)
        if self.image is not None:
            painter.drawImage(self.rect(), self.image)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.changed.emit()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._position = event.position()
            self.setFocus()

    def mouseMoveEvent(self, event):
        if self._position is None:
            return
        delta = event.position() - self._position
        self._position = event.position()
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.camera = replace(
                self.camera, pan=(self.camera.pan[0] + delta.x(), self.camera.pan[1] + delta.y())
            )
        else:
            self.camera = replace(
                self.camera,
                yaw=self.camera.yaw + delta.x() * 0.5,
                pitch=self.camera.pitch + delta.y() * 0.5,
            )
        self.changed.emit()

    def mouseReleaseEvent(self, event):
        self._position = None

    def wheelEvent(self, event):
        self.camera = replace(
            self.camera,
            zoom=max(0.02, min(100, self.camera.zoom * 1.15 ** (event.angleDelta().y() / 120))),
        )
        self.changed.emit()
        event.accept()


class TrajectoryPanel(QWidget):
    state_changed = Signal()
    close_requested = Signal()
    session_ready = Signal()

    def __init__(self, source, parent=None):
        super().__init__(parent)
        self.source = source
        self.ready = True
        self.failed = False
        self.error = None
        self.frame = None
        self.rendered_atoms = 0
        self._closing = False
        self._generation = 0
        self._requested_frame = 0
        self._fit_bounds = None
        self._condition = threading.Condition()
        self._job: tuple | None = None
        self._stop = threading.Event()
        self._bridge = _Bridge(self)
        self._bridge.finished.connect(self._finished)
        self._bridge.failed.connect(self._failed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        split = QSplitter(self)
        metadata = QScrollArea(split)
        metadata.setWidgetResizable(True)
        metadata.setFrameShape(QScrollArea.Shape.NoFrame)
        body = QWidget(metadata)
        details = QVBoxLayout(body)
        title = QLabel("Trajectory", body)
        title.setObjectName("settingsTitle")
        details.addWidget(title)
        self.summary = QLabel(body)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        h = source.header
        self.summary.setText(
            f"{h.path.name}\n{h.frames:,} frames · {'up to ' if h.variable_atoms else ''}{h.max_atoms:,} atoms/frame\n{h.file_bytes / 1024**2:.2f} MiB · HDF5 v1"
        )
        details.addWidget(self.summary)
        label = QLabel("Selected frame", body)
        label.setObjectName("settingsGroupTitle")
        details.addWidget(label)
        self.frame_details = QLabel(
            "Reading the first frame…" if h.frames else "No frames stored.", body
        )
        self.frame_details.setTextFormat(Qt.TextFormat.PlainText)
        self.frame_details.setWordWrap(True)
        self.frame_details.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self.frame_details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        details.addWidget(self.frame_details)
        self.more_metadata = QPushButton("Show stored metadata", body)
        self.more_metadata.setCheckable(True)
        details.addWidget(self.more_metadata)
        self.metadata_text = QTextEdit(body)
        self.metadata_text.setReadOnly(True)
        self.metadata_text.setPlainText(json.dumps(h.metadata, indent=2, default=str))
        self.metadata_text.setMinimumHeight(180)
        self.metadata_text.setMaximumHeight(280)
        self.metadata_text.hide()
        self.more_metadata.toggled.connect(self.metadata_text.setVisible)
        self.more_metadata.toggled.connect(
            lambda shown: self.more_metadata.setText(
                "Hide stored metadata" if shown else "Show stored metadata"
            )
        )
        details.addWidget(self.metadata_text)
        details.addStretch()
        metadata.setWidget(body)
        viewer = QWidget(split)
        view = QVBoxLayout(viewer)
        view.setContentsMargins(8, 0, 0, 0)
        options = QHBoxLayout()
        fit = QPushButton("Fit", viewer)
        fit.clicked.connect(self.fit)
        options.addWidget(fit)
        self.presets = QComboBox(viewer)
        self.presets.addItems(["Isometric", "Along X", "Along Y", "Along Z"])
        self.presets.currentIndexChanged.connect(self._preset)
        options.addWidget(self.presets)
        self.show_cell = QCheckBox("Unit cell", viewer)
        self.show_cell.setChecked(True)
        self.show_cell.toggled.connect(self.fit)
        options.addWidget(self.show_cell)
        self.wrap = QCheckBox("Wrap displayed coordinates", viewer)
        self.wrap.setToolTip(
            "Display only: uses the stored cell and periodic axes; never changes the file."
        )
        self.wrap.toggled.connect(self.fit)
        options.addWidget(self.wrap)
        options.addStretch()
        view.addLayout(options)
        self.canvas = TrajectoryCanvas(viewer)
        view.addWidget(self.canvas, 1)
        self.status = QLabel("Reading frame 1…" if h.frames else "Empty trajectory", viewer)
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        view.addWidget(self.status)
        player = QHBoxLayout()
        for text, callback in (
            ("First", lambda: self.seek(0)),
            ("Previous", lambda: self.seek(self._requested_frame - 1)),
        ):
            button = QPushButton(text, viewer)
            button.clicked.connect(callback)
            player.addWidget(button)
        self.play = QPushButton("Play", viewer)
        self.play.setCheckable(True)
        self.play.toggled.connect(self._toggle_play)
        player.addWidget(self.play)
        for text, callback in (
            ("Next", lambda: self.seek(self._requested_frame + 1)),
            ("Last", lambda: self.seek(h.frames - 1)),
        ):
            button = QPushButton(text, viewer)
            button.clicked.connect(callback)
            player.addWidget(button)
        self.fps = QSpinBox(viewer)
        self.fps.setRange(1, 30)
        self.fps.setValue(10)
        self.fps.setSuffix(" FPS")
        player.addWidget(self.fps)
        view.addLayout(player)
        frames = QHBoxLayout()
        self.slider = QSlider(Qt.Orientation.Horizontal, viewer)
        self.slider.setRange(1, max(1, h.frames))
        self.slider.valueChanged.connect(lambda value: self.seek(value - 1))
        frames.addWidget(self.slider, 1)
        self.frame_number = QSpinBox(viewer)
        self.frame_number.setRange(1, max(1, h.frames))
        self.frame_number.valueChanged.connect(lambda value: self.seek(value - 1))
        frames.addWidget(self.frame_number)
        frames.addWidget(QLabel(f"/ {h.frames:,}", viewer))
        view.addLayout(frames)
        split.addWidget(metadata)
        split.addWidget(viewer)
        split.setSizes([320, 900])
        split.setChildrenCollapsible(False)
        layout.addWidget(split, 1)
        if not h.frames:
            viewer.setEnabled(False)
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(30)
        self._debounce.timeout.connect(self._submit)
        self._play_timer = QTimer(self)
        self._play_timer.setSingleShot(True)
        self._play_timer.timeout.connect(self._advance)
        self.canvas.changed.connect(self._schedule)
        self._worker = threading.Thread(target=self._run, name="linak-trajectory-view", daemon=True)
        self._worker.start()
        if h.frames:
            QTimer.singleShot(0, self._schedule)

    def seek(self, index):
        if self._closing or not self.source.header.frames:
            return
        self._requested_frame = max(0, min(index, self.source.header.frames - 1))
        for widget in (self.slider, self.frame_number):
            previous = widget.blockSignals(True)
            widget.setValue(self._requested_frame + 1)
            widget.blockSignals(previous)
        self._schedule()

    def fit(self, *_args):
        self._fit_bounds = None
        self.canvas.camera = replace(self.canvas.camera, zoom=1, pan=(0, 0))
        self._schedule()

    def _preset(self, index):
        yaw, pitch = [(-35, 25), (90, 0), (0, 0), (0, 90)][index]
        self.canvas.camera = replace(self.canvas.camera, yaw=yaw, pitch=pitch)
        self._schedule()

    def _schedule(self):
        if self._closing or not self.source.header.frames:
            return
        self._generation += 1
        self._play_timer.stop()
        self.status.setText(f"Loading frame {self._requested_frame + 1:,}…")
        self._debounce.start()

    def _submit(self):
        if self._closing:
            return
        dpr = self.canvas.devicePixelRatioF()
        camera = replace(self.canvas.camera, pan=tuple(v * dpr for v in self.canvas.camera.pan))
        job = (
            self._generation,
            self._requested_frame,
            camera,
            (int(self.canvas.width() * dpr), int(self.canvas.height() * dpr)),
            self.wrap.isChecked(),
            self.show_cell.isChecked(),
            self._fit_bounds,
            dpr,
        )
        with self._condition:
            self._job = job
            self._condition.notify()

    def _run(self):
        try:
            while not self._stop.is_set():
                with self._condition:
                    self._condition.wait_for(lambda: self._job is not None or self._stop.is_set())
                    if self._stop.is_set():
                        break
                    job, self._job = self._job, None
                assert job is not None
                generation, index, camera, size, wrap, cell, bounds, dpr = job
                try:
                    frame = self.source.read_frame(index)
                    image, fit_bounds, atoms = render_frame(
                        frame,
                        camera,
                        size,
                        wrap=wrap,
                        show_cell=cell,
                        fit_bounds=bounds,
                        cancelled=lambda g=generation: self._stop.is_set() or g != self._generation,
                    )
                    image.setDevicePixelRatio(dpr)
                    if generation == self._generation and not self._stop.is_set():
                        self._bridge.finished.emit(generation, (frame, image, fit_bounds, atoms))
                except ComputationCancelled:
                    pass
                except Exception as error:
                    if not self._stop.is_set():
                        self._bridge.failed.emit(generation, str(error))
        except RuntimeError:
            pass  # The owning Qt document can be destroyed during cancellation.
        finally:
            self.source.close()

    def _finished(self, generation, result):
        if self._closing or generation != self._generation:
            return
        frame, image, self._fit_bounds, self.rendered_atoms = result
        self.frame = frame
        self.error = None
        self.canvas.image = image
        self.canvas.update()
        valid = usable_cell(frame.cell)
        self.show_cell.setEnabled(valid)
        self.wrap.setEnabled(valid and bool(np.any(frame.pbc)))
        unique, counts = np.unique(frame.numbers, return_counts=True)
        composition = ", ".join(
            f"{chemical_symbols[int(n)]}: {count:,}" for n, count in zip(unique, counts)
        )
        info = [
            f"Frame {frame.index + 1:,} · {len(frame.numbers):,} atoms",
            composition or "No atoms in this frame",
            f"Periodic axes: {(', '.join(a for a, flag in zip('XYZ', frame.pbc) if flag) or 'None') if self.source.header.pbc_stored else 'Not stored'}",
            f"Fixed atoms: {frame.fixed_count if self.source.header.fixed_mask_stored or 'fixed_atom_count' in self.source.header.metadata else 'Not stored'}",
        ]
        if "time_fs" in frame.info:
            info.append(f"Stored time: {frame.info['time_fs']} fs")
        elif self.source.header.metadata.get("frame_timestep_fs") is not None:
            try:
                timestep = float(self.source.header.metadata["frame_timestep_fs"])
            except (ValueError, TypeError):
                timestep = float("nan")
            if np.isfinite(timestep) and timestep > 0:
                info.append(f"Time since first stored frame: {frame.index * timestep:g} fs")
        if "timestep" in frame.info:
            info.append(f"Stored step: {frame.info['timestep']}")
        if valid:
            info.extend(
                [
                    f"Cell source: {frame.cell_source}",
                    f"Lengths (Å): {np.array2string(np.asarray(cell_lengths(frame.cell)), precision=5)}",
                    f"Angles (°): {np.array2string(np.asarray(cell_angles(frame.cell)), precision=4)}",
                    f"Origin (Å): {np.array2string(frame.origin, precision=5) if self.source.header.origin_stored else 'Not stored (display uses zero)'}",
                    "Cell vectors (Å):\n" + np.array2string(frame.cell, precision=5),
                ]
            )
        else:
            info.append("Usable cell geometry not stored.")
        self.frame_details.setText("\n\n".join(info))
        self.frame_details.setMinimumHeight(
            self.frame_details.heightForWidth(max(240, self.frame_details.width()))
        )
        self.status.setText(
            f"Frame {frame.index + 1:,} · All {self.rendered_atoms:,} atoms · {'Wrapped display' if self.wrap.isChecked() and self.wrap.isEnabled() else 'Stored coordinates'}"
        )
        self.state_changed.emit()
        if self.play.isChecked():
            if frame.index >= self.source.header.frames - 1:
                self.play.setChecked(False)
            else:
                self._play_timer.start(round(1000 / self.fps.value()))

    def _failed(self, generation, message):
        if self._closing or generation != self._generation:
            return
        self.error = message
        self.status.setText(f"Could not display frame {self._requested_frame + 1}: {message}")
        self.play.setChecked(False)
        self.state_changed.emit()

    def _toggle_play(self, checked):
        self.play.setText("Pause" if checked else "Play")
        if not checked:
            self._play_timer.stop()
        elif self.frame is not None:
            if self.frame.index >= self.source.header.frames - 1:
                self.seek(0)
            else:
                self._play_timer.start(round(1000 / self.fps.value()))

    def _advance(self):
        if self.play.isChecked():
            self.seek(self._requested_frame + 1)

    def hideEvent(self, event):
        if hasattr(self, "play"):
            self.play.setChecked(False)
        super().hideEvent(event)

    def confirm_close(self):
        return True

    def dispose(self):
        self._closing = True
        self._stop.set()
        self._debounce.stop()
        self._play_timer.stop()
        with self._condition:
            self._job = None
            self._condition.notify()
        self._worker.join(timeout=0.5)
