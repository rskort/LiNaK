"""Layer-local controls for density masks. Imported only by Plot Studio."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QLineEdit,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from .density_masks import density_mask_defaults


class DensityMaskEditor(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._loading = False
        self.fields: dict[str, Any] = {}
        self.rows = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        rendering = QGroupBox("Density Rendering")
        form = QFormLayout(rendering)
        self._combo(
            form, "Rendering", "render_mode", [("Species mask", "mask"), ("Colormap", "colormap")]
        )
        self._combo(
            form,
            "Colormap",
            "cmap",
            [
                (value, value)
                for value in (
                    "turbo",
                    "viridis",
                    "plasma",
                    "inferno",
                    "magma",
                    "cividis",
                    "coolwarm",
                    "RdBu_r",
                    "seismic",
                )
            ],
            editable=True,
        )
        self._combo(form, "Color scale", "log_scale", [("Linear", False), ("Logarithmic", True)])
        self._number(form, "Color minimum", "vmin")
        self._number(form, "Color maximum", "vmax")
        self._combo(
            form,
            "Normalization",
            "normalization",
            [
                ("Raw density", "raw"),
                ("Peak = 1", "peak"),
                ("Spatial integral = 1", "integral"),
                ("Multiply by factor", "factor"),
            ],
        )
        self._number(form, "Factor", "factor")
        self.note = QLabel()
        self.note.setWordWrap(True)
        form.addRow(self.note)
        layout.addWidget(rendering)
        colorbar = QGroupBox("Layer Colorbar")
        cb_form = QFormLayout(colorbar)
        enabled = QCheckBox("Show this layer’s colorbar")
        self.fields["colorbar_enabled"] = enabled
        cb_form.addRow(enabled)
        enabled.toggled.connect(self._changed)
        self._text(cb_form, "Label", "colorbar_label")
        self._combo(
            cb_form,
            "Position",
            "colorbar_position",
            [(v, v) for v in ("right", "left", "top", "bottom")],
        )
        for label, key in (
            ("Label font size", "colorbar_label_size"),
            ("Tick font size", "colorbar_tick_size"),
            ("Padding", "colorbar_pad"),
            ("Length fraction", "colorbar_shrink"),
            ("Aspect ratio", "colorbar_aspect"),
        ):
            self._number(cb_form, label, key)
        layout.addWidget(colorbar)
        self.set_options({})

    def _combo(self, form, label, key, choices, *, editable=False):
        widget = QComboBox()
        widget.setEditable(editable)
        for text, value in choices:
            widget.addItem(text, value)
        widget.currentTextChanged.connect(self._changed)
        self._row(form, label, key, widget)

    def _text(self, form, label, key):
        widget = QLineEdit()
        widget.setPlaceholderText("auto")
        widget.textChanged.connect(self._changed)
        self._row(form, label, key, widget)

    def _number(self, form, label, key):
        self._text(form, label, key)

    def _row(self, form, label, key, widget):
        self.fields[key] = widget
        self.rows[key] = (form, widget)
        form.addRow(label, widget)

    def _changed(self, *_args):
        self._refresh()
        if not self._loading:
            self.changed.emit()

    def _refresh(self):
        config = self.raw_options()
        if config["render_mode"] == "mask":
            note = "Species color identifies this mask; density controls opacity. Zero density is transparent."
        else:
            note = "Background colormap: density controls color. Missing data is transparent."
            if config["log_scale"]:
                note += " Zero uses the lowest color, outside the positive logarithmic range."
            else:
                note += " Zero uses the lowest color with automatic limits."
        self.note.setText(note)
        for key, visible in (
            ("cmap", config["render_mode"] == "colormap"),
            ("factor", config["normalization"] == "factor"),
        ):
            form, widget = self.rows[key]
            form.setRowVisible(widget, visible)
        for key, widget in self.fields.items():
            if key.startswith("colorbar_") and key != "colorbar_enabled":
                widget.setEnabled(config["colorbar_enabled"])

    def raw_options(self):
        options = {}
        for key, widget in self.fields.items():
            if isinstance(widget, QCheckBox):
                options[key] = widget.isChecked()
            elif isinstance(widget, QComboBox):
                options[key] = (
                    widget.currentText().strip() if widget.isEditable() else widget.currentData()
                )
            else:
                text = widget.text().strip()
                options[key] = None if not text or text.lower() == "auto" else text
        if options["factor"] is None:
            options["factor"] = 1.0
        return options

    def set_options(self, options):
        self._loading = True
        blockers = [QSignalBlocker(widget) for widget in self.fields.values()]
        try:
            config = {**density_mask_defaults(), **options}
            for key, widget in self.fields.items():
                value = config[key]
                if isinstance(widget, QCheckBox):
                    widget.setChecked(bool(value))
                elif isinstance(widget, QComboBox):
                    if widget.isEditable():
                        widget.setCurrentText(str(value))
                    else:
                        widget.setCurrentIndex(max(0, widget.findData(value)))
                else:
                    widget.setText("" if value is None else str(value))
            self._refresh()
        finally:
            del blockers
            self._loading = False

    def set_resolved(self, resolved):
        """Readback changes placeholders without turning auto limits into overrides."""
        for key in ("vmin", "vmax"):
            value = resolved.get(key)
            self.fields[key].setPlaceholderText(
                "auto" if value is None else f"auto ({float(value):.6g})"
            )
        colorbar = resolved.get("colorbar")
        if colorbar is not None:
            vertical = colorbar.orientation == "vertical"
            axis = colorbar.ax.yaxis if vertical else colorbar.ax.xaxis
            self.fields["colorbar_label"].setPlaceholderText(axis.label.get_text() or "auto")
            self.fields["colorbar_label_size"].setPlaceholderText(
                f"auto ({axis.label.get_fontsize():g})"
            )
            labels = axis.get_ticklabels()
            if labels:
                self.fields["colorbar_tick_size"].setPlaceholderText(
                    f"auto ({labels[0].get_fontsize():g})"
                )
