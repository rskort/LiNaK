"""Opt-in, unattended probe for testing a frozen application outside its checkout."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
from time import perf_counter

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QToolBar

from .. import __version__


def start_probe(window, report_path: Path) -> None:
    started = perf_counter()
    timer = QTimer(window)
    timer.setInterval(50)

    def finish(error=None):
        timer.stop()
        report: dict[str, Any] = {
            "frozen": bool(getattr(sys, "frozen", False)),
            "version": __version__,
            "icon": not window.windowIcon().isNull(),
            "cwd": str(Path.cwd()),
            "tabs": [],
            "error": str(error) if error else None,
            "navigation": [action.text().replace("&", "") for action in window.menuBar().actions()],
        }
        try:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            for index, (panel, tab) in enumerate(window.results.items()):
                if tab.document.kind == "trajectory":
                    image = report_path.with_name(f"preview-{index}.png")
                    assert panel.canvas.image.save(str(image))
                    report["tabs"].append(
                        {
                            "paths": list(tab.paths),
                            "analysis": "trajectory",
                            "frame": panel.frame.index,
                            "frames": panel.source.header.frames,
                            "atoms": len(panel.frame.numbers),
                            "rendered_atoms": panel.rendered_atoms,
                            "image": str(image),
                            "draw_failed": False,
                        }
                    )
                    continue
                if not panel._session_ready or panel._preview_figure is None:
                    continue
                settings = panel._collect_settings()
                image = report_path.with_name(f"preview-{index}.png")
                window.render_coordinator.run(
                    lambda p=panel, target=image: p._preview_figure.savefig(target, dpi=100)
                )
                report["tabs"].append(
                    {
                        "paths": list(tab.paths),
                        "analysis": panel._analysis_name,
                        "mapping": settings.get("view_mapping"),
                        "image": str(image),
                        "draw_failed": panel._preview_canvas._draw_failed,
                    }
                )
                if panel._analysis_name == "density":
                    import numpy as np

                    layers = panel._last_preview_state["heatmap_layers"]
                    backgrounds = [
                        layer
                        for layer in layers.values()
                        if layer["heatmap"]["render_mode"] == "colormap"
                    ]
                    masks = [
                        layer
                        for layer in layers.values()
                        if layer["heatmap"]["render_mode"] == "mask"
                    ]
                    assert len(backgrounds) == 1 and masks
                    background = backgrounds[0]
                    assert background["legend_proxy"] is None and background["colorbar"] is not None
                    assert background["artist"].get_zorder() < min(
                        layer["artist"].get_zorder() for layer in masks
                    )
                    assert not np.any(
                        np.ma.getmaskarray(background["masked_values"])[background["values"] == 0]
                    )
                    assert "density_enabled_species" not in settings
                    assert any(not enabled for enabled in panel._series_enabled_data)
                    report["tabs"][-1].update(
                        saved_mapping=panel._probe_density_saved_mapping,
                        density_color_logic="passed",
                    )
            window.grab().save(str(report_path.with_suffix(".png")))
            from .preferences import PreferencesDialog

            assert not any(
                toolbar.objectName() == "studioToolbar" for toolbar in window.findChildren(QToolBar)
            )
            dialog = PreferencesDialog(window.preferences.load(), window)
            report["settings_sections"] = list(dialog.sections)
            report["settings_fields"] = len(dialog.editors)
            dialog.show()
            for index, section in enumerate(dialog.sections):
                dialog.categories.setCurrentRow(index)
                QApplication.processEvents()
                dialog.grab().save(
                    str(
                        report_path.with_name(
                            "settings-" + section.lower().replace(" ", "-") + ".png"
                        )
                    )
                )
            dialog.reject()
        except Exception as exc:
            report["error"] = str(exc)
        finally:
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            # Do not save or change any result file during unattended cleanup.
            for panel in list(window.results):
                window._remove_panel(panel)
            QApplication.processEvents()
            report["start_screen"] = (
                window.pages.currentWidget() is window.home and window.tabs.count() == 0
            )
            window.grab().save(str(report_path.with_name("start-screen.png")))
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            window.close()

    def poll():
        if perf_counter() - started > 100:
            finish("Timed out opening the bundled application")
            return
        if not window._painted:
            return
        for panel, tab in window.results.items():
            if tab.document.kind == "trajectory":
                if panel.error:
                    finish(panel.error)
                    return
                if panel.frame is None:
                    return
                if not getattr(panel, "_probe_last_requested", False):
                    panel._probe_last_requested = True
                    panel.seek(panel.source.header.frames - 1)
                    return
                if panel.frame.index != panel.source.header.frames - 1:
                    return
                if panel.wrap.isEnabled() and not panel.wrap.isChecked():
                    panel.wrap.setChecked(True)
                    return
                if panel.status.text().startswith("Loading"):
                    return
                continue
            if panel._startup_failed:
                finish(panel._startup_label.text())
                return
            if panel._session_ready and panel._preview_error:
                finish(panel._preview_error)
                return
            if (
                not panel._session_ready
                or panel._preview_canvas is None
                or panel._preview_loading
                or not hasattr(panel._preview_canvas, "renderer")
            ):
                return
            if panel._analysis_name == "density":
                stage = getattr(panel, "_probe_density_stage", 0)
                if stage == 0:
                    panel._probe_density_saved_mapping = panel._collect_settings().get(
                        "view_mapping"
                    )
                    panel._probe_density_stage = 1
                    panel.density_view_type.setCurrentIndex(1)
                    return
                if panel._preview_timer.isActive():
                    return
                if stage == 1:
                    panel._probe_density_stage = 2
                    panel._density_mask_editor.fields["render_mode"].setCurrentIndex(1)
                    panel._set_layer_indices_enabled([len(panel._series_enabled_data) - 1], False)
                    return
        finish()

    timer.timeout.connect(poll)
    timer.start()
