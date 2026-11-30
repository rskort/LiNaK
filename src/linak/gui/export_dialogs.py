"""Studio export dialogs with current per-user destinations and format choices."""

from __future__ import annotations

from pathlib import Path
import re

from PySide6.QtWidgets import QDialog, QFileDialog

from .preferences import PreferencesStore, figure_formats


def choose_export_path(parent, store: PreferencesStore, paths, kind, settings, *, warning):
    directory, message = store.export_directory(tuple(paths))
    if message:
        warning(message)
    if kind == "figure":
        formats = figure_formats()
        extension = store.load().figure_format
        filters = [f"{label} (*.{ext})" for ext, label in formats.items()]
        selected = filters[list(formats).index(extension)]
        filters.append("All supported (" + " ".join(f"*.{ext}" for ext in formats) + ")")
        caption, ending = "Save Figure", ""
    else:
        extension = str(settings.get("plot_data_format") or "auto").lower()
        extension = extension if extension in {"csv", "tsv", "dat", "txt"} else "csv"
        labels = {"csv": "CSV data", "tsv": "TSV data", "dat": "DAT data", "txt": "Text data"}
        filters = [f"{label} (*.{ext})" for ext, label in labels.items()]
        selected = filters[list(labels).index(extension)]
        caption, ending = "Save Data", "_data"
    stem = Path(paths[0]).stem if paths else "linak_plot"
    suggested = Path(directory) / f"{stem}{ending}.{extension}"
    dialog = QFileDialog(parent, caption, str(suggested), ";;".join(filters))
    dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
    dialog.setFileMode(QFileDialog.FileMode.AnyFile)
    dialog.setDefaultSuffix(extension)
    dialog.selectNameFilter(selected)

    def filter_changed(name):
        match = re.search(r"\(\*\.([a-z0-9]+)\)", name)
        if match is None:
            return
        suffix = match.group(1)
        files = dialog.selectedFiles()
        previous = dialog.defaultSuffix()
        dialog.setDefaultSuffix(suffix)
        # Keep a suggested filename in step with the format selector. An
        # explicitly typed different extension keeps its own meaning.
        if files and Path(files[0]).suffix == "." + previous:
            dialog.selectFile(str(Path(files[0]).with_suffix("." + suffix)))

    dialog.filterSelected.connect(filter_changed)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return ""
    selected_files = dialog.selectedFiles()
    return selected_files[0] if selected_files else ""
