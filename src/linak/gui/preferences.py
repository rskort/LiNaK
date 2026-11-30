"""Per-user Studio preferences, independent of result-file plot profiles."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..plot.plotting import DEFAULT_PLOT_STYLE
from .styles import apply_light_palette, studio_stylesheet


@dataclass(frozen=True)
class Preferences:
    remember_window: bool = True
    recent_limit: int = 10
    show_recent_files: bool = True
    recent_paths: str = "compact"
    open_folder_mode: str = "last"
    open_folder: str = ""
    figure_width: float = DEFAULT_PLOT_STYLE.figure_size[0]
    figure_height: float = DEFAULT_PLOT_STYLE.figure_size[1]
    export_dpi: int = DEFAULT_PLOT_STYLE.dpi
    font_size: int = DEFAULT_PLOT_STYLE.base_font_size
    font_family: str = DEFAULT_PLOT_STYLE.font_family
    title_font_size: int | None = None
    label_font_size: int | None = None
    tick_font_size: int | None = None
    legend_font_size: int | None = None
    line_width: float = DEFAULT_PLOT_STYLE.line_width
    border: bool = True
    grid: bool = DEFAULT_PLOT_STYLE.grid
    grid_linestyle: str = DEFAULT_PLOT_STYLE.grid_linestyle
    grid_linewidth: float = DEFAULT_PLOT_STYLE.grid_linewidth
    grid_alpha: float = DEFAULT_PLOT_STYLE.grid_alpha
    legend: str = "auto"
    legend_loc: str = "best"
    figure_format: str = "png"
    export_folder_mode: str = "source"
    export_folder: str = ""
    data_format: str = "auto"
    data_include_metadata: bool = False
    data_enabled_only: bool = True

    def plot_defaults(self) -> dict[str, Any]:
        keys = (
            "font_size",
            "font_family",
            "title_font_size",
            "label_font_size",
            "tick_font_size",
            "legend_font_size",
            "line_width",
            "border",
            "grid",
            "grid_linestyle",
            "grid_linewidth",
            "grid_alpha",
            "legend_loc",
        )
        return {
            **{key: getattr(self, key) for key in keys},
            "figsize": [self.figure_width, self.figure_height],
            "dpi": self.export_dpi,
            "legend": {"auto": None, "on": True, "off": False}[self.legend],
            "plot_data_format": self.data_format,
            "plot_data_include_metadata": self.data_include_metadata,
            "plot_data_enabled_only": self.data_enabled_only,
        }


@dataclass(frozen=True)
class PreferenceField:
    key: str
    label: str
    section: str
    group: str
    kind: str
    minimum: float = 0
    maximum: float = 0
    suffix: str = ""
    choices: tuple[tuple[str, str], ...] = ()


PREFERENCE_FIELDS = (
    PreferenceField(
        "remember_window", "Remember window position and size", "General", "Window", "bool"
    ),
    PreferenceField(
        "recent_limit", "Recent files (0 disables history)", "General", "Recent files", "int", 0, 50
    ),
    PreferenceField(
        "show_recent_files",
        "Show recent files on the start screen",
        "General",
        "Recent files",
        "bool",
    ),
    PreferenceField(
        "recent_paths",
        "Folder display",
        "General",
        "Recent files",
        "choice",
        choices=(("compact", "Compact"), ("full", "Full path")),
    ),
    PreferenceField(
        "open_folder_mode",
        "Start the Open dialog in",
        "General",
        "Opening results",
        "choice",
        choices=(("last", "Last used folder"), ("custom", "Custom folder")),
    ),
    PreferenceField("open_folder", "Custom folder", "General", "Opening results", "directory"),
    PreferenceField("figure_width", "Width", "Plot Defaults", "Figure", "float", 0.1, 100, " in"),
    PreferenceField("figure_height", "Height", "Plot Defaults", "Figure", "float", 0.1, 100, " in"),
    PreferenceField(
        "export_dpi", "Export resolution", "Plot Defaults", "Figure", "int", 72, 2400, " DPI"
    ),
    PreferenceField("font_family", "Font family", "Plot Defaults", "Typography", "font"),
    PreferenceField("font_size", "Base size", "Plot Defaults", "Typography", "int", 1, 96, " pt"),
    PreferenceField(
        "title_font_size", "Title size", "Plot Defaults", "Typography", "optional_int", 1, 96, " pt"
    ),
    PreferenceField(
        "label_font_size",
        "Axis label size",
        "Plot Defaults",
        "Typography",
        "optional_int",
        1,
        96,
        " pt",
    ),
    PreferenceField(
        "tick_font_size",
        "Tick label size",
        "Plot Defaults",
        "Typography",
        "optional_int",
        1,
        96,
        " pt",
    ),
    PreferenceField(
        "legend_font_size",
        "Legend size",
        "Plot Defaults",
        "Typography",
        "optional_int",
        1,
        96,
        " pt",
    ),
    PreferenceField(
        "line_width", "Line width", "Plot Defaults", "Lines and axes", "float", 0.1, 20, " pt"
    ),
    PreferenceField("border", "Show axes border", "Plot Defaults", "Lines and axes", "bool"),
    PreferenceField("grid", "Show grid", "Plot Defaults", "Grid", "bool"),
    PreferenceField(
        "grid_linestyle",
        "Line style",
        "Plot Defaults",
        "Grid",
        "choice",
        choices=(("--", "Dashed"), ("-", "Solid"), (":", "Dotted"), ("-.", "Dash-dot")),
    ),
    PreferenceField(
        "grid_linewidth", "Line width", "Plot Defaults", "Grid", "float", 0.1, 10, " pt"
    ),
    PreferenceField("grid_alpha", "Opacity", "Plot Defaults", "Grid", "float", 0, 1),
    PreferenceField(
        "legend",
        "Visibility",
        "Plot Defaults",
        "Legend",
        "choice",
        choices=(("auto", "Automatic"), ("on", "On"), ("off", "Off")),
    ),
    PreferenceField(
        "legend_loc",
        "Position",
        "Plot Defaults",
        "Legend",
        "choice",
        choices=tuple(
            (s, s.capitalize())
            for s in (
                "best",
                "upper right",
                "upper left",
                "lower left",
                "lower right",
                "right",
                "center left",
                "center right",
                "lower center",
                "upper center",
                "center",
            )
        ),
    ),
    PreferenceField("figure_format", "Preferred format", "Export", "Figures", "figure_format"),
    PreferenceField(
        "export_folder_mode",
        "Save in",
        "Export",
        "Destination",
        "choice",
        choices=(
            ("source", "Original result folder"),
            ("last", "Last export folder"),
            ("custom", "Custom folder"),
        ),
    ),
    PreferenceField("export_folder", "Custom folder", "Export", "Destination", "directory"),
    PreferenceField(
        "data_format",
        "Preferred format",
        "Export",
        "Data defaults",
        "choice",
        choices=(
            ("auto", "Automatic (from extension)"),
            ("csv", "CSV"),
            ("tsv", "TSV"),
            ("dat", "DAT"),
            ("txt", "Text"),
        ),
    ),
    PreferenceField(
        "data_include_metadata", "Include metadata headers", "Export", "Data defaults", "bool"
    ),
    PreferenceField(
        "data_enabled_only", "Export enabled layers only", "Export", "Data defaults", "bool"
    ),
)
SCHEMA_VERSION = 2


@lru_cache(maxsize=1)
def figure_formats() -> dict[str, str]:
    from matplotlib.backend_bases import FigureCanvasBase

    return dict(sorted(FigureCanvasBase.get_supported_filetypes().items()))


def _field_value(field: PreferenceField, value: Any, default: Any) -> Any:
    if field.kind == "bool":
        if isinstance(value, bool):
            return value
        return {"true": True, "1": True, "false": False, "0": False}.get(
            str(value).lower(), default
        )
    if field.kind in {"choice", "figure_format"}:
        choices = figure_formats() if field.kind == "figure_format" else dict(field.choices)
        return value if isinstance(value, str) and value in choices else default
    if field.kind in {"font", "directory"}:
        if not isinstance(value, str) or "\0" in value:
            return default
        return value.strip() or ("" if field.kind == "directory" else default)
    if field.kind == "optional_int" and value is None:
        return None
    try:
        number = float(value)
        if not math.isfinite(number) or not field.minimum <= number <= field.maximum:
            return default
        if field.kind in {"int", "optional_int"}:
            return int(number) if number.is_integer() else default
        return number
    except (TypeError, ValueError, OverflowError):
        return default


def path_key(path: str | Path) -> str:
    """Deduplicate paths using the host platform's filename case rules."""
    return os.path.normcase(os.path.abspath(os.path.expanduser(os.fspath(path))))


class PreferencesStore:
    def __init__(self, settings: QSettings | None = None) -> None:
        if settings is None:
            override = os.environ.get("LINAK_STUDIO_SETTINGS_PATH")
            settings = (
                QSettings(override, QSettings.Format.IniFormat)
                if override
                else QSettings(
                    QSettings.Format.NativeFormat, QSettings.Scope.UserScope, "LiNaK", "Studio"
                )
            )
        self.settings = settings
        self.settings.setFallbacksEnabled(False)

    def load(self) -> Preferences:
        defaults = asdict(Preferences())
        return Preferences(
            **{
                field.key: _field_value(
                    field,
                    self.settings.value(f"preferences/{field.key}", defaults[field.key]),
                    defaults[field.key],
                )
                for field in PREFERENCE_FIELDS
            }
        )

    def save(self, preferences: Preferences) -> None:
        values, defaults = asdict(preferences), asdict(Preferences())
        for field in PREFERENCE_FIELDS:
            self.settings.setValue(
                f"preferences/{field.key}",
                _field_value(field, values[field.key], defaults[field.key]),
            )
        self.settings.setValue("preferences/schema_version", SCHEMA_VERSION)
        self.set_recents(self.recents())
        self.sync()

    def sync(self) -> None:
        self.settings.sync()
        if self.settings.status() != QSettings.Status.NoError:
            raise OSError("Studio could not save your application settings.")

    def recents(self) -> list[str]:
        raw = self.settings.value("history/paths", [])
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, (list, tuple)):
            return []
        paths, seen = [], set()
        for value in raw:
            if (
                not isinstance(value, str)
                or not value.strip()
                or "\0" in value
                or not Path(value).is_absolute()
            ):
                continue
            key = path_key(value)
            if key not in seen:
                paths.append(os.path.abspath(os.path.expanduser(value)))
                seen.add(key)
        return paths[: self.load().recent_limit]

    def set_recents(self, paths: list[str]) -> None:
        self.settings.setValue("history/paths", paths[: self.load().recent_limit])

    def add_recent(self, path: str | Path) -> None:
        resolved = os.path.abspath(os.path.expanduser(os.fspath(path)))
        self.set_recents(
            [resolved, *[p for p in self.recents() if path_key(p) != path_key(resolved)]]
        )
        self.sync()

    def remove_recent(self, path: str) -> None:
        self.set_recents([p for p in self.recents() if path_key(p) != path_key(path)])
        self.sync()

    def clear_recents(self) -> None:
        self.set_recents([])
        self.sync()

    @property
    def last_directory(self) -> str:
        value = self.settings.value("window/last_directory", "")
        return value if isinstance(value, str) and Path(value).is_dir() else str(Path.home())

    def set_last_directory(self, path: str) -> None:
        self.settings.setValue("window/last_directory", path)
        self.sync()

    def opening_directory(self) -> tuple[str, str | None]:
        preferences = self.load()
        if preferences.open_folder_mode == "custom":
            if preferences.open_folder and Path(preferences.open_folder).is_dir():
                return preferences.open_folder, None
            return str(
                Path.home()
            ), "Your custom opening folder is unavailable. Using your home folder."
        return self.last_directory, None

    def export_directory(self, paths: tuple[str, ...]) -> tuple[str, str | None]:
        preferences = self.load()
        source_folder = Path(paths[0]).parent if paths else Path.home()
        if not source_folder.is_dir():
            source_folder = Path.home()
        if preferences.export_folder_mode == "custom":
            if preferences.export_folder and Path(preferences.export_folder).is_dir():
                return preferences.export_folder, None
            return str(
                source_folder
            ), "Your custom export folder is unavailable. Using the original result folder."
        if preferences.export_folder_mode == "last":
            folder = self.settings.value("history/last_export_directory", "")
            if isinstance(folder, str) and folder and Path(folder).is_dir():
                return folder, None
        return str(source_folder), None

    def record_export(self, path: str) -> None:
        self.settings.setValue("history/last_export_directory", str(Path(path).parent))
        self.sync()


class DirectoryEditor(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.line = QLineEdit(self)
        self.line.setPlaceholderText("Choose a folder")
        self.line.textChanged.connect(self.changed)
        layout.addWidget(self.line, 1)
        browse = QPushButton("Browse…", self)
        browse.clicked.connect(self.browse)
        layout.addWidget(browse)
        self.setFocusProxy(self.line)

    def text(self):
        return self.line.text().strip()

    def setText(self, value):
        self.line.setText(value)

    def browse(self):
        path = QFileDialog.getExistingDirectory(
            self, "Choose Folder", self.text() or str(Path.home())
        )
        if path:
            self.setText(path)


class PreferencesDialog(QDialog):
    def __init__(self, preferences: Preferences, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        apply_light_palette(self)
        self.setStyleSheet(studio_stylesheet())
        self.setWindowTitle("Studio Settings")
        self.resize(780, 650)
        self.editors: dict[str, Any] = {}
        self.sections = tuple(dict.fromkeys(field.section for field in PREFERENCE_FIELDS))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        body = QHBoxLayout()
        body.setSpacing(20)
        self.categories = QListWidget(self)
        self.categories.setObjectName("settingsCategories")
        self.categories.setAccessibleName("Settings categories")
        self.categories.addItems(list(self.sections))
        self.categories.setFixedWidth(156)
        body.addWidget(self.categories)
        self.pages = QStackedWidget(self)
        body.addWidget(self.pages, 1)
        layout.addLayout(body, 1)
        values = asdict(preferences)
        for section in self.sections:
            scroll = QScrollArea(self.pages)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            page = QWidget(scroll)
            content = QVBoxLayout(page)
            content.setContentsMargins(8, 4, 14, 20)
            content.setSpacing(14)
            title = QLabel(section, page)
            title.setObjectName("settingsTitle")
            content.addWidget(title)
            note = QLabel(
                {
                    "General": "Choose how Studio opens and displays your recent results.",
                    "Plot Defaults": "For new profiles and explicit resets. Saved profiles always keep their own settings. Automatic font sizes follow the base size.",
                    "Export": "Choose where to save exports. Data defaults apply to new profiles; saved profiles keep their export settings.",
                }[section],
                page,
            )
            note.setObjectName("studioMuted")
            note.setWordWrap(True)
            content.addWidget(note)
            current_group = ""
            form = None
            for field in (f for f in PREFERENCE_FIELDS if f.section == section):
                if field.group != current_group:
                    current_group = field.group
                    heading = QLabel(field.group, page)
                    heading.setObjectName("settingsGroupTitle")
                    content.addWidget(heading)
                    form = QFormLayout()
                    form.setSpacing(10)
                    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
                    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
                    content.addLayout(form)
                editor = self._make_editor(field)
                editor.setAccessibleName(field.label)
                self.editors[field.key] = editor
                self._set_value(field, values[field.key])
                assert form is not None
                if field.kind == "bool":
                    editor.setText(field.label)
                    form.addRow(editor)
                else:
                    label = QLabel(field.label, page)
                    label.setWordWrap(True)
                    label.setFixedWidth(164)
                    label.setBuddy(editor)
                    form.addRow(label, editor)
            content.addStretch()
            scroll.setWidget(page)
            self.pages.addWidget(scroll)
        self.categories.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.categories.setCurrentRow(0)
        self.error = QLabel(self)
        self.error.setObjectName("settingsError")
        self.error.setWordWrap(True)
        self.error.hide()
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        reset = buttons.addButton("Reset This Section", QDialogButtonBox.ButtonRole.ResetRole)
        reset.clicked.connect(self.restore_defaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.editors["open_folder_mode"].currentIndexChanged.connect(self._update_dependencies)
        self.editors["export_folder_mode"].currentIndexChanged.connect(self._update_dependencies)
        self.editors["grid"].toggled.connect(self._update_dependencies)
        self.editors["legend"].currentIndexChanged.connect(self._update_dependencies)
        self._update_dependencies()

    def _make_editor(self, field):
        if field.kind == "bool":
            return QCheckBox()
        if field.kind == "directory":
            return DirectoryEditor()
        if field.kind in {"choice", "figure_format", "font"}:
            editor = QComboBox()
            editor.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            editor.setMinimumContentsLength(14)
            editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            choices = field.choices
            if field.kind == "figure_format":
                choices = tuple(
                    (ext, f"{ext.upper()} — {label}") for ext, label in figure_formats().items()
                )
            elif field.kind == "font":
                from matplotlib.font_manager import get_font_names

                choices = tuple(
                    (name, name) for name in sorted(set(get_font_names()) | {"DejaVu Sans"})
                )
                editor.setEditable(True)
                editor.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            for value, label in choices:
                editor.addItem(label, value)
            return editor
        editor = QDoubleSpinBox() if field.kind == "float" else QSpinBox()
        if field.kind == "float":
            editor.setRange(field.minimum, field.maximum)
            editor.setSingleStep(0.05 if field.key == "grid_alpha" else 0.1)
        else:
            editor.setRange(
                0 if field.kind == "optional_int" else int(field.minimum), int(field.maximum)
            )
            if field.kind == "optional_int":
                editor.setSpecialValueText("Automatic")
        editor.setSuffix(field.suffix)
        return editor

    def _set_value(self, field, value):
        editor = self.editors[field.key]
        if field.kind == "bool":
            editor.setChecked(value)
        elif field.kind == "directory":
            editor.setText(value)
        elif field.kind == "font":
            editor.setCurrentText(value)
        elif field.kind in {"choice", "figure_format"}:
            editor.setCurrentIndex(editor.findData(value))
        else:
            editor.setValue(0 if value is None else value)

    def _value(self, field):
        editor = self.editors[field.key]
        if field.kind == "bool":
            return editor.isChecked()
        if field.kind == "directory":
            return editor.text()
        if field.kind == "font":
            return editor.currentText().strip()
        if field.kind in {"choice", "figure_format"}:
            return editor.currentData()
        value = editor.value()
        return None if field.kind == "optional_int" and value == 0 else value

    def _update_dependencies(self, *_args):
        for prefix in ("open", "export"):
            self.editors[f"{prefix}_folder"].setEnabled(
                self.editors[f"{prefix}_folder_mode"].currentData() == "custom"
            )
        for key in ("grid_linestyle", "grid_linewidth", "grid_alpha"):
            self.editors[key].setEnabled(self.editors["grid"].isChecked())
        self.editors["legend_loc"].setEnabled(self.editors["legend"].currentData() != "off")

    def restore_defaults(self):
        section = self.sections[self.categories.currentRow()]
        defaults = Preferences()
        for field in PREFERENCE_FIELDS:
            if field.section == section:
                self._set_value(field, getattr(defaults, field.key))
        self.error.hide()
        self._update_dependencies()

    def preferences(self) -> Preferences:
        return Preferences(**{field.key: self._value(field) for field in PREFERENCE_FIELDS})

    def accept(self):
        preferences = self.preferences()
        for prefix, section in (("open", "General"), ("export", "Export")):
            if getattr(preferences, f"{prefix}_folder_mode") == "custom":
                directory = getattr(preferences, f"{prefix}_folder")
                if not directory or not Path(directory).expanduser().is_dir():
                    self.categories.setCurrentRow(self.sections.index(section))
                    self.error.setText("Choose an existing custom folder before saving settings.")
                    self.error.show()
                    self.editors[f"{prefix}_folder"].setFocus()
                    return
                self.editors[f"{prefix}_folder"].setText(
                    os.path.abspath(os.path.expanduser(directory))
                )
        if not preferences.font_family:
            self.categories.setCurrentRow(self.sections.index("Plot Defaults"))
            self.error.setText("Choose a font family before saving settings.")
            self.error.show()
            return
        super().accept()
