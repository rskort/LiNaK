"""The LiNaK Studio desktop shell: files, tabs, and application lifecycle."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
from typing import Any

from PySide6.QtCore import QByteArray, QStandardPaths, QTimer, Qt
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QInputDialog,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..analysis.output_naming import split_analysis_hdf5_name
from ..plot.plot_gui import create_plot_settings_panel
from ..plot.render_coordinator import RenderCoordinator
from .assets import application_icon, ensure_application_font
from .preferences import PreferencesDialog, PreferencesStore, path_key
from .export_dialogs import choose_export_path
from .start_screen import StartScreen
from .sessions import OpenRequest, prepare_document_session
from .documents import PlotDocument, StudioDocument, TrajectoryDocument
from .single_instance import StudioInstance
from .styles import apply_light_palette, studio_stylesheet


@dataclass
class ResultTab:
    panel: Any
    paths: tuple[str, ...]
    label: str
    request: OpenRequest | None = None
    adapter: InitVar[StudioDocument | None] = None
    document: StudioDocument = field(init=False)

    def __post_init__(self, adapter):
        self.document = adapter if adapter is not None else PlotDocument(self.panel)


class StudioWindow(QMainWindow):
    def __init__(
        self, *, preferences: PreferencesStore | None = None, exit_when_empty: bool = False
    ):
        super().__init__()
        ensure_application_font()
        self.preferences = preferences or PreferencesStore()
        self.exit_when_empty = exit_when_empty
        self.render_coordinator = RenderCoordinator()
        self.results: dict[Any, ResultTab] = {}
        self._shutting_down = False
        self._painted = False
        self._startup_failed = False
        self.setWindowTitle("LiNaK Studio")
        self.setWindowIcon(application_icon())
        self.resize(1360, 900)
        self.setAcceptDrops(True)
        apply_light_palette(self)
        self.setStyleSheet(studio_stylesheet())
        self._build_actions()
        root = QWidget(self)
        root.setObjectName("studioRoot")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(8)
        self.warning = QFrame(root)
        self.warning.setObjectName("studioWarning")
        warning_layout = QHBoxLayout(self.warning)
        self.warning_label = QLabel(self.warning)
        self.warning_label.setTextFormat(Qt.TextFormat.PlainText)
        self.warning_label.setWordWrap(True)
        warning_layout.addWidget(self.warning_label, 1)
        dismiss = QPushButton("Dismiss", self.warning)
        dismiss.clicked.connect(self.warning.hide)
        warning_layout.addWidget(dismiss)
        self.warning.hide()
        layout.addWidget(self.warning)
        self.pages = QStackedWidget(root)
        # Editor controls have a useful minimum width of their own. Keep that
        # constraint inside a scroll area so loading a result cannot resize the
        # application, including on small screens or at high display scaling.
        self.result_area = QScrollArea(self.pages)
        self.result_area.setFrameShape(QScrollArea.Shape.NoFrame)
        self.result_area.setWidgetResizable(True)
        self.tabs = QTabWidget(self.result_area)
        self.tabs.setDocumentMode(True)
        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        self.tabs.tabCloseRequested.connect(self.close_tab)
        self.tabs.currentChanged.connect(self._current_changed)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(root)
        self.home = StartScreen(application_icon(light_background=True), self.pages)
        self.home.open_requested.connect(self.choose_files)
        self.home.recent_requested.connect(lambda path: self.open_paths([path]))
        self.home.remove_requested.connect(self.remove_recent)
        self.recent_list = self.home.recent_list
        self.pages.addWidget(self.home)
        self.result_area.setWidget(self.tabs)
        self.pages.addWidget(self.result_area)
        self.refresh_recents()
        self._current_changed()

    def _build_actions(self) -> None:
        def action(label, callback, shortcut=None):
            item = QAction(label, self)
            if shortcut is not None:
                item.setShortcut(shortcut)
            item.triggered.connect(lambda checked=False: callback())
            return item

        self.open_action = action(
            "Open Results…",
            self.choose_files,
            QKeySequence.StandardKey.Open,
        )
        self.save_action = action(
            "Save Profile",
            self.save_current,
            QKeySequence.StandardKey.Save,
        )
        self.close_action = action("Close Tab", self.close_current, QKeySequence.StandardKey.Close)
        self.rename_action = action("Rename File…", self.rename_current, "F2")
        self.settings_action = action("Settings…", self.open_settings, "Ctrl+,")
        self.detach_action = action("Detach Preview", self.toggle_detach)
        file_menu = self.file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(self.open_action)
        self.recent_menu = file_menu.addMenu("Open Recent")
        file_menu.addSeparator()
        file_menu.addAction(self.save_action)
        file_menu.addAction(self.rename_action)
        file_menu.addAction(self.close_action)
        file_menu.addSeparator()
        file_menu.addAction(action("Quit", self.close, "Ctrl+Q"))
        view_menu = self.view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(self.detach_action)
        self.menuBar().addAction(self.settings_action)
        help_menu = self.help_menu = self.menuBar().addMenu("&Help")
        help_menu.addAction(action("About LiNaK Studio", self.about))
        # Retain both menu wrappers and their actions. Some Qt bindings give
        # temporary menuAction wrappers ownership when menus are inspected.
        self._menu_actions = [menu.menuAction() for menu in (file_menu, view_menu, help_menu)]
        self.addAction(action("Next Tab", self.next_tab, "Ctrl+Tab"))
        self.addAction(action("Previous Tab", lambda: self.next_tab(-1), "Ctrl+Shift+Tab"))

    def show_warning(self, message: str) -> None:
        self.warning_label.setText(message)
        self.warning.show()

    def _settings_operation(self, callback) -> None:
        try:
            callback()
        except OSError as exc:
            self.show_warning(str(exc))

    def refresh_recents(self) -> None:
        self.recent_menu.clear()
        paths = self.preferences.recents()
        preferences = self.preferences.load()
        self.home.set_recents(
            paths, show=preferences.show_recent_files, full_paths=preferences.recent_paths == "full"
        )
        for path in paths:
            recent = self.recent_menu.addAction(Path(path).name)
            recent.setToolTip(path)
            recent.triggered.connect(lambda checked=False, p=path: self.open_paths([p]))
        self.recent_menu.setEnabled(bool(paths))
        if paths:
            self.recent_menu.addSeparator()
            self.recent_menu.addAction("Clear History", self.clear_recents)

    def remove_recent(self, path: str) -> None:
        self._settings_operation(lambda: self.preferences.remove_recent(path))
        self.refresh_recents()

    def clear_recents(self) -> None:
        self._settings_operation(self.preferences.clear_recents)
        self.refresh_recents()

    def choose_files(self) -> None:
        directory, warning = self.preferences.opening_directory()
        if warning:
            self.show_warning(warning)
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open LiNaK Files",
            directory,
            "LiNaK files (*.h5 *.hdf5)",
        )
        if paths:
            self._settings_operation(
                lambda: self.preferences.set_last_directory(str(Path(paths[0]).parent))
            )
            self.open_paths(paths)

    def open_paths(self, paths) -> None:
        self.open_requests([OpenRequest.from_paths([path]) for path in paths])

    def open_requests(self, requests: list[OpenRequest]) -> None:
        for request in requests:
            missing = [path for path in request.paths if not Path(path).is_file()]
            if missing:
                self.show_warning("File not found: " + "\n".join(missing))
                continue
            keys = tuple(path_key(p) for p in request.paths)
            existing = next(
                (
                    tab
                    for tab in self.results.values()
                    if tuple(path_key(p) for p in tab.paths) == keys
                ),
                None,
            )
            if existing is not None:
                self.tabs.setCurrentWidget(existing.panel)
                continue
            defaults = self.preferences.load().plot_defaults()
            parameters = dict(
                title="LiNaK Studio",
                initial_settings={},
                on_preview=lambda settings: None,
                on_save=lambda name, settings: "",
                session_loader=lambda r=request, d=defaults: prepare_document_session(r, d),
                startup_sources=request.paths,
            )
            self.add_panel(parameters, paths=request.paths, request=request)

    def add_panel(self, parameters, *, paths=(), request=None):
        panel: Any
        parameters = dict(parameters)
        parameters.setdefault(
            "on_choose_export_path",
            lambda kind, settings: choose_export_path(
                panel, self.preferences, paths, kind, settings, warning=self.show_warning
            ),
        )
        parameters.setdefault(
            "on_export_success",
            lambda path: self._settings_operation(lambda: self.preferences.record_export(path)),
        )
        parameters.setdefault(
            "on_application_defaults", lambda: self.preferences.load().plot_defaults()
        )
        panel = create_plot_settings_panel(
            **parameters,
            parent=self.tabs,
            embedded=True,
            render_coordinator=self.render_coordinator,
        )
        label = Path(paths[0]).name if paths else str(parameters.get("title", "Plot"))
        if len(paths) > 1:
            label = f"{label} +{len(paths) - 1}"
        self.results[panel] = ResultTab(panel, tuple(paths), label, request)
        index = self.tabs.addTab(panel, label + (" · Loading" if not panel._session_ready else ""))
        self.tabs.setTabToolTip(index, "\n".join(paths) or label)
        panel.close_requested.connect(lambda p=panel: self.close_panel(p))
        panel.state_changed.connect(lambda p=panel: self.update_tab(p))
        panel.session_ready.connect(lambda p=panel: self._panel_ready(p))
        panel.document_ready.connect(lambda source, p=panel: self._install_trajectory(p, source))
        self.tabs.setCurrentWidget(panel)
        if panel._session_ready:
            self._panel_ready(panel)
        elif self._painted:
            QTimer.singleShot(0, self._start_pending_panels)
        return panel

    def _install_trajectory(self, placeholder, source):
        from .trajectory_view import TrajectoryPanel

        tab = self.results.get(placeholder)
        if tab is None or self._shutting_down:
            source.discard()
            return
        index = self.tabs.indexOf(placeholder)
        selected = self.tabs.currentWidget() is placeholder
        panel = TrajectoryPanel(source, self.tabs)
        replacement = ResultTab(panel, tab.paths, tab.label, tab.request, TrajectoryDocument(panel))
        self.results[panel] = replacement
        self.tabs.insertTab(index, panel, tab.label)
        self.tabs.setTabToolTip(index, "\n".join(tab.paths))
        panel.state_changed.connect(lambda p=panel: self.update_tab(p))
        panel.close_requested.connect(lambda p=panel: self.close_panel(p))
        self._remove_panel(placeholder)
        if selected:
            self.tabs.setCurrentWidget(panel)
        self._panel_ready(panel)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self._painted:
            self._painted = True
            QTimer.singleShot(0, self._start_pending_panels)

    def _start_pending_panels(self) -> None:
        # Hidden tabs never receive a paint event of their own. Prepare them
        # once the application shell has painted, just like the visible tab.
        if self._painted and not self._shutting_down:
            for panel in list(self.results):
                self.results[panel].document.start()

    def _panel_ready(self, panel) -> None:
        tab = self.results.get(panel)
        if tab is None:
            return
        for path in tab.paths:
            self._settings_operation(lambda p=path: self.preferences.add_recent(p))
        self.refresh_recents()
        self.update_tab(panel)

    def update_tab(self, panel) -> None:
        tab = self.results.get(panel)
        if tab is None:
            return
        document = tab.document
        dirty = document.dirty
        suffix = " *" if dirty else ""
        if document.failed:
            suffix = " · Could not open"
        elif not document.ready:
            suffix = " · Loading"
        self.tabs.setTabText(self.tabs.indexOf(panel), tab.label + suffix)
        if self.tabs.currentWidget() is panel:
            self._update_actions()

    def _current_changed(self, *_args) -> None:
        if not hasattr(self, "home"):
            return
        self.pages.setCurrentWidget(self.result_area if self.results else self.home)
        self._update_actions()
        panel = self.current_panel()
        if panel is not None:
            tab = self.results[panel]
            tab.document.activate()
            if tab.document.ready:
                for path in tab.paths:
                    self._settings_operation(lambda p=path: self.preferences.add_recent(p))
                self.refresh_recents()

    def _update_actions(self) -> None:
        panel = self.current_panel()
        document = self.results[panel].document if panel is not None else None
        self.save_action.setEnabled(bool(document and document.can_save))
        self.close_action.setEnabled(panel is not None)
        tab = self.results.get(panel)
        self.rename_action.setEnabled(
            bool(document and document.ready and tab and len(tab.paths) == 1)
        )
        self.rename_action.setToolTip("Rename this file on disk. Available for single-file tabs.")
        self.detach_action.setEnabled(bool(document and document.can_detach))
        detached = document and document.detached
        self.detach_action.setText("Dock Preview" if detached else "Detach Preview")
        self.setWindowTitle(
            f"{self.results[panel].label} — LiNaK Studio" if panel is not None else "LiNaK Studio"
        )

    def current_panel(self):
        current = self.tabs.currentWidget()
        return current if current in self.results else None

    def save_current(self) -> None:
        panel = self.current_panel()
        if (
            panel is not None
            and self.results[panel].document.ready
            and self.results[panel].document.supports_save
        ):
            self.results[panel].document.save()
            self.update_tab(panel)

    def toggle_detach(self) -> None:
        panel = self.current_panel()
        if panel is not None and self.results[panel].document.can_detach:
            self.results[panel].document.detach()
            self._update_actions()

    def rename_current(self) -> None:
        panel = self.current_panel()
        tab = self.results.get(panel)
        if tab is None or not tab.document.ready or len(tab.paths) != 1:
            return
        original = Path(tab.paths[0])
        if any(
            other is not tab and any(path_key(path) == path_key(original) for path in other.paths)
            for other in self.results.values()
        ):
            self.show_warning("Close other tabs using this file before renaming it.")
            return
        parts = split_analysis_hdf5_name(original.name)
        if parts is None:
            base, ending = original.stem, original.suffix
        else:
            base, analysis, suffix = parts
            ending = f".{analysis}{suffix}"
        name, accepted = QInputDialog.getText(
            self,
            "Rename File",
            f"New file name (the ending {ending} is fixed):",
            text=base,
        )
        if not accepted:
            return
        name = name.strip()
        if (
            not name
            or name in {".", ".."}
            or any(char in name for char in '/\\<>:"|?*')
            or any(ord(char) < 32 for char in name)
            or name.endswith((".", " "))
        ):
            self.show_warning(
                f"Enter a valid file name. The file ending {ending} is added automatically."
            )
            return
        name += ending
        if name == original.name:
            return
        target = original.with_name(name)
        if target.exists() and path_key(target) != path_key(original):
            self.show_warning(f"A file named '{name}' already exists. Choose another name.")
            return
        # Sessions contain callbacks bound to their original source path. Reopen
        # after renaming so previews, profile saves, and exports all use the new
        # path, rather than just changing the tab's visible label.
        if not tab.document.confirm_close():
            return
        index = self.tabs.indexOf(panel)
        options = dict(tab.request.options) if tab.request else {}
        if options.get("settings_source") == str(original):
            options["settings_source"] = str(target)
        self._remove_panel(panel)
        try:
            original.rename(target)
        except OSError as error:
            self.show_warning(f"Could not rename '{original.name}': {error}")
            self.open_requests([tab.request or OpenRequest.from_paths([original])])
        else:
            self._settings_operation(lambda: self.preferences.remove_recent(str(original)))
            self.open_requests([OpenRequest((str(target),), options)])
        replacement = self.current_panel()
        if replacement is not None:
            self.tabs.tabBar().moveTab(self.tabs.indexOf(replacement), index)
        self.refresh_recents()

    def next_tab(self, direction=1) -> None:
        if self.tabs.count():
            self.tabs.setCurrentIndex((self.tabs.currentIndex() + direction) % self.tabs.count())

    def close_current(self) -> None:
        panel = self.current_panel()
        if panel is not None:
            self.close_panel(panel)

    def close_tab(self, index: int) -> None:
        panel = self.tabs.widget(index)
        if panel in self.results:
            self.close_panel(panel)

    def close_panel(self, panel) -> bool:
        if panel not in self.results or not self.results[panel].document.confirm_close():
            return False
        self._startup_failed = self._startup_failed or self.results[panel].document.failed
        self._remove_panel(panel)
        if not self.results:
            self.pages.setCurrentWidget(self.home)
            if self.exit_when_empty:
                self.close()
        return True

    def _remove_panel(self, panel) -> None:
        tab = self.results.pop(panel, None)
        if tab is not None:
            tab.document.dispose()
        self.tabs.removeTab(self.tabs.indexOf(panel))
        panel.hide()
        panel.deleteLater()

    def open_settings(self) -> None:
        dialog = PreferencesDialog(self.preferences.load(), self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._settings_operation(lambda: self.preferences.save(dialog.preferences()))
            self.refresh_recents()

    def about(self) -> None:
        QMessageBox.about(
            self,
            "About LiNaK Studio",
            f"<b>LiNaK Studio {__version__}</b><p>Explore and publish your molecular dynamics results.</p><p>Apache-2.0 · R.S. Kort</p>",
        )

    def show_restored(self) -> None:
        geometry = self.preferences.settings.value("window/geometry")
        if (
            self.preferences.load().remember_window
            and isinstance(geometry, QByteArray)
            and self.restoreGeometry(geometry)
        ):
            if not any(
                screen.availableGeometry().intersects(self.frameGeometry())
                for screen in QApplication.screens()
            ):
                screen = QApplication.primaryScreen()
                if screen is not None:
                    self.setGeometry(screen.availableGeometry().adjusted(40, 40, -40, -40))
            self.show()
        else:
            self.showMaximized()

    def activate(self, requests: list[OpenRequest]) -> None:
        if self.isMinimized():
            self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()
        self.open_requests(requests)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls() and all(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self.open_paths([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])
        event.acceptProposedAction()

    def closeEvent(self, event: QCloseEvent) -> None:
        panels = [
            self.tabs.widget(i)
            for i in range(self.tabs.count())
            if self.tabs.widget(i) in self.results
        ]
        for panel in panels:
            self.tabs.setCurrentWidget(panel)
            if not self.results[panel].document.confirm_close():
                event.ignore()
                return
        self._shutting_down = True
        if self.preferences.load().remember_window:
            self.preferences.settings.setValue("window/geometry", self.saveGeometry())
        self._settings_operation(self.preferences.sync)
        for panel in panels:
            self._startup_failed = self._startup_failed or self.results[panel].document.failed
            self._remove_panel(panel)
        event.accept()


def _configure_desktop_logging() -> None:
    logger = logging.getLogger("linak")
    if any(handler.get_name() == "linak-desktop" for handler in logger.handlers):
        return
    override = os.environ.get("LINAK_STUDIO_LOG_DIRECTORY")
    folder = (
        Path(override)
        if override
        else (
            Path(
                QStandardPaths.writableLocation(
                    QStandardPaths.StandardLocation.AppLocalDataLocation
                )
            )
            / "logs"
        )
    )
    try:
        folder.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            folder / "studio.log", maxBytes=1024 * 1024, backupCount=2, encoding="utf-8"
        )
    except OSError:
        return
    handler.set_name("linak-desktop")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
    if logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)


def launch_studio(*, requests=None, paths=(), panel_parameters=None, exit_when_empty=False) -> int:
    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("LiNaK")
    app.setApplicationName("LiNaK Studio")
    app.setApplicationVersion(__version__)
    app.setWindowIcon(application_icon())
    initial = list(requests or []) + [OpenRequest.from_paths([p]) for p in paths]
    running = getattr(app, "_linak_studio_window", None)
    if running is not None and not running._shutting_down:
        running.activate(initial)
        if panel_parameters is not None:
            running.add_panel(panel_parameters)
        return 0
    _configure_desktop_logging()
    instance = StudioInstance()
    if panel_parameters is None:
        try:
            if not instance.acquire_or_forward(initial):
                return 0
        except (OSError, ValueError) as exc:
            QMessageBox.warning(None, "Could not open LiNaK Studio", str(exc))
            return 1
    window = StudioWindow(exit_when_empty=exit_when_empty)
    app._linak_studio_window = window
    instance.received.connect(window.activate)
    try:
        window.show_restored()
        if panel_parameters is not None:
            window.add_panel(
                panel_parameters, paths=tuple(panel_parameters.get("startup_sources", ()))
            )
        # Paint the shell before opening files or starting HDF5 preparation.
        QTimer.singleShot(0, lambda: window.open_requests(initial))
        report = os.environ.get("LINAK_STUDIO_SMOKE_REPORT")
        if report:
            from .smoke_probe import start_probe

            start_probe(window, Path(report))
        app.exec()
        return 1 if window._startup_failed else 0
    finally:
        for panel in list(window.results):
            window._remove_panel(panel)
        instance.close()
        app._linak_studio_window = None
        window.hide()
        window.deleteLater()


def main(argv: list[str] | None = None) -> int:
    """Windowed executable entry point; arguments are computed result paths."""
    # Third-party libraries can print diagnostics even without a console.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    return launch_studio(paths=list(sys.argv[1:] if argv is None else argv))
