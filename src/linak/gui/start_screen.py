"""The empty Studio window, with one opening action and optional recent files."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QBoxLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from .styles import light_colors


class _RecentDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return QSize(200, 66)

    def paint(self, painter: QPainter, option, index):
        colors = light_colors()
        painter.save()
        rect = option.rect.adjusted(4, 3, -4, -3)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(
            QColor(
                colors["accent_soft"]
                if selected
                else colors["item_hover"]
                if hovered
                else colors["input_bg"]
            )
        )
        painter.drawRoundedRect(rect, 6, 6)
        icon = option.widget.style().standardIcon(QStyle.StandardPixmap.SP_FileIcon)
        icon.paint(painter, QRect(rect.left() + 12, rect.top() + 17, 24, 24))
        text_rect = rect.adjusted(48, 7, -14, -7)
        font = QFont(option.font)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(colors["text"]))
        name = Path(index.data(Qt.ItemDataRole.UserRole)).name
        painter.drawText(
            QRect(text_rect.left(), text_rect.top(), text_rect.width(), 23),
            Qt.AlignmentFlag.AlignVCenter,
            painter.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, text_rect.width()),
        )
        font.setWeight(QFont.Weight.Normal)
        font.setPointSizeF(max(8, option.font.pointSizeF() - 1))
        painter.setFont(font)
        painter.setPen(QColor(colors["muted_text"]))
        folder = index.data(Qt.ItemDataRole.UserRole + 1)
        painter.drawText(
            QRect(text_rect.left(), text_rect.top() + 24, text_rect.width(), 20),
            Qt.AlignmentFlag.AlignVCenter,
            painter.fontMetrics().elidedText(folder, Qt.TextElideMode.ElideLeft, text_rect.width()),
        )
        painter.restore()


class StartScreen(QScrollArea):
    open_requested = Signal()
    recent_requested = Signal(str)
    remove_requested = Signal(str)

    def __init__(self, icon: QIcon, parent=None):
        super().__init__(parent)
        self.setObjectName("studioStartScreen")
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        home = QWidget(self)
        home.setObjectName("studioHome")
        outer = QVBoxLayout(home)
        outer.setContentsMargins(32, 32, 32, 32)
        outer.addStretch(1)
        self.body = QWidget(home)
        self.body.setObjectName("studioStartBody")
        self.body.setMaximumWidth(1040)
        self.columns = QBoxLayout(QBoxLayout.Direction.LeftToRight, self.body)
        self.columns.setContentsMargins(0, 0, 0, 0)
        self.columns.setSpacing(56)
        intro = QWidget(self.body)
        intro.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        opening = QVBoxLayout(intro)
        opening.setContentsMargins(0, 8, 0, 8)
        opening.setSpacing(18)
        logo = QLabel(intro)
        logo.setPixmap(icon.pixmap(48, 48))
        opening.addWidget(logo)
        title = QLabel("LiNaK Studio", intro)
        title.setObjectName("studioTitle")
        opening.addWidget(title)
        note = QLabel("Open a trajectory or a computed result to explore your data.", intro)
        note.setObjectName("studioIntro")
        note.setWordWrap(True)
        opening.addWidget(note)
        open_row = QHBoxLayout()
        self.open_button = QPushButton("Open Results…", intro)
        self.open_button.setObjectName("studioPrimary")
        self.open_button.setToolTip("Open trajectories and computed HDF5 results (Ctrl+O)")
        self.open_button.setMinimumHeight(44)
        self.open_button.clicked.connect(self.open_requested)
        open_row.addWidget(self.open_button)
        open_row.addStretch()
        opening.addLayout(open_row)
        hint = QLabel("or drop LiNaK HDF5 files into this window", intro)
        hint.setObjectName("studioMuted")
        hint.setWordWrap(True)
        opening.addWidget(hint)
        opening.addStretch()
        self.columns.addWidget(intro, 4)
        self.recent_section = QWidget(self.body)
        recent = QVBoxLayout(self.recent_section)
        recent.setContentsMargins(0, 10, 0, 0)
        recent.setSpacing(14)
        heading = QLabel("Recent files", self.recent_section)
        heading.setObjectName("studioSectionTitle")
        recent.addWidget(heading)
        self.recent_list = QListWidget(self.recent_section)
        self.recent_list.setObjectName("recentResults")
        self.recent_list.setAccessibleName("Recent result files")
        self.recent_list.setItemDelegate(_RecentDelegate(self.recent_list))
        self.recent_list.setMouseTracking(True)
        self.recent_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.recent_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.recent_list.customContextMenuRequested.connect(self._context_menu)
        self.recent_list.itemClicked.connect(self._open_recent)
        self.recent_list.itemActivated.connect(self._open_recent)
        self.recent_list.addAction(self._remove_action())
        recent.addWidget(self.recent_list)
        self.columns.addWidget(self.recent_section, 6)
        centered = QHBoxLayout()
        centered.addStretch(1)
        centered.addWidget(self.body, 10)
        centered.addStretch(1)
        outer.addLayout(centered)
        outer.addStretch(2)
        self.setWidget(home)

    def _remove_action(self):
        from PySide6.QtGui import QAction

        action = QAction("Remove from Recent Files", self.recent_list)
        action.setShortcut(QKeySequence(Qt.Key.Key_Delete))
        action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        action.triggered.connect(self.remove_selected)
        return action

    def _context_menu(self, position):
        item = self.recent_list.itemAt(position)
        if item is None:
            return
        self.recent_list.setCurrentItem(item)
        menu = QMenu(self.recent_list)
        menu.addAction("Remove from Recent Files", self.remove_selected)
        menu.exec(self.recent_list.viewport().mapToGlobal(position))

    def remove_selected(self):
        item = self.recent_list.currentItem()
        if item is not None:
            self.remove_requested.emit(item.data(Qt.ItemDataRole.UserRole))

    def _open_recent(self, item):
        self.recent_requested.emit(item.data(Qt.ItemDataRole.UserRole))

    def set_recents(self, paths, *, show=True, full_paths=False):
        self.recent_list.clear()
        for path in paths:
            parent = (
                str(Path(path).parent)
                if full_paths
                else Path(path).parent.name or str(Path(path).parent)
            )
            item = QListWidgetItem(f"{Path(path).name}\n{parent}")
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setData(Qt.ItemDataRole.UserRole + 1, parent)
            item.setToolTip(path)
            self.recent_list.addItem(item)
        visible = show and bool(paths)
        self.recent_section.setVisible(visible)
        self.body.setMaximumWidth(1040 if visible else 480)
        self.recent_list.setFixedHeight(min(5, max(1, len(paths))) * 66 + 10)
        self._layout_columns()

    def _layout_columns(self):
        if hasattr(self, "columns"):
            vertical = self.viewport().width() < 880
            self.columns.setDirection(
                QBoxLayout.Direction.TopToBottom if vertical else QBoxLayout.Direction.LeftToRight
            )
            self.columns.setSpacing(32 if vertical else 56)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_columns()
