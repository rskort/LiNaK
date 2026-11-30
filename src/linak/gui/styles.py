"""Shared light styling for LiNaK GUI windows and widgets."""

from __future__ import annotations

from typing import Any

_LIGHT_COLORS: dict[str, str] = {
    "window_bg": "#eef3f8",
    "header_bg": "#f9fbfe",
    "panel_bg": "#fdfefe",
    "panel_elevated": "#ffffff",
    "card_bg": "#f8fafc",
    "input_bg": "#ffffff",
    "button_bg": "#f4f7fb",
    "button_hover": "#e9f0f8",
    "button_pressed": "#dbe6f2",
    "disabled_bg": "#eef2f6",
    "disabled_text": "#8190a3",
    "text": "#142033",
    "heading": "#0f1728",
    "muted_text": "#556274",
    "border": "#c8d3e0",
    "border_soft": "#d9e2ec",
    "input_border": "#bcc9d8",
    "accent": "#0f8f95",
    "accent_hover": "#0c7a80",
    "accent_text": "#f8feff",
    "accent_soft": "#d9f0f2",
    "nav_hover": "#edf4fa",
    "nav_selected": "#0f8f95",
    "nav_selected_border": "#0c7a80",
    "nav_selected_text": "#f8feff",
    "badge_bg": "#edf4fa",
    "badge_border": "#c3d1df",
    "badge_text": "#142033",
    "warning_bg": "#fff3d9",
    "warning_border": "#d8a94f",
    "warning_text": "#7c5400",
    "danger_bg": "#fde8ea",
    "danger_border": "#cc4f5a",
    "danger_text": "#7d1820",
    "success_bg": "#d8f3e9",
    "success_border": "#15946f",
    "success_text": "#053e31",
    "info_bg": "#d7f1f4",
    "info_border": "#087982",
    "info_text": "#082f34",
    "tooltip_bg": "#f8fbff",
    "tooltip_border": "#b7c6d8",
    "tooltip_text": "#102033",
    "placeholder_text": "#7b8797",
    "item_hover": "#edf4fa",
    "item_selected_bg": "#0f8f95",
    "item_selected_text": "#f8feff",
    "splitter": "#cad5e1",
    "scrollbar_track": "#edf2f7",
    "scrollbar_thumb": "#b9c5d4",
    "scrollbar_thumb_hover": "#95a6bb",
    "series_row_bg": "transparent",
    "series_row_text": "#142033",
    "series_row_disabled_text": "#6d7b8e",
    "series_row_selected_bg": "#cbecef",
    "series_row_selected_border": "#0c7a80",
    "series_row_selected_text": "#082f34",
    "series_row_button_hover": "#d8edf0",
    "series_row_swatch_bg": "#ffffff",
    "series_row_swatch_border": "#93a4b8",
    "series_badge_original_bg": "#e7edf5",
    "series_badge_original_border": "#9aacbf",
    "series_badge_original_text": "#23324a",
    "series_badge_copy_bg": "#fff0bd",
    "series_badge_copy_border": "#c6941f",
    "series_badge_copy_text": "#4f3600",
    "selected_card_bg": "#d7f1f4",
    "selected_card_border": "#087982",
}


def light_colors() -> dict[str, str]:
    """Return an independent copy of the fixed GUI colours."""
    return _LIGHT_COLORS.copy()


def apply_light_palette(widget: Any) -> None:
    """Give a GUI window and its owned dialogs explicit, system-independent colours."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QApplication

    colors = light_colors()
    palette = QPalette()
    roles = {
        "Window": "window_bg",
        "WindowText": "text",
        "Base": "input_bg",
        "AlternateBase": "card_bg",
        "Text": "text",
        "Button": "button_bg",
        "ButtonText": "text",
        "BrightText": "accent_text",
        "Highlight": "accent",
        "HighlightedText": "accent_text",
        "ToolTipBase": "tooltip_bg",
        "ToolTipText": "tooltip_text",
        "PlaceholderText": "placeholder_text",
        "Link": "accent",
        "LinkVisited": "accent_hover",
        "Light": "panel_elevated",
        "Midlight": "header_bg",
        "Mid": "border",
        "Dark": "border_soft",
        "Shadow": "muted_text",
    }
    for role, token in roles.items():
        palette.setColor(getattr(QPalette.ColorRole, role), QColor(colors[token]))
    for role in ("WindowText", "Text", "ButtonText", "PlaceholderText"):
        palette.setColor(
            QPalette.ColorGroup.Disabled,
            getattr(QPalette.ColorRole, role),
            QColor(colors["disabled_text"]),
        )
    for role in ("Base", "Button"):
        palette.setColor(
            QPalette.ColorGroup.Disabled,
            getattr(QPalette.ColorRole, role),
            QColor(colors["disabled_bg"]),
        )
    # Qt popups are top-level windows and use application defaults, not the parent palette.
    app = QApplication.instance()
    if app is not None:
        app.setPalette(palette)
    widget.setPalette(palette)
    widget.setAttribute(Qt.WidgetAttribute.WA_WindowPropagation, True)


def studio_stylesheet() -> str:
    c = light_colors()
    return (
        f"QMainWindow, QWidget#studioRoot, QWidget#studioHome, QWidget#studioStartBody {{ background: {c['window_bg']}; color: {c['text']}; }}"
        f"QWidget {{ font-family: 'Segoe UI', 'DejaVu Sans'; font-size: 10pt; color: {c['text']}; }}"
        f"QMenuBar {{ background: {c['panel_bg']}; border-bottom: 1px solid {c['border_soft']}; padding: 3px 4px; }}"
        f"QMenuBar::item {{ padding: 5px 10px; background: transparent; }}"
        f"QMenuBar::item:selected {{ background: {c['accent_soft']}; border-radius: 4px; }}"
        f"QTabWidget::pane {{ border: none; }}"
        f"QTabBar::tab {{ background: {c['window_bg']}; padding: 9px 16px; border: none; border-bottom: 2px solid transparent; }}"
        f"QTabBar::tab:selected {{ background: {c['panel_bg']}; border-bottom: 2px solid {c['accent']}; }}"
        f"QLabel#studioTitle {{ font-size: 32px; font-weight: 700; color: {c['heading']}; }}"
        f"QLabel#studioIntro {{ font-size: 15px; color: {c['muted_text']}; }}"
        f"QLabel#studioSectionTitle {{ font-size: 16px; font-weight: 600; color: {c['heading']}; }}"
        f"QLabel#studioMuted {{ color: {c['muted_text']}; font-size: 9pt; }}"
        f"QPushButton {{ border: 1px solid {c['border']}; border-radius: 6px; padding: 7px 12px; background: {c['button_bg']}; }}"
        f"QPushButton:hover {{ background: {c['button_hover']}; border-color: {c['accent']}; }}"
        f"QPushButton#studioPrimary {{ background: {c['accent']}; color: white; border: 1px solid {c['accent']}; padding: 12px 22px; font-weight: 600; }}"
        f"QPushButton#studioPrimary:hover {{ background: {c['accent_hover']}; }}"
        f"QPushButton:disabled {{ color: {c['disabled_text']}; background: {c['disabled_bg']}; }}"
        f"QListWidget {{ background: {c['input_bg']}; border: 1px solid {c['border_soft']}; border-radius: 8px; outline: none; }}"
        f"QListWidget#recentResults {{ padding: 4px; }}"
        f"QListWidget#settingsCategories {{ background: transparent; border: none; }}"
        f"QListWidget#settingsCategories::item {{ padding: 12px 14px; border-radius: 6px; margin-bottom: 3px; }}"
        f"QListWidget#settingsCategories::item:selected {{ background: {c['accent_soft']}; color: {c['text']}; }}"
        f"QListWidget#settingsCategories::item:hover {{ background: {c['item_hover']}; }}"
        f"QLabel#settingsTitle {{ font-size: 24px; font-weight: 600; color: {c['heading']}; }}"
        f"QLabel#settingsGroupTitle {{ font-weight: 600; padding-top: 8px; color: {c['heading']}; }}"
        f"QLabel#settingsError {{ color: {c['danger_text']}; padding: 6px; }}"
        f"QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: {c['input_bg']}; border: 1px solid {c['input_border']}; border-radius: 5px; padding: 5px; selection-background-color: {c['accent']}; }}"
        f"QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {c['accent']}; }}"
        f"QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ background: {c['disabled_bg']}; color: {c['disabled_text']}; }}"
        f"QFrame#studioWarning {{ border: 1px solid {c['warning_border']}; border-radius: 6px; background: {c['warning_bg']}; }}"
        f"QFrame#studioWarning QLabel {{ color: {c['warning_text']}; }}"
        f"QMenu {{ background: {c['panel_bg']}; border: 1px solid {c['border']}; }}"
        f"QMenu::item {{ padding: 7px 24px; }} QMenu::item:selected {{ background: {c['accent_soft']}; }}"
    )
