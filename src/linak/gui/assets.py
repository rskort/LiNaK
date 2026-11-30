"""Application branding shared by source, wheel, and portable builds."""

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QFont, QFontDatabase, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from ..plot.plot_gui import _resolve_asset_path


def ensure_application_font() -> None:
    """Keep text readable when Qt cannot enumerate the host's native fonts."""
    if QFontDatabase.families():
        return
    from pathlib import Path

    from matplotlib import get_data_path
    from PySide6.QtWidgets import QApplication

    font = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    identifier = QFontDatabase.addApplicationFont(str(font))
    families = QFontDatabase.applicationFontFamilies(identifier)
    if families:
        QApplication.setFont(QFont(families[0], 10))


def application_icon(*, light_background: bool = False) -> QIcon:
    path = _resolve_asset_path("logo_simple.svg")
    if light_background:
        # The original mark has white lettering for dark icon backgrounds.
        # Keep that lettering legible on the light start screen.
        renderer = QSvgRenderer(QByteArray(path.read_bytes().replace(b"#FFFFFF", b"#002060")))
    else:
        renderer = QSvgRenderer(str(path))
    icon = QIcon()
    if not renderer.isValid():
        return icon
    for size in (16, 24, 32, 48, 64, 128, 256):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        bounds = renderer.viewBoxF()
        scale = min((size - 2) / bounds.width(), (size - 2) / bounds.height())
        painter.translate((size - bounds.width() * scale) / 2, (size - bounds.height() * scale) / 2)
        painter.scale(scale, scale)
        renderer.render(painter, bounds)
        painter.end()
        icon.addPixmap(pixmap)
    return icon
