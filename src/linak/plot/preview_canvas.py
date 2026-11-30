"""Qt canvas that reports errors from deferred draws to the plotting GUI."""

from collections.abc import Callable
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from .render_coordinator import defer_during_render


class PlotPreviewCanvas(FigureCanvasQTAgg):
    def __init__(
        self, figure, *, on_error: Callable[[Exception], None], on_recovered: Callable[[], None]
    ):
        self._on_draw_error = on_error
        self._on_draw_recovered = on_recovered
        self._draw_failed = False
        self._closing = False
        self._backgrounds: Any = None
        super().__init__(figure)

    def shutdown(self):
        """Cancel deferred draws before the Qt widget is removed."""
        self._closing = True
        self._backgrounds = None

    def replace_figure(self, figure):
        """Keep the Qt widget and its toolbar when a new numerical view arrives."""
        self.figure = figure
        figure.set_canvas(self)
        self._backgrounds = None

    @defer_during_render
    def draw_incremental(self):
        """Blit an unchanged axes background; layout changes use the full draw."""
        if self._backgrounds is None or self._backgrounds[0] != self._layout_key():
            self.draw_idle()
            return
        try:
            self.restore_region(self._backgrounds[1])
            for ax, artists in self._backgrounds[2]:
                for artist in artists:
                    ax.draw_artist(artist)
            self.blit(self.figure.bbox)
            from matplotlib.backend_bases import DrawEvent

            self.callbacks.process("draw_event", DrawEvent("draw_event", self, self.get_renderer()))
        except Exception as exc:
            self._backgrounds = None
            self._on_draw_error(exc)

    def _layout_key(self):
        return (
            self.figure.dpi,
            tuple(self.figure.bbox.bounds),
            tuple(
                (
                    tuple(ax.bbox.bounds),
                    tuple(ax.get_xlim()),
                    tuple(ax.get_ylim()),
                    ax.get_xscale(),
                    ax.get_yscale(),
                    tuple((id(artist), artist.get_visible()) for artist in ax.get_children()),
                )
                for ax in self.figure.axes
            ),
        )

    @defer_during_render
    def draw(self):
        # Qt's draw_idle executes later, outside the GUI caller's try/except.
        from .preview_data import HeatmapComposite, ViewportLine

        foreground = []
        animated = []
        for ax in self.figure.axes:
            dynamic = [
                artist
                for artist in ax.get_children()
                if isinstance(artist, (HeatmapComposite, ViewportLine))
            ]
            if not dynamic:
                continue
            zorder = min(artist.get_zorder() for artist in dynamic)
            artists = sorted(
                (
                    artist
                    for artist in ax.get_children()
                    if artist is not ax.patch and artist.get_zorder() >= zorder
                ),
                key=lambda artist: artist.get_zorder(),
            )
            # AxesImage is intentionally included by Matplotlib even when
            # animated. Such mixed/custom scenes use the regular draw path.
            from matplotlib.image import AxesImage

            if any(isinstance(artist, AxesImage) for artist in artists):
                continue
            foreground.append((ax, artists))
            for artist in artists:
                animated.append((artist, artist.get_animated()))
                artist.set_animated(True)
        try:
            super().draw()
            background = self.copy_from_bbox(self.figure.bbox) if foreground else None
            for ax, artists in foreground:
                for artist in artists:
                    ax.draw_artist(artist)
            self._backgrounds = (self._layout_key(), background, foreground) if foreground else None
        except Exception as exc:
            self._draw_failed = True
            self._on_draw_error(exc)
        else:
            if self._draw_failed:
                self._draw_failed = False
                self._on_draw_recovered()
        finally:
            for artist, previous in animated:
                artist.set_animated(previous)
