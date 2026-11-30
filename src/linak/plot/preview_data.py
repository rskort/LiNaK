"""Resolution-aware presentation of immutable scientific arrays.

The context is local to a render worker.  Absent a context, plotting and export
retain their original full-detail behavior.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import Any

import numpy as np
from matplotlib.artist import Artist
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
from scipy.sparse import csr_matrix

from ..cancellation import check_cancelled


@dataclass(frozen=True)
class PreviewRenderContext:
    width: int = 800
    height: int = 600
    device_pixel_ratio: float = 1.0

    def __post_init__(self):
        if (
            self.width <= 0
            or self.height <= 0
            or not np.isfinite(self.device_pixel_ratio)
            or self.device_pixel_ratio <= 0
        ):
            raise ValueError("Preview dimensions and pixel ratio must be positive and finite.")


_CONTEXT: ContextVar[PreviewRenderContext | None] = ContextVar("linak_preview_render", default=None)
_ARRAY_CAPTURE: ContextVar[bool] = ContextVar("linak_array_capture", default=False)


def array_capture_enabled():
    return _ARRAY_CAPTURE.get() or preview_context() is not None


@contextmanager
def array_capture():
    """Capture full numerical export arrays without enabling preview reduction."""
    token = _ARRAY_CAPTURE.set(True)
    try:
        yield
    finally:
        _ARRAY_CAPTURE.reset(token)


def preview_context() -> PreviewRenderContext | None:
    return _CONTEXT.get()


def apply_preview_geometry(figure):
    """Use the requested viewport for the initial detached figure layout.

    Attached Qt canvases subsequently supply their actual physical axes bounds
    on every draw, including resizing and moves between monitors.
    """
    context = preview_context()
    if context is not None:
        width, height = figure.get_size_inches()
        figure.set_dpi(
            max(36.0, min(context.width / width, context.height / height))
            * context.device_pixel_ratio
        )


@contextmanager
def preview_rendering(context: PreviewRenderContext | None):
    token = _CONTEXT.set(context)
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def immutable_array(values: Any) -> np.ndarray:
    """Own a read-only array without changing the caller's write permission."""
    array = np.array(values, copy=True)
    array.flags.writeable = False
    return array


def cached_preview_preparation(function):
    """Cache only GUI-owned read-only inputs; mutable Python callers stay live."""

    @wraps(function)
    def prepare(**kwargs):
        if preview_context() is None:
            return function(**kwargs)
        from dataclasses import fields, is_dataclass
        from ..cache import PREVIEW_CACHE

        def token(value):
            if isinstance(value, np.ndarray):
                owner = value
                while isinstance(owner, np.ndarray):
                    if owner.flags.writeable:
                        raise TypeError("mutable array")
                    owner = owner.base
                return ("array", id(value))
            if is_dataclass(value):
                return (
                    "record",
                    tuple(
                        (field.name, token(getattr(value, field.name))) for field in fields(value)
                    ),
                )
            if isinstance(value, dict):
                return tuple((key, token(item)) for key, item in sorted(value.items()))
            if isinstance(value, (tuple, list)):
                return tuple(token(item) for item in value)
            return value

        try:
            key = (
                function.__name__,
                token({key: value for key, value in kwargs.items() if key != "labels"}),
            )
        except TypeError:
            return function(**kwargs)
        cached = PREVIEW_CACHE.get("preview.prepared", key)
        if cached is not None:
            check_cancelled()
            return cached[1]
        result = function(**kwargs)
        from ..analysis.orientation_cache import freeze_arrays

        # Inputs (including nested statistics) were checked above; freeze the
        # newly computed moments and uncertainty arrays as well as X/Y.
        freeze_arrays(result)
        check_cancelled()
        PREVIEW_CACHE.put("preview.prepared", key, (kwargs, result))
        return result

    return prepare


def envelope_indices(x, y, lower, upper, columns, *, log_x=False, log_y=False):
    """Ordered extrema, endpoints, and gap boundaries in each visible column.

    Nonmonotonic coordinates deliberately retain full detail. Search/clipping
    keeps zoom work proportional to visible samples, with one neighbor at each
    boundary so segments crossing the viewport are retained.
    """
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    if n < 2:
        return np.arange(n)
    finite_x = np.isfinite(x)
    if not np.all(finite_x) or np.any(np.diff(x) < 0):
        return np.arange(n)
    lower, upper = sorted((lower, upper))
    if log_x and lower <= 0:
        return np.arange(n)
    first = max(0, int(np.searchsorted(x, lower, side="left")) - 1)
    stop = min(n, int(np.searchsorted(x, upper, side="right")) + 1)
    xx, yy = x[first:stop], y[first:stop]
    columns = max(1, int(columns))
    if len(xx) <= 4 * columns or upper <= lower:
        return np.arange(first, stop)
    if log_x:
        coordinate = np.log10(np.maximum(xx, np.finfo(float).tiny))
        lo, hi = np.log10([lower, upper])
    else:
        coordinate, lo, hi = xx, lower, upper
    bins = np.clip(((coordinate - lo) * columns / (hi - lo)).astype(np.int64), 0, columns - 1)
    starts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1]
    ends = np.r_[starts[1:], len(xx)]
    valid = np.isfinite(yy) & ((yy > 0) if log_y else True)
    # Vector reductions find the extrema; ties select the first input sample.
    lows = np.minimum.reduceat(np.where(valid, yy, np.inf), starts)
    highs = np.maximum.reduceat(np.where(valid, yy, -np.inf), starts)
    owners = np.repeat(np.arange(len(starts)), ends - starts)
    indices = np.arange(len(xx))
    minima = np.full(len(starts), len(xx), dtype=np.int64)
    maxima = minima.copy()
    keep = valid & (yy == lows[owners])
    np.minimum.at(minima, owners[keep], indices[keep])
    keep = valid & (yy == highs[owners])
    np.minimum.at(maxima, owners[keep], indices[keep])
    gaps = np.flatnonzero(~valid)
    # One sentinel per gap plus its adjacent finite endpoints prevents bridges.
    gap_edges = gaps[np.r_[True, np.diff(gaps) > 1]] if gaps.size else gaps
    gap_ends = gaps[np.r_[np.diff(gaps) > 1, True]] if gaps.size else gaps
    selected = np.unique(
        np.r_[starts, ends - 1, minima, maxima, gap_edges, gap_edges - 1, gap_ends, gap_ends + 1]
    )
    return selected[(selected >= 0) & (selected < len(xx))] + first


class ViewportLine(Line2D):
    """Full scientific coordinates, with a small disposable path for drawing."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._display_line = Line2D([], [])
        self._display_key = None
        self._display_indices = None

    def _prepare_display_line(self):
        ax = self.axes
        x, y = self.get_data(orig=False)
        # Custom transforms, steps and markevery have semantics tied to the
        # original vertices; preserve those until a matching reducer exists.
        if (
            ax is None
            or self.get_transform() != ax.transData
            or ax.get_xscale() not in {"linear", "log"}
            or ax.get_yscale() not in {"linear", "log"}
            or self.get_drawstyle() != "default"
            or self.get_markevery() is not None
        ):
            return None
        key = (
            id(self._xorig),
            id(self._yorig),
            tuple(ax.get_xlim()),
            ax.get_xscale(),
            ax.get_yscale(),
            int(ax.bbox.width),
        )
        if key != self._display_key:
            lower, upper = ax.get_xlim()
            self._display_indices = envelope_indices(
                x,
                y,
                lower,
                upper,
                int(ax.bbox.width),
                log_x=ax.get_xscale() == "log",
                log_y=ax.get_yscale() == "log",
            )
            self._display_key = key
        child = self._display_line
        child.update_from(self)
        child.set_figure(self.figure)
        child.axes = ax
        child.set_data(x[self._display_indices], y[self._display_indices])
        return child

    def draw(self, renderer):
        if not self.get_visible():
            return
        if getattr(self.figure, "_linak_full_detail_render", False):
            return super().draw(renderer)
        child = self._prepare_display_line()
        if child is None:
            return super().draw(renderer)
        child.draw(renderer)
        self.stale = False


def bound_preview_legend(legend):
    """Use the displayed envelopes during automatic legend collision testing.

    Keep Line2D's public data/path intact for autoscaling, picking, relim, and
    export. The path substitution is confined to the synchronous legend query
    on the same figure's render thread, and always unwinds on an error.
    """
    if legend is None or not any(isinstance(line, ViewportLine) for line in legend.axes.lines):
        return
    original = legend._auto_legend_data

    def auto_data(*args, **kwargs):
        paths = []
        if not getattr(legend.figure, "_linak_full_detail_render", False):
            for line in legend.axes.lines:
                if isinstance(line, ViewportLine):
                    display = line._prepare_display_line()
                    if display is not None:
                        paths.append((line, line._path))
                        line._path = display.get_path()
        try:
            return original(*args, **kwargs)
        finally:
            for line, path in paths:
                line._path = path

    legend._auto_legend_data = auto_data


def plot_line(ax, x, y, **kwargs):
    if preview_context() is None:
        return ax.plot(x, y, **kwargs)
    line = ViewportLine(x, y, **kwargs)
    ax.add_line(line)
    ax._request_autoscale_view()
    return [line]


def overlap_operator(source, target):
    """Sparse physical overlaps of intervals; O(source bins + target bins)."""
    source, target = np.asarray(source), np.asarray(target)
    lo = np.maximum(target[:-1], source[0])
    hi = np.minimum(target[1:], source[-1])
    first = np.clip(np.searchsorted(source, lo, side="right") - 1, 0, len(source) - 1)
    stop = np.clip(np.searchsorted(source, hi, side="left"), 0, len(source) - 1)
    counts = np.where(hi > lo, np.maximum(stop - first, 0), 0)
    rows = np.repeat(np.arange(len(counts)), counts)
    columns = (
        np.repeat(first, counts)
        + np.arange(int(counts.sum()))
        - np.repeat(np.cumsum(counts) - counts, counts)
    )
    weights = np.maximum(
        0,
        np.minimum(target[rows + 1], source[columns + 1])
        - np.maximum(target[rows], source[columns]),
    )
    return csr_matrix((weights, (rows, columns)), shape=(len(target) - 1, len(source) - 1))


def reduce_field(values, x_edges, y_edges, target_x, target_y, *, moments=None):
    """Physical-area averages and coverage, or pooled moments/counts.

    Zero is valid data; missing values contribute neither area nor opacity.
    """
    wx, wy = overlap_operator(x_edges, target_x), overlap_operator(y_edges, target_y)
    values = np.ma.asarray(values, dtype=float).filled(np.nan)
    valid = np.isfinite(values)

    def apply(array):
        return (wy @ (wx @ array).T).T

    area = apply(valid.astype(float))
    total_area = np.diff(target_x)[:, None] * np.diff(target_y)[None, :]
    coverage = np.divide(area, total_area, out=np.zeros_like(area), where=total_area > 0)
    if moments is None:
        numerator, denominator = apply(np.where(valid, values, 0.0)), area
    else:
        # Stored moments are extensive per original bin: convert to spatial
        # densities before the conservative overlap transfer.
        source_area = np.diff(x_edges)[:, None] * np.diff(y_edges)[None, :]
        numerator = apply(np.where(valid, moments[0] / source_area, 0.0))
        denominator = apply(np.where(valid, moments[1] / source_area, 0.0))
    reduced = np.divide(
        numerator, denominator, out=np.full_like(area, np.nan), where=denominator > 0
    )
    return reduced, np.clip(coverage, 0, 1)


class HeatmapComposite(Artist):
    """One pixel-sized RGBA image for any number of quantitative layers."""

    def __init__(self, ax):
        super().__init__()
        self.axes = ax
        self.layers: list[dict[str, Any]] = []
        self._reductions: dict[Any, Any] = {}
        self._mapped_fields: dict[Any, Any] = {}
        self._image = AxesImage(
            ax,
            origin="lower",
            extent=(0, 1, 0, 1),
            transform=ax.transAxes,
            interpolation="nearest",
            resample=False,
        )
        self._image.set_figure(ax.figure)
        self._image.set_clip_path(ax.patch)
        self._rgba_key = None
        self.set_zorder(1)
        ax.add_artist(self)

    def draw(self, renderer):
        if not self.get_visible():
            return
        ax = self.axes
        width, height = max(1, int(ax.bbox.width)), max(1, int(ax.bbox.height))
        if (
            getattr(ax.figure, "_linak_full_detail_render", False)
            or ax.get_xscale() not in {"linear", "log"}
            or ax.get_yscale() not in {"linear", "log"}
        ):
            return self._draw_full(renderer)
        bounds = (*ax.get_xlim(), *ax.get_ylim())
        rgba_key = (
            bounds,
            width,
            height,
            ax.get_xscale(),
            ax.get_yscale(),
            tuple(
                (
                    id(layer["values"]),
                    id(layer["artist"].get_cmap()),
                    id(layer["artist"].norm),
                    layer["artist"].norm.vmin,
                    layer["artist"].norm.vmax,
                    layer["artist"].get_alpha(),
                    layer["artist"].get_visible(),
                    layer["artist"].get_zorder(),
                    layer.get("mask_nonpositive", True),
                    layer.get("heatmap", {}).get("render_mode"),
                )
                for layer in self.layers
            ),
        )
        if rgba_key == self._rgba_key:
            self._image.draw(renderer)
            return
        xe = (
            ax.xaxis.get_transform()
            .inverted()
            .transform(np.linspace(*ax.xaxis.get_transform().transform(ax.get_xlim()), width + 1))
        )
        ye = (
            ax.yaxis.get_transform()
            .inverted()
            .transform(np.linspace(*ax.yaxis.get_transform().transform(ax.get_ylim()), height + 1))
        )
        reverse_x, reverse_y = xe[0] > xe[-1], ye[0] > ye[-1]
        if reverse_x:
            xe = xe[::-1]
        if reverse_y:
            ye = ye[::-1]
        rgba = np.zeros((4, width, height), dtype=np.float32)
        keys = set()
        mapped_keys = set()
        for layer in sorted(self.layers, key=lambda item: item["artist"].get_zorder()):
            check_cancelled()
            artist = layer["artist"]
            if not artist.get_visible():
                continue
            source = layer["values"]
            key = (
                id(source),
                id(layer["x_edges"]),
                id(layer["y_edges"]),
                id(layer.get("preview_moments")),
                layer.get("mask_nonpositive", True),
                bounds,
                width,
                height,
                ax.get_xscale(),
                ax.get_yscale(),
            )
            keys.add(key)
            reduced = self._reductions.get(key)
            if reduced is None:
                moments = layer.get("preview_moments")
                if isinstance(moments, dict) and moments:
                    sides = [
                        reduce_field(
                            source, layer["x_edges"], layer["y_edges"], xe, ye, moments=pair
                        )
                        for pair in moments.values()
                    ]
                    arrays = np.array([side[0] for side in sides])
                    valid = np.isfinite(arrays)
                    values = np.divide(
                        np.nansum(arrays, axis=0),
                        valid.sum(axis=0),
                        out=np.full(arrays.shape[1:], np.nan),
                        where=valid.sum(axis=0) > 0,
                    )
                    coverage = np.maximum.reduce([side[1] for side in sides])
                    if layer.get("preview_density") is not None:
                        density, _ = reduce_field(
                            layer["preview_density"], layer["x_edges"], layer["y_edges"], xe, ye
                        )
                        values *= density
                else:
                    values, coverage = reduce_field(
                        source, layer["x_edges"], layer["y_edges"], xe, ye, moments=moments
                    )
                if layer.get("mask_nonpositive", True):
                    values = np.where(values > 0, values, np.nan)
                reduced = values, coverage
                self._reductions[key] = reduced
            values, coverage = reduced
            mask_mode = layer.get("heatmap", {}).get("render_mode") == "mask"
            mapping_key = (
                key,
                id(artist.norm),
                artist.norm.vmin,
                artist.norm.vmax,
                None if mask_mode else id(artist.get_cmap()),
                mask_mode,
            )
            mapped_keys.add(mapping_key)
            mapped = self._mapped_fields.get(mapping_key)
            if mapped is None:
                if mask_mode:
                    scalar = np.ma.asarray(artist.norm(np.ma.masked_invalid(values)))
                    mapped = np.asarray(scalar.filled(0), dtype=np.float32)
                    mapped *= coverage
                else:
                    mapped = np.asarray(
                        artist.to_rgba(np.ma.masked_invalid(values)), dtype=np.float32
                    )
                    mapped[..., 3] *= coverage
                self._mapped_fields[mapping_key] = mapped
            if mask_mode:
                opacity = float(layer.get("alpha", 1.0))
                alpha = mapped * opacity
                rgb = np.asarray(to_rgba(layer["color"])[:3], dtype=np.float32)
            else:
                opacity = artist.get_alpha()
                alpha = mapped[..., 3] * (1.0 if opacity is None else opacity)
                rgb = mapped[..., :3]
            # Premultiplied source-over; unpremultiply once after all layers.
            inverse = 1 - alpha
            for channel in range(3):
                rgba[channel] *= inverse
                rgba[channel] += (rgb[channel] if mask_mode else rgb[..., channel]) * alpha
            rgba[3] *= inverse
            rgba[3] += alpha
        self._reductions = {key: self._reductions[key] for key in keys}
        self._mapped_fields = {key: self._mapped_fields[key] for key in mapped_keys}
        np.divide(rgba[:3], rgba[3:4], out=rgba[:3], where=rgba[3:4] > 0)
        if reverse_x:
            rgba = rgba[:, ::-1]
        if reverse_y:
            rgba = rgba[:, :, ::-1]
        self._image.set_data(
            np.ascontiguousarray(np.clip(rgba.transpose(2, 1, 0) * 255, 0, 255), dtype=np.uint8)
        )
        self._rgba_key = rgba_key
        self._image.draw(renderer)
        self.stale = False

    def _draw_full(self, renderer):
        from matplotlib.collections import QuadMesh

        for layer in sorted(self.layers, key=lambda item: item["artist"].get_zorder()):
            artist = layer["artist"]
            if not artist.get_visible():
                continue
            x, y = np.meshgrid(layer["x_edges"], layer["y_edges"])
            values = np.ma.masked_invalid(layer["values"])
            if layer.get("mask_nonpositive", True):
                values = np.ma.masked_less_equal(values, 0)
            mesh = QuadMesh(
                np.stack((x, y), axis=-1),
                shading="flat",
                cmap=artist.get_cmap(),
                norm=artist.norm,
                alpha=artist.get_alpha(),
            )
            mesh.set_array(values.T)
            mesh.set_transform(self.axes.transData)
            mesh.set_figure(self.axes.figure)
            mesh.set_clip_path(self.axes.patch)
            mesh.draw(renderer)


def raster_layer(ax, layer, *, cmap, norm, alpha, zorder):
    """Retain a ScalarMappable for independent colorbars and appearance edits."""
    composite = getattr(ax, "_linak_heatmap_composite", None)
    if composite is None:
        composite = ax._linak_heatmap_composite = HeatmapComposite(ax)
    mappable = AxesImage(ax, cmap=cmap, norm=norm, alpha=alpha)
    mappable.set_figure(ax.figure)
    mappable.set_array(np.ma.asarray(layer["values"]).T)
    mappable.set_zorder(zorder)
    layer["artist"] = mappable
    composite.layers.append(layer)
    ax.update_datalim(
        [(layer["x_edges"][0], layer["y_edges"][0]), (layer["x_edges"][-1], layer["y_edges"][-1])]
    )
    ax._request_autoscale_view()
    return mappable
