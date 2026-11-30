"""Density mask preparation and drawing, independent of the Qt controls."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, to_rgba
from matplotlib.patches import Rectangle


def density_mask_defaults() -> dict[str, Any]:
    return {
        "render_mode": "mask",
        "cmap": "turbo",
        "log_scale": False,
        "vmin": None,
        "vmax": None,
        "normalization": "raw",
        "factor": 1.0,
        "colorbar_enabled": False,
        "colorbar_label": None,
        "colorbar_label_size": None,
        "colorbar_tick_size": None,
        "colorbar_position": "right",
        "colorbar_pad": None,
        "colorbar_shrink": None,
        "colorbar_aspect": None,
    }


def validate_density_mask_options(options: Mapping[str, Any]) -> dict[str, Any]:
    config = {**density_mask_defaults(), **options}
    if config["render_mode"] not in {"mask", "colormap"}:
        raise ValueError("Rendering must be Species mask or Colormap.")
    if config["normalization"] not in {"raw", "peak", "integral", "factor"}:
        raise ValueError("Normalization must be raw, peak, integral, or factor.")
    for key in (
        "vmin",
        "vmax",
        "factor",
        "colorbar_pad",
        "colorbar_shrink",
        "colorbar_aspect",
        "colorbar_label_size",
        "colorbar_tick_size",
    ):
        if config[key] is not None:
            value = float(config[key])
            if not np.isfinite(value):
                raise ValueError(f"{key} must be finite.")
            config[key] = value
    if config["factor"] is None or config["factor"] <= 0:
        raise ValueError("Normalization factor must be positive.")
    for key in ("colorbar_label_size", "colorbar_tick_size", "colorbar_shrink", "colorbar_aspect"):
        if config[key] is not None and float(config[key]) <= 0:
            raise ValueError(f"{key} must be positive.")
    if config["colorbar_pad"] is not None and config["colorbar_pad"] < 0:
        raise ValueError("Colorbar padding must be nonnegative.")
    if config["colorbar_position"] not in {"right", "left", "top", "bottom"}:
        raise ValueError("Invalid colorbar position.")
    if (
        config["vmin"] is not None
        and config["vmax"] is not None
        and config["vmin"] >= config["vmax"]
    ):
        raise ValueError("Color minimum must be smaller than color maximum.")
    if config["log_scale"]:
        for key in ("vmin", "vmax"):
            if config[key] is not None and config[key] <= 0:
                raise ValueError("Logarithmic color limits must be positive.")
    if config["render_mode"] == "colormap":
        colormaps[str(config["cmap"])]
    return config


def _density_colormap(config, color, opacity):
    if config["render_mode"] == "mask":
        rgba = to_rgba(color)
        cmap = LinearSegmentedColormap.from_list(
            "density_mask", [(*rgba[:3], 0.0), (*rgba[:3], opacity)], N=1025
        )
    else:
        cmap = colormaps[str(config["cmap"])].copy()
    cmap.set_bad((0, 0, 0, 0))
    return cmap


def density_colorbar_label(layer):
    label = layer["heatmap"]["colorbar_label"]
    if label is None:
        label = f"{layer['series_label']}: {layer['value_label']}"
    if layer["heatmap"]["log_scale"]:
        if not np.any(np.isfinite(layer["values"]) & (layer["values"] > 0)):
            label += "\nNo positive density; log range is a placeholder"
        if layer["heatmap"]["render_mode"] == "colormap":
            label += "\nZero: lowest color (outside log scale)"
    return label


def validate_density_background(layers):
    backgrounds = [
        layer
        for layer in layers
        if (layer.get("heatmap") or {}).get("render_mode") == "colormap"
        and layer.get("enabled", True)
    ]
    if len(backgrounds) > 1:
        raise ValueError(
            "A density view supports one background colormap; use species masks above it."
        )


def prepare_density_mask(layer: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize quantitative data before constructing its color transfer function."""
    label = str(layer.get("series_label") or layer.get("species") or "Density")
    try:
        config = validate_density_mask_options(layer.get("heatmap") or {})
        x_edges = np.asarray(layer["x_edges"], dtype=float)
        y_edges = np.asarray(layer["y_edges"], dtype=float)
        source_values = layer.get("raw_values", layer["values"])
        raw_values = np.ma.asarray(source_values, dtype=float).filled(np.nan)
        if raw_values.flags.writeable:
            raw_values = raw_values.copy()
            raw_values.flags.writeable = False
        values = np.ma.asarray(layer["values"], dtype=float).filled(np.nan).copy()
        if (
            values.shape != (len(x_edges) - 1, len(y_edges) - 1)
            or not np.all(np.isfinite(x_edges))
            or not np.all(np.isfinite(y_edges))
            or np.any(np.diff(x_edges) <= 0)
            or np.any(np.diff(y_edges) <= 0)
        ):
            raise ValueError("Density values must match increasing, finite bin edges.")
        finite = np.isfinite(values)
        if np.any(values[finite] < 0):
            raise ValueError("Density values must be nonnegative.")
        positive = values[finite & (values > 0)]
        divisor = 1.0
        mode = config["normalization"]
        if mode == "peak" and positive.size:
            divisor = float(positive.max())
        elif mode == "integral":
            area = np.diff(x_edges)[:, None] * np.diff(y_edges)[None, :]
            integral = float(np.sum(np.where(finite, values, 0.0) * area))
            if integral > 0:
                divisor = integral
        values /= divisor
        if mode == "factor":
            values *= config["factor"]
        positive = values[np.isfinite(values) & (values > 0)]
        low = config["vmin"]
        high = config["vmax"]
        if not positive.size:
            if low is None and high is not None:
                low = high / 10.0 if config["log_scale"] else min(0.0, high - 1.0)
            if high is None and low is not None:
                high = low * 10.0 if config["log_scale"] else low + max(1.0, abs(low))
        if low is None:
            low = (
                float(positive.min())
                if config["log_scale"] and positive.size
                else (1.0 if config["log_scale"] else 0.0)
            )
        if high is None:
            high = (
                float(positive.max()) if positive.size else (10.0 if config["log_scale"] else 1.0)
            )
        if high < low:
            raise ValueError("Color maximum must be greater than the resolved minimum.")
        if high == low:
            if config["vmin"] is None:
                low = high / 10.0 if config["log_scale"] else high - max(1.0, abs(high))
            elif config["vmax"] is None:
                high = low * 10.0 if config["log_scale"] else low + max(1.0, abs(low))
        norm = (LogNorm if config["log_scale"] else Normalize)(vmin=low, vmax=high, clip=True)
        color = str(layer.get("color") or "#1f77b4")
        opacity = float(layer.get("alpha", 1.0))
        if not np.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError("Opacity must be between 0 and 1.")
        cmap = _density_colormap(config, color, opacity)
        mask_nonpositive = config["render_mode"] == "mask"
        masked = np.ma.masked_where(
            ~np.isfinite(values) | ((values <= 0) if mask_nonpositive else False), values
        )
        value_label = str(layer.get("value_label") or "Density")
        if mode == "peak":
            value_label = "Relative density (peak = 1)"
        elif mode == "integral":
            value_label = "Normalized density (A⁻²; spatial integral = 1)"
        elif mode == "factor":
            value_label += f" × {config['factor']:g}"
        values.flags.writeable = False
        return {
            **layer,
            "heatmap": config,
            "values": values,
            "raw_values": raw_values,
            "raw_value_label": layer.get("raw_value_label", layer.get("value_label", "Density")),
            "masked_values": masked,
            "mask_nonpositive": mask_nonpositive,
            "norm": norm,
            "cmap": cmap,
            "alpha": opacity,
            "color": color,
            "value_label": value_label,
            "normalization_divisor": divisor,
            "vmin": low,
            "vmax": high,
        }
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f"{label}: {error}") from error


def draw_density_masks(
    ax: Any, layers: list[dict[str, Any]], *, style: Any
) -> tuple[dict[str, dict[str, Any]], list[Any]]:
    from .preview_data import preview_context, raster_layer

    ax._linak_density_masks = True
    validate_density_background(layers)
    states = {}
    handles = []
    for index, layer in enumerate(layers):
        if layer.get("enabled") is False:
            continue
        prepared = prepare_density_mask(layer)
        config = prepared["heatmap"]
        alpha = None if config["render_mode"] == "mask" else prepared["alpha"]
        if preview_context() is not None:
            mesh = raster_layer(
                ax,
                prepared,
                cmap=prepared["cmap"],
                norm=prepared["norm"],
                alpha=alpha,
                zorder=1 if config["render_mode"] == "colormap" else 2 + index / (len(layers) + 1),
            )
        else:
            mesh = ax.pcolormesh(
                prepared["x_edges"],
                prepared["y_edges"],
                prepared["masked_values"].T,
                shading="flat",
                cmap=prepared["cmap"],
                norm=prepared["norm"],
                alpha=alpha,
                zorder=1 if config["render_mode"] == "colormap" else 2 + index / (len(layers) + 1),
            )
        colorbar = None
        if config["colorbar_enabled"]:
            options = {
                key.removeprefix("colorbar_"): config[key]
                for key in ("colorbar_pad", "colorbar_shrink", "colorbar_aspect")
                if config[key] is not None
            }
            label = density_colorbar_label(prepared)
            colorbar = ax.figure.colorbar(
                mesh, ax=ax, location=config["colorbar_position"], **options
            )
            colorbar.set_label(
                label,
                fontsize=config["colorbar_label_size"] or style.label_font_size,
                color=style.font_color,
            )
            colorbar.ax.tick_params(
                labelsize=config["colorbar_tick_size"] or style.tick_font_size,
                colors=style.font_color,
            )
        proxy = None
        if config["render_mode"] == "mask" and prepared.get("show_in_legend", True):
            proxy = Rectangle(
                (0, 0),
                0,
                0,
                facecolor=prepared["color"],
                label=prepared["series_label"],
                alpha=prepared["alpha"],
            )
            ax.add_artist(proxy)
            handles.append(proxy)
        states[str(prepared["series_id"])] = {
            **prepared,
            "artist": mesh,
            "colorbar": colorbar,
            "legend_proxy": proxy,
        }
    return states, handles


def update_density_masks(states, overrides, order, *, style):
    """Restyle retained meshes; validate every layer before changing the canvas.

    Colorbar layout changes need the normal figure layout pass. Numerical
    transforms always start with the cached raw field, never normalized data.
    """
    prepared_layers = {}
    layout_keys = (
        "colorbar_enabled",
        "colorbar_position",
        "colorbar_pad",
        "colorbar_shrink",
        "colorbar_aspect",
    )
    for series_id in order:
        override = overrides.get(series_id, {})
        previous = states.get(series_id)
        if previous is None:
            if override.get("enabled") is not False:
                return False
            continue
        config = validate_density_mask_options(override.get("heatmap") or {})
        layer = {
            **previous,
            **override,
            "alpha": override.get("alpha", 1.0),
            "series_label": override.get("label_override") or previous["series_label"],
            "enabled": override.get("enabled", True),
            "show_in_legend": override.get("show_in_legend", True),
            "heatmap": config,
        }
        numeric_keys = ("normalization", "factor", "log_scale", "vmin", "vmax", "render_mode")
        if all(config[key] == previous["heatmap"][key] for key in numeric_keys):
            prepared = layer
            opacity = float(prepared["alpha"])
            if not np.isfinite(opacity) or not 0 <= opacity <= 1:
                raise ValueError("Opacity must be between 0 and 1.")
            if (
                prepared["color"] != previous["color"]
                or opacity != previous["alpha"]
                or config["render_mode"] != previous["heatmap"]["render_mode"]
                or config["cmap"] != previous["heatmap"]["cmap"]
            ):
                prepared["cmap"] = _density_colormap(config, prepared["color"], opacity)
        else:
            prepared = prepare_density_mask(
                {
                    **layer,
                    "values": previous["raw_values"],
                    "value_label": previous["raw_value_label"],
                }
            )
        if any(prepared["heatmap"][key] != previous["heatmap"][key] for key in layout_keys):
            return False
        if config["render_mode"] != previous["heatmap"]["render_mode"]:
            return False
        if (
            config["render_mode"] == "mask"
            and prepared["show_in_legend"]
            and previous["legend_proxy"] is None
        ):
            return False
        prepared_layers[series_id] = prepared
    validate_density_background(list(prepared_layers.values()))
    for index, (series_id, prepared) in enumerate(prepared_layers.items()):
        mesh = prepared["artist"]
        config = prepared["heatmap"]
        previous = states[series_id]
        alpha = None if config["render_mode"] == "mask" else prepared["alpha"]
        if mesh.get_alpha() != alpha:
            mesh.set_alpha(alpha)
        if prepared["cmap"] is not previous["cmap"]:
            mesh.set_cmap(prepared["cmap"])
        if prepared["norm"] is not previous["norm"]:
            mesh.set_norm(prepared["norm"])
        if prepared["values"] is not previous["values"]:
            mesh.set_array(prepared["masked_values"].T)
        mesh.set_visible(prepared["enabled"])
        mesh.set_zorder(1 if config["render_mode"] == "colormap" else 2 + index / (len(order) + 1))
        proxy = prepared["legend_proxy"]
        if proxy is not None:
            proxy.set_facecolor(prepared["color"])
            proxy.set_alpha(prepared["alpha"])
            proxy.set_label(prepared["series_label"])
            proxy.set_visible(prepared["enabled"] and prepared["show_in_legend"])
        colorbar = prepared["colorbar"]
        if colorbar is not None:
            colorbar.ax.set_visible(prepared["enabled"])
            colorbar.update_normal(mesh)
            colorbar.set_label(
                density_colorbar_label(prepared),
                fontsize=config["colorbar_label_size"] or style.label_font_size,
                color=style.font_color,
            )
            colorbar.ax.tick_params(
                labelsize=config["colorbar_tick_size"] or style.tick_font_size,
                colors=style.font_color,
            )
        states[series_id] = prepared
    if states:
        composite = getattr(
            next(iter(states.values()))["artist"].axes, "_linak_heatmap_composite", None
        )
        if composite is not None:
            composite.layers = list(states.values())
            composite.stale = True
    return True
