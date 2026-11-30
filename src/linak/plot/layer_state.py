"""Consolidate saved visibility filters into the plotted layer state."""

from copy import deepcopy

from ..analysis.common import species_mapping_label


VISIBILITY_FILTERS = (
    "density_enabled_species",
    "position_enabled_species",
    "density_disabled_heatmap_sources",
)


def consolidate_layer_visibility(settings, analysis, descriptors=None):
    """Return current settings, preserving the effective visibility of old profiles.

    Catalogs must contain hidden sources too. Filters are consumed here, never
    retained as a second visibility system. Nested views inherit old global
    filters but keep their own explicit layer visibility.
    """
    result = dict(settings)
    filters = {key: settings[key] for key in VISIBILITY_FILTERS if key in settings}
    catalog = settings.get("series_descriptors") if descriptors is None else descriptors
    catalog = catalog or []
    overrides = deepcopy(settings.get("series_overrides") or {})
    if analysis not in {"density", "position"}:
        analysis = "density" if "density_enabled_species" in filters else "position"
    selected = filters.get(f"{analysis}_enabled_species")
    allowed = (
        {species_mapping_label(str(value)) for value in selected}
        if isinstance(selected, (list, tuple, set))
        else None
    )
    disabled = set(filters.get("density_disabled_heatmap_sources") or [])
    enabled_list = settings.get("series_enabled")
    for index, descriptor in enumerate(catalog):
        series_id = str(descriptor.get("series_id") or f"series:{index}")
        species = descriptor.get(f"{analysis}_species")
        if not species:
            species = (
                descriptor.get("rendered_species")
                or descriptor.get("species")
                or descriptor.get("default_label")
                or ""
            )
        excluded = bool(
            allowed is not None and species and species_mapping_label(str(species)) not in allowed
        )
        source_ids = {series_id, str(descriptor.get("source_series_id") or "")}
        source_ids.update(
            str(source.get("series_id") or "")
            for source in descriptor.get("density_heatmap_sources", [])
        )
        excluded |= bool(disabled.intersection(source_ids))
        if excluded:
            overrides.setdefault(series_id, {})["enabled"] = False
        elif isinstance(enabled_list, (list, tuple)) and index < len(enabled_list):
            overrides.setdefault(series_id, {}).setdefault("enabled", bool(enabled_list[index]))
    if overrides or "series_overrides" in settings:
        result["series_overrides"] = overrides
    for key in VISIBILITY_FILTERS:
        result.pop(key, None)
    for key in ("density_view_states", "position_view_states"):
        if isinstance(settings.get(key), dict):
            result[key] = {
                view: consolidate_layer_visibility({**filters, **state}, analysis)
                for view, state in settings[key].items()
                if isinstance(state, dict)
            }
    return result
