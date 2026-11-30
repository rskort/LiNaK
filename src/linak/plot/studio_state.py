"""Copy-on-write requested settings and small reversible Studio edits."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

_ABSENT = object()
_VIEWPORT = {"x_lim", "y_lim", "x_scale", "y_scale", "_preview_viewport"}
_DATA = {
    "view_mapping",
    "source_selection",
    "species",
    "density_enabled_species",
    "position_enabled_species",
    "interface_alignments",
    "interface_view",
    "x_mode",
    "quantity",
    "x_bin_width",
    "y_bin_width",
    "x_bin_reducer",
    "y_bin_reducer",
}
_NUMERIC_LAYER = {
    "enabled",
    "fit",
    "error",
    "integration",
    "cumulative",
    "normalization_mode",
    "normalization_value",
    "normalization_x_ref",
}


@dataclass(frozen=True)
class SettingChange:
    path: tuple[str, ...]
    before: Any
    after: Any


@dataclass(frozen=True)
class SettingsEdit:
    changes: tuple[SettingChange, ...]

    @classmethod
    def between(cls, before, after):
        changes = []

        def visit(a, b, path):
            if a is b:
                return
            if isinstance(a, dict) and isinstance(b, dict):
                for key in a.keys() | b.keys():
                    visit(a.get(key, _ABSENT), b.get(key, _ABSENT), (*path, key))
            elif a is _ABSENT or b is _ABSENT or a != b:
                changes.append(SettingChange(path, a, b))

        visit(before, after, ())
        return cls(tuple(changes))

    def apply(self, settings, *, forward=True):
        result = dict(settings)
        # Clone a changed branch only once, sharing every unchanged layer/view.
        copied: set[tuple[str, ...]] = {()}
        for change in self.changes:
            parent = result
            for depth, key in enumerate(change.path[:-1], 1):
                branch = change.path[:depth]
                if branch not in copied:
                    parent[key] = dict(parent.get(key) or {})
                    copied.add(branch)
                parent = parent[key]
            value = change.after if forward else change.before
            if value is _ABSENT:
                parent.pop(change.path[-1], None)
            else:
                parent[change.path[-1]] = value
        return result


@dataclass
class RequestedPlotState:
    settings: dict[str, Any] = field(default_factory=dict)
    data_revision: int = 0
    appearance_revision: int = 0
    layout_revision: int = 0
    viewport_revision: int = 0
    _fingerprints: dict[int, tuple[Any, bytes]] = field(default_factory=dict)

    def signature(self, settings):
        """Content signature reusing unchanged branches of requested settings."""

        def digest(value):
            if isinstance(value, (dict, list, tuple)):
                cached = self._fingerprints.get(id(value))
                if cached is not None and cached[0] is value:
                    return cached[1]
                if isinstance(value, dict):
                    parts = [digest(str(key)) + digest(value[key]) for key in sorted(value)]
                    token = b"mapping"
                else:
                    parts = [digest(item) for item in value]
                    token = b"sequence"
                result = hashlib.sha256(token + b"".join(parts)).digest()
                self._fingerprints[id(value)] = value, result
                return result
            return hashlib.sha256(json.dumps(value, default=str).encode()).digest()

        if len(self._fingerprints) > 16384:
            self._fingerprints.clear()
        return digest(settings).hex()

    @property
    def revisions(self):
        return (
            self.data_revision,
            self.appearance_revision,
            self.layout_revision,
            self.viewport_revision,
        )

    def replace(self, settings):
        edit = SettingsEdit.between(self.settings, settings)
        kinds = set()
        for change in edit.changes:
            key = change.path[0]
            if key == "_undo_preview_state":
                continue
            if key in _VIEWPORT:
                kinds.add("viewport")
            elif key in _DATA or "filter_" in key:
                kinds.add("data")
            elif key == "series_overrides":
                kinds.add(
                    "data"
                    if any(k in _NUMERIC_LAYER for k in change.path[2:])
                    or "normalization" in change.path
                    else "appearance"
                )
            elif key.startswith("series_") or key in {"line_colors", "line_width"}:
                kinds.add("appearance")
            else:
                kinds.add("layout")
        for kind in kinds:
            name = kind + "_revision"
            setattr(self, name, getattr(self, name) + 1)
        self.settings = settings
        return edit
