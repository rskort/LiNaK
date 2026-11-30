"""LiNaK Studio desktop application."""

from __future__ import annotations

__all__ = ("launch_studio",)


def launch_studio(**options) -> int:
    from .application import launch_studio as launch

    return launch(**options)
