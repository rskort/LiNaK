"""Serialize Matplotlib's shared state while keeping the Qt event loop free."""

from __future__ import annotations

from functools import wraps
import threading

from ..cancellation import ComputationCancelled

_MATPLOTLIB_LOCK = threading.RLock()


class RenderCoordinator:
    def run(self, callback, *, cancelled=lambda: False):
        while not _MATPLOTLIB_LOCK.acquire(timeout=0.05):
            if cancelled():
                raise ComputationCancelled()
        try:
            if cancelled():
                raise ComputationCancelled()
            return callback()
        finally:
            _MATPLOTLIB_LOCK.release()


def defer_during_render(method):
    """Retry Qt-side drawing/installation instead of blocking on another tab."""

    @wraps(method)
    def guarded(self, *args, **kwargs):
        if getattr(self, "_closing", False):
            return None
        if not _MATPLOTLIB_LOCK.acquire(blocking=False):
            from PySide6.QtCore import QTimer

            def retry():
                try:
                    guarded(self, *args, **kwargs)
                except RuntimeError:
                    # The tab/canvas can be deleted while its retry is pending.
                    pass

            QTimer.singleShot(40, retry)
            return None
        try:
            return method(self, *args, **kwargs)
        finally:
            _MATPLOTLIB_LOCK.release()

    return guarded
