"""Document actions isolate the application shell from editor implementation."""

from typing import Protocol


class StudioDocument(Protocol):
    kind: str
    supports_save: bool

    @property
    def ready(self) -> bool: ...
    @property
    def failed(self) -> bool: ...
    @property
    def dirty(self) -> bool: ...
    @property
    def can_save(self) -> bool: ...
    @property
    def can_detach(self) -> bool: ...
    @property
    def detached(self) -> bool: ...
    def start(self) -> None: ...
    def activate(self) -> None: ...
    def save(self) -> None: ...
    def detach(self) -> None: ...
    def confirm_close(self) -> bool: ...
    def dispose(self) -> None: ...


class PlotDocument:
    kind = "plot"
    supports_save = True

    def __init__(self, widget):
        self.widget = widget

    ready = property(lambda self: self.widget._session_ready)
    failed = property(lambda self: self.widget._startup_failed)
    dirty = property(lambda self: self.ready and self.widget._profile_dirty)
    can_save = property(lambda self: self.ready and self.widget._save_button.isEnabled())
    can_detach = property(lambda self: self.ready)
    detached = property(
        lambda self: self.ready and self.widget._detached_preview_window is not None
    )

    def start(self):
        self.widget.ensure_started()

    def activate(self):
        if self.ready:
            self.widget._schedule_preview_canvas_resize()

    def save(self):
        self.widget._handle_save()

    def detach(self):
        self.widget._handle_header_preview_detach_toggle()

    def confirm_close(self):
        return self.widget.confirm_close()

    def dispose(self):
        self.widget.dispose()


class TrajectoryDocument:
    kind = "trajectory"
    supports_save = False
    dirty = False
    can_save = False
    can_detach = False
    detached = False

    def __init__(self, widget):
        self.widget = widget

    ready = property(lambda self: self.widget.ready)
    failed = property(lambda self: self.widget.failed)

    def start(self):
        pass

    def activate(self):
        pass

    def save(self):
        pass

    def detach(self):
        pass

    def confirm_close(self):
        return self.widget.confirm_close()

    def dispose(self):
        self.widget.dispose()
