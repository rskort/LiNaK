"""User-scoped activation and file forwarding for the Studio application."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import QLockFile, QObject, QStandardPaths, QTimer, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

from .sessions import OpenRequest

PROTOCOL = 1
MAX_MESSAGE_BYTES = 1024 * 1024


def instance_name() -> str:
    override = os.environ.get("LINAK_STUDIO_INSTANCE_NAME")
    if override:
        return override
    identity = (
        str(Path.home().resolve())
        + ":"
        + str(os.getuid() if hasattr(os, "getuid") else os.getenv("USERNAME", ""))
    )
    return "linak-studio-" + hashlib.sha256(identity.encode()).hexdigest()[:20]


class StudioInstance(QObject):
    received = Signal(object)

    def __init__(self, parent: QObject | None = None, *, name: str | None = None) -> None:
        super().__init__(parent)
        self.name = name or instance_name()
        temporary = Path(
            QStandardPaths.writableLocation(QStandardPaths.StandardLocation.TempLocation)
        )
        self.lock = QLockFile(str(temporary / f"{self.name}.lock"))
        self.server = QLocalServer(self)
        self.server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self.server.newConnection.connect(self._accept)
        self.primary = False

    def acquire_or_forward(self, requests: list[OpenRequest]) -> bool:
        """Return True for the owner, False after another owner acknowledges."""
        if self.lock.tryLock(0):
            # Only the lock owner may remove a stale socket endpoint.
            QLocalServer.removeServer(self.name)
            if not self.server.listen(self.name):
                self.lock.unlock()
                raise OSError(f"Could not start Studio activation: {self.server.errorString()}")
            self.primary = True
            return True
        socket = QLocalSocket()
        message = (
            json.dumps({"protocol": PROTOCOL, "requests": [r.payload() for r in requests]}).encode()
            + b"\n"
        )
        if len(message) > MAX_MESSAGE_BYTES:
            raise ValueError("Too many files were supplied to Studio at once.")
        # A simultaneous launch can own the lock before its socket is ready.
        for _attempt in range(20):
            socket.connectToServer(self.name)
            if socket.waitForConnected(250):
                break
            socket.abort()
            if self.lock.tryLock(100):
                self.lock.unlock()
                return self.acquire_or_forward(requests)
        else:
            raise OSError("Studio is already starting or is not responding. Please try again.")
        socket.write(message)
        if not socket.waitForBytesWritten(2000):
            raise OSError("Could not send the files to the running Studio application.")
        response = bytearray()
        while b"\n" not in response and len(response) < 1024:
            if not socket.bytesAvailable() and not socket.waitForReadyRead(3000):
                raise OSError("The running Studio application did not acknowledge the request.")
            response.extend(bytes(socket.readAll()))
        socket.disconnectFromServer()
        if bytes(response).strip() != b"OK":
            raise OSError("The running Studio application uses an incompatible opening protocol.")
        return False

    def _accept(self) -> None:
        while self.server.hasPendingConnections():
            socket = self.server.nextPendingConnection()
            socket.setParent(self)
            buffer = bytearray()
            timer = QTimer(socket)
            timer.setSingleShot(True)
            timer.setInterval(5000)
            timer.timeout.connect(socket.abort)
            timer.start()
            socket.readyRead.connect(lambda s=socket, b=buffer: self._read(s, b))
            socket.disconnected.connect(socket.deleteLater)
            if socket.bytesAvailable():
                self._read(socket, buffer)

    def _read(self, socket: QLocalSocket, buffer: bytearray) -> None:
        buffer.extend(bytes(socket.readAll()))
        if len(buffer) > MAX_MESSAGE_BYTES:
            socket.abort()
            return
        if b"\n" not in buffer:
            return
        try:
            payload: Any = json.loads(buffer)
            if not isinstance(payload, dict) or payload.get("protocol") != PROTOCOL:
                raise ValueError("Unsupported activation protocol")
            raw = payload.get("requests")
            if not isinstance(raw, list) or len(raw) > 256:
                raise ValueError("Invalid activation request")
            requests = [OpenRequest.from_payload(value) for value in raw]
        except (ValueError, TypeError, KeyError):
            socket.write(b"ERROR\n")
        else:
            self.received.emit(requests)
            socket.write(b"OK\n")
        socket.flush()
        socket.disconnectFromServer()

    def close(self) -> None:
        if self.primary:
            self.server.close()
            self.lock.unlock()
            self.primary = False
