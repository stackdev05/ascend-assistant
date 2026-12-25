"""Single-instance guard via QLocalServer.

A second launch connects to the first instance's server, asks it to show its window, and
exits. If no server answers (stale socket after a crash), the stale name is removed and this
process becomes the primary instance.
"""

from __future__ import annotations

import getpass
import logging

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

from ..config.defaults import APP_NAME

log = logging.getLogger(__name__)


def _server_name() -> str:
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001
        user = "user"
    return f"{APP_NAME}-{user}"


class SingleInstance(QObject):
    activate_requested = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._name = _server_name()
        self._server: QLocalServer | None = None

    def try_become_primary(self) -> bool:
        """True if this process is the only instance. False if another one was notified."""
        sock = QLocalSocket()
        sock.connectToServer(self._name)
        if sock.waitForConnected(300):
            sock.write(b"activate")
            sock.flush()
            sock.waitForBytesWritten(300)
            sock.disconnectFromServer()
            log.info("another instance is running; asked it to activate")
            return False

        QLocalServer.removeServer(self._name)  # clear a stale socket left by a crash
        self._server = QLocalServer(self)
        self._server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        if not self._server.listen(self._name):
            log.warning("single-instance server failed: %s", self._server.errorString())
            return True  # run anyway; the guard is a convenience, not a requirement
        self._server.newConnection.connect(self._on_connection)
        return True

    def _on_connection(self) -> None:
        assert self._server is not None
        while (conn := self._server.nextPendingConnection()) is not None:
            conn.readyRead.connect(lambda c=conn: self._on_ready(c))
            conn.disconnected.connect(conn.deleteLater)

    def _on_ready(self, conn: QLocalSocket) -> None:
        if bytes(conn.readAll().data()).startswith(b"activate"):
            self.activate_requested.emit()
