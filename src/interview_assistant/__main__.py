"""Entry point: logging, QApplication, single-instance guard, main window."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from pathlib import Path

from . import __version__


def _install_excepthooks() -> None:
    log = logging.getLogger("unhandled")

    def hook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        log.critical("unhandled exception", exc_info=(exc_type, exc, tb))

    def thread_hook(args: threading.ExceptHookArgs) -> None:
        log.critical("unhandled exception in thread %s",
                     args.thread.name if args.thread else "?",
                     exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    sys.excepthook = hook
    threading.excepthook = thread_hook


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="interview-assistant")
    ap.add_argument("--debug", action="store_true", help="verbose logging")
    ap.add_argument("--self-test", action="store_true",
                    help="check that everything needed loads and works, then exit (0 = pass)")
    ap.add_argument("--report", type=Path, help="with --self-test: also write the result here")
    args = ap.parse_args(argv)

    from .config import paths
    from .core.logging_setup import setup_logging

    log_file = setup_logging(paths.logs_dir(), debug=args.debug)
    _install_excepthooks()
    log = logging.getLogger("main")
    log.info("Interview Assistant %s starting (log: %s)", __version__, log_file)

    if args.self_test:
        from . import selftest

        return selftest.run(args.report)

    from PySide6.QtWidgets import QApplication

    from .app import App
    from .config import settings as settings_mod
    from .config.defaults import APP_DISPLAY_NAME, APP_NAME
    from .core.single_instance import SingleInstance

    QApplication.setApplicationName(APP_NAME)
    QApplication.setApplicationDisplayName(APP_DISPLAY_NAME)
    QApplication.setApplicationVersion(__version__)
    qapp = QApplication(sys.argv[:1])
    from PySide6.QtGui import QIcon

    qapp.setWindowIcon(QIcon(str(Path(__file__).with_name("assets") / "app.ico")))

    guard = SingleInstance()
    if not guard.try_become_primary():
        return 0

    app = App(qapp, settings_mod.load())
    guard.activate_requested.connect(app.activate)
    qapp.aboutToQuit.connect(app.shutdown)
    app.start()
    code = qapp.exec()
    log.info("exiting with code %s", code)
    return code


def run() -> None:
    """Console/GUI entry: exit immediately once the app has shut down cleanly.

    Settings are saved and streams closed in App.shutdown(). A model download still in
    flight runs on non-daemon library threads that Python would otherwise wait for, so the
    process exits hard after flushing the logs instead of hanging in the background.
    """
    code = main()
    logging.shutdown()
    for stream in (sys.stdout, sys.stderr):  # None in a windowed exe
        if stream is not None:
            stream.flush()
    os._exit(code)


if __name__ == "__main__":
    run()
