"""Qt platform and native fault diagnostics for the desktop app."""
from datetime import datetime
import faulthandler
import os
from pathlib import Path


def enable_gui_fault_log():
    """Keep a separate descriptor alive through Qt teardown and app.log rotation."""
    if faulthandler.is_enabled():
        return
    from app.config import LOG_PATH, VERSION

    try:
        path = LOG_PATH / "native-crash.log"
        if path.exists() and path.stat().st_size >= 2 * 1024 * 1024:
            path.replace(path.with_suffix(".log.1"))
        stream = path.open("a", encoding="utf-8")
        print(datetime.now().isoformat(timespec="seconds"), VERSION, "GUI",
              f"pid={os.getpid()}", file=stream, flush=True)
        # faulthandler retains the file object until disabled.
        faulthandler.enable(file=stream, all_threads=True)
    except (OSError, RuntimeError, ValueError):
        # Diagnostics are optional on a read-only or locked installation.
        return


def configure_qt_platform():
    platforms = (Path(__file__).resolve().parents[1] / "runtime" / "Lib" /
                 "site-packages" / "PyQt5" / "Qt5" / "plugins" / "platforms")
    if os.name != "nt" or not (platforms / "qwindows.dll").is_file():
        return
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platforms)
    available = {dll.stem[1:].lower() for dll in platforms.glob("q*.dll")}
    requested = os.environ.get("QT_QPA_PLATFORM", "").split(";")
    if not any(option.partition(":")[0].lower() in available for option in requested):
        os.environ["QT_QPA_PLATFORM"] = "windows"
