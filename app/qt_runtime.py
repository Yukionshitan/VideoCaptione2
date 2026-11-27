"""Configure the platform plugin shipped with the Windows distribution."""
import os
from pathlib import Path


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
