"""One QApplication for the entire unittest process, including discovery."""
import sys
from pathlib import Path

import isolated_app_data  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.qt_runtime import configure_qt_platform
configure_qt_platform()
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

if QApplication.instance() is None:
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
application = QApplication.instance() or QApplication([])
