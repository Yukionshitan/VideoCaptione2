import os

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QTextCursor
from PyQt5.QtWidgets import QVBoxLayout, QWidget, QHBoxLayout
from qfluentwidgets import FluentStyleSheet, TextEdit, isDarkTheme, PushButton

from app.config import LOG_PATH, RESOURCE_PATH


class LogWindow(QWidget):
    TAIL_BYTES = 32_768

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("日志查看器")
        self.resize(800, 600)
        FluentStyleSheet.FLUENT_WINDOW.apply(self)

        theme = "dark" if isDarkTheme() else "light"
        path = RESOURCE_PATH / "assets" / "qss" / theme / "demo.qss"
        if path.is_file():
            self.setStyleSheet(path.read_text(encoding="utf-8"))

        self.setWindowModality(Qt.NonModal)
        self.setWindowFlags(Qt.Window | Qt.WindowCloseButtonHint | Qt.WindowMinMaxButtonsHint)
        layout = QVBoxLayout(self)
        top_layout = QHBoxLayout()
        self.open_folder_btn = PushButton(self.tr("打开日志文件夹"), self)
        self.open_folder_btn.clicked.connect(self.open_log_folder)
        top_layout.addWidget(self.open_folder_btn)
        top_layout.addStretch()
        layout.addLayout(top_layout)

        self.log_text = TextEdit(self)
        self.log_text.setReadOnly(True)
        self.log_text.document().setMaximumBlockCount(1000)
        layout.addWidget(self.log_text)

        self.log_path = LOG_PATH / "app.log"
        self.last_position = 0
        self._identity = None
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.update_log)

    def showEvent(self, event):
        super().showEvent(event)
        self.update_log()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def update_log(self):
        try:
            with self.log_path.open("rb") as source:
                stat = os.fstat(source.fileno())
                identity = stat.st_dev, stat.st_ino
                replaced = identity != self._identity or stat.st_size < self.last_position
                position = max(0, stat.st_size - self.TAIL_BYTES) if replaced else self.last_position
                source.seek(position)
                if replaced and position:
                    source.readline()
                content = source.read(self.TAIL_BYTES)
                self.last_position = source.tell()
                self._identity = identity
        except FileNotFoundError:
            self._identity = None
            self.last_position = 0
            self.log_text.setPlainText(self.tr("暂无日志，开始使用后会自动更新"))
            return
        except OSError as error:
            self.log_text.setPlainText(self.tr("无法读取日志") + "  " + str(error))
            return

        if replaced:
            self.log_text.setPlainText(content.decode("utf-8", errors="replace"))
            self.log_text.moveCursor(QTextCursor.End)
        elif content:
            scrollbar = self.log_text.verticalScrollBar()
            old_scroll = scrollbar.value()
            follow = old_scroll >= scrollbar.maximum() - 2
            cursor = self.log_text.textCursor()
            cursor.movePosition(QTextCursor.End)
            cursor.insertText(content.decode("utf-8", errors="replace"))
            scrollbar.setValue(scrollbar.maximum() if follow else old_scroll)

    def open_log_folder(self):
        LOG_PATH.mkdir(parents=True, exist_ok=True)
        os.startfile(str(LOG_PATH))
