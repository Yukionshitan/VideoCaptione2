from PyQt5.QtCore import QSignalBlocker, Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import QLineEdit
from qfluentwidgets import FluentIcon as FIF, SettingCard, LineEdit, PasswordLineEdit
from qfluentwidgets.common.config import ConfigItem, qconfig


class _ApiKeyEdit(PasswordLineEdit):
    def __init__(self, title, parent=None):
        super().__init__(parent)
        self._field_title = title
        self.setContextMenuPolicy(Qt.DefaultContextMenu)
        # Replace PasswordLineEdit's press-and-hold filter with a click toggle.
        self.viewButton.removeEventFilter(self)
        self.viewButton.setCheckable(True)
        self.viewButton.toggled.connect(self._set_visible)
        self._set_visible(False)

    def _set_visible(self, visible: bool):
        self.setPasswordVisible(visible)
        self.viewButton.setIcon(FIF.HIDE if visible else FIF.VIEW)
        label = (self.tr("隐藏 {0}") if visible else self.tr("显示 {0}")).format(self._field_title)
        self.viewButton.setToolTip(label)
        self.viewButton.setAccessibleName(label)

    def contextMenuEvent(self, event):
        # Qt's native menu supports paste and respects password echo mode.
        QLineEdit.contextMenuEvent(self, event)

    def hideEvent(self, event):
        self.viewButton.setChecked(False)
        super().hideEvent(event)


class LineEditSettingCard(SettingCard):
    """行输入卡片"""

    textChanged = pyqtSignal(str)

    def __init__(
        self,
        configItem: ConfigItem,
        icon,
        title: str,
        content: str = None,
        placeholder: str = "",
        parent=None,
        *, password: bool = False,
    ):
        super().__init__(icon, title, content, parent)

        self.configItem = configItem

        self.lineEdit = _ApiKeyEdit(title, self) if password else LineEdit(self)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(350)
        self._save_timer.timeout.connect(self.flush)
        self.lineEdit.editingFinished.connect(self.flush)
        self.lineEdit.setPlaceholderText(placeholder)
        self.hBoxLayout.addWidget(self.lineEdit, 1, Qt.AlignRight)
        self.hBoxLayout.addSpacing(16)

        self.lineEdit.setMinimumWidth(280)

        self._display_value(qconfig.get(configItem))

        self.lineEdit.textChanged.connect(self.__onTextChanged)
        configItem.valueChanged.connect(self._display_value)

    def __onTextChanged(self, text: str):
        self._save_timer.start()
        self.textChanged.emit(text)

    def flush(self):
        self._save_timer.stop()
        value = self.lineEdit.text()
        if value != qconfig.get(self.configItem):
            self.setValue(value)

    def hideEvent(self, event):
        if self._save_timer.isActive():
            self.flush()
        super().hideEvent(event)

    def _display_value(self, value):
        self._save_timer.stop()
        if self.lineEdit.text() != value:
            with QSignalBlocker(self.lineEdit):
                self.lineEdit.setText(value)

    def setValue(self, value: str):
        qconfig.set(self.configItem, value)
        self._display_value(qconfig.get(self.configItem))
