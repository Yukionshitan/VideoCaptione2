from PyQt5.QtCore import Qt, pyqtSignal
from qfluentwidgets import FluentIcon as FIF, SettingCard, LineEdit, PasswordLineEdit
from qfluentwidgets.common.config import ConfigItem, qconfig


class _ApiKeyEdit(PasswordLineEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        # Replace PasswordLineEdit's press-and-hold filter with a click toggle.
        self.viewButton.removeEventFilter(self)
        self.viewButton.setCheckable(True)
        self.viewButton.toggled.connect(self._set_visible)
        self._set_visible(False)

    def _set_visible(self, visible: bool):
        self.setPasswordVisible(visible)
        self.viewButton.setIcon(FIF.HIDE if visible else FIF.VIEW)
        label = self.tr("隐藏 API Key") if visible else self.tr("显示 API Key")
        self.viewButton.setToolTip(label)
        self.viewButton.setAccessibleName(label)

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

        self.lineEdit = (_ApiKeyEdit if password else LineEdit)(self)
        self.lineEdit.setPlaceholderText(placeholder)
        self.hBoxLayout.addWidget(self.lineEdit, 1, Qt.AlignRight)
        self.hBoxLayout.addSpacing(16)

        self.lineEdit.setMinimumWidth(280)

        self.setValue(qconfig.get(configItem))

        self.lineEdit.textChanged.connect(self.__onTextChanged)
        configItem.valueChanged.connect(self.setValue)

    def __onTextChanged(self, text: str):
        self.setValue(text)
        self.textChanged.emit(text)

    def setValue(self, value: str):
        qconfig.set(self.configItem, value)
        self.lineEdit.setText(value)
