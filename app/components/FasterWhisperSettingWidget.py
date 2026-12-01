import os
import json
import subprocess
import sys
import time
from pathlib import Path

from PyQt5.QtCore import Qt, QSignalBlocker, QThread, pyqtSignal
from PyQt5.QtGui import QShowEvent
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QScrollArea,
    QStackedWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import BodyLabel, CardWidget, ComboBox, ComboBoxSettingCard
from qfluentwidgets import FluentIcon as FIF
from qfluentwidgets import (
    HyperlinkButton,
    HyperlinkCard,
    InfoBar,
    InfoBarPosition,
    MessageBoxBase,
    ProgressBar,
    PushButton,
    PushSettingCard,
    RangeSettingCard,
    SettingCardGroup,
    SingleDirectionScrollArea,
    SubtitleLabel,
    SwitchSettingCard,
    TableItemDelegate,
    TableWidget,
)

from app.common.config import cfg
from app.components.EditComboBoxSettingCard import EditComboBoxSettingCard
from app.components.LineEditSettingCard import LineEditSettingCard
from app.components.MySettingCard import ComboBoxSettingCard as MyComboBoxSettingCard
from app.components.SpinBoxSettingCard import DoubleSpinBoxSettingCard
from app.components.hallucination_setting_group import HallucinationSettingGroup
from app.config import BIN_PATH, CACHE_PATH, MODEL_PATH
from app.core.entities import (
    FasterWhisperModelEnum,
    TranscribeLanguageEnum,
    VadMethodEnum,
    WhisperModelEnum,
)
from app.core.utils.faster_whisper_runtime import BATCH_SIZES, PRESETS, inspect_program, resolve_program
from app.thread.file_download_thread import FileDownloadThread
from app.thread.modelscope_download_thread import ModelscopeDownloadThread

from ..common.config import cfg
from ..core.entities import (
    FasterWhisperModelEnum,
    TranscribeLanguageEnum,
    TranscribeModelEnum,
    VadMethodEnum,
    WhisperModelEnum,
)
from .EditComboBoxSettingCard import EditComboBoxSettingCard
from .LineEditSettingCard import LineEditSettingCard

# 在文件开头添加常量定义
FASTER_WHISPER_PROGRAMS = [
    {
        "label": "GPU（cuda） + CPU 版本",
        "value": "faster-whisper-gpu.7z",
        "type": "GPU",
        "size": "1.42 GB · r245.4",
        "downloadLink": "https://github.com/Purfview/whisper-standalone-win/releases/download/Faster-Whisper-XXL/Faster-Whisper-XXL_r245.4_windows.7z",
    },
    {
        "label": "CPU版本",
        "value": "faster-whisper.exe",
        "type": "CPU",
        "size": "78.7 MB",
        "downloadLink": "https://modelscope.cn/models/bkfengg/whisper-cpp/resolve/master/whisper-faster.exe",
    },
]

FASTER_WHISPER_MODELS = [
    {
        "label": "Tiny",
        "value": "faster-whisper-tiny",
        "size": "77824",
        "downloadLink": "https://huggingface.co/Systran/faster-whisper-tiny",
        "modelScopeLink": "pengzhendong/faster-whisper-tiny",
    },
    {
        "label": "Base",
        "value": "faster-whisper-base",
        "size": "148480",
        "downloadLink": "https://huggingface.co/Systran/faster-whisper-base",
        "modelScopeLink": "pengzhendong/faster-whisper-base",
    },
    {
        "label": "Small",
        "value": "faster-whisper-small",
        "size": "495616",
        "downloadLink": "https://huggingface.co/Systran/faster-whisper-small",
        "modelScopeLink": "pengzhendong/faster-whisper-small",
    },
    {
        "label": "Medium",
        "value": "faster-whisper-medium",
        "size": "1572864",
        "downloadLink": "https://huggingface.co/Systran/faster-whisper-medium",
        "modelScopeLink": "pengzhendong/faster-whisper-medium",
    },
    {
        "label": "Large-v1",
        "value": "faster-whisper-large-v1",
        "size": "3145728",
        "downloadLink": "https://huggingface.co/Systran/faster-whisper-large-v1",
        "modelScopeLink": "pengzhendong/faster-whisper-large-v1",
    },
    {
        "label": "Large-v2",
        "value": "faster-whisper-large-v2",
        "size": "3145728",
        "downloadLink": "https://huggingface.co/Systran/faster-whisper-large-v2",
        "modelScopeLink": "pengzhendong/faster-whisper-large-v2",
    },
    {
        "label": "Large-v3",
        "value": "faster-whisper-large-v3",
        "size": "3145728",
        "downloadLink": "https://huggingface.co/Systran/faster-whisper-large-v3",
        "modelScopeLink": "pengzhendong/faster-whisper-large-v3",
    },
    {
        "label": "Large-v3-turbo",
        "value": "faster-whisper-large-v3-turbo",
        "size": "1720320",
        "downloadLink": "https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "modelScopeLink": "pengzhendong/faster-whisper-large-v3-turbo",
    },
]


# 在类外添加这个工具函数
def check_faster_whisper_exists() -> tuple[bool, list[str]]:
    """检查 faster-whisper 程序是否存在

    检查以下两种情况:
    1. bin目录下是否有 faster-whisper.exe
    2. bin目录下是否有 Faster-Whisper-XXL/faster-whisper-xxl.exe

    Returns:
        tuple[bool, list[str]]: (是否存在程序, 已安装的版本列表)
    """
    bin_path = Path(BIN_PATH)
    installed_versions = []

    # 检查 faster-whisper.exe(CPU版本)
    if (bin_path / "faster-whisper.exe").exists():
        installed_versions.append("CPU")

    # 检查 Faster-Whisper-XXL/faster-whisper-xxl.exe(GPU版本)
    xxl_path = bin_path / "Faster-Whisper-XXL" / "faster-whisper-xxl.exe"
    if xxl_path.exists():
        installed_versions.extend(["GPU", "CPU"])
    installed_versions = list(set(installed_versions))

    return bool(installed_versions), installed_versions


# 添加新的解压线程类
class UnzipThread(QThread):
    """7z解压线程"""

    finished = pyqtSignal()  # 解压完成信号
    error = pyqtSignal(str)  # 解压错误信号

    def __init__(self, zip_file, extract_path):
        super().__init__()
        self.zip_file = zip_file
        self.extract_path = extract_path

    def run(self):
        try:
            subprocess.run(
                [str(Path(BIN_PATH) / "7z.exe"), "x", self.zip_file, f"-o{self.extract_path}", "-y"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            executable = Path(self.extract_path) / "Faster-Whisper-XXL" / "faster-whisper-xxl.exe"
            info = inspect_program(str(executable))
            if not all(info.supports(flag) for flag in ("--batched", "--ff_vocal_extract")):
                raise RuntimeError("下载的程序缺少 XXL r245.4 所需参数")
            executable.with_name("engine.json").write_text(json.dumps({
                "release": "r245.4", "source": FASTER_WHISPER_PROGRAMS[0]["downloadLink"],
                "validation": "archive_extraction_and_cli_passed",
            }, indent=2), encoding="utf-8")
            self.finished.emit()
        except subprocess.CalledProcessError as e:
            self.error.emit(f"解压失败: {str(e)}")
        except Exception as e:
            self.error.emit(str(e))


class FasterWhisperDownloadDialog(MessageBoxBase):
    """Faster Whisper 下载对话框"""

    # 添加类变量跟踪下载状态
    is_downloading = False

    def __init__(self, parent=None, setting_widget=None):
        super().__init__(parent)
        self.widget.setMinimumWidth(600)
        self.program_download_thread = None
        self.model_download_thread = None
        self._setup_ui()
        self._connect_signals()
        self.setting_widget = setting_widget

    def _setup_ui(self):
        """设置UI"""
        layout = QVBoxLayout()
        self._setup_program_section(layout)
        layout.addSpacing(20)
        self._setup_model_section(layout)
        self._setup_progress_section(layout)

        self.viewLayout.addLayout(layout)
        self.cancelButton.setText(self.tr("关闭"))
        self.yesButton.hide()

    def _setup_program_section(self, layout):
        """设置程序下载部分UI"""
        # 标题和按钮的水平布局
        title_layout = QHBoxLayout()

        # 标题
        faster_whisper_title = SubtitleLabel(self.tr("Faster Whisper 下载"), self)
        title_layout.addWidget(faster_whisper_title)

        # 添加打开文件夹按钮
        open_folder_btn = HyperlinkButton("", self.tr("打开程序文件夹"), parent=self)
        open_folder_btn.setIcon(FIF.FOLDER)
        open_folder_btn.clicked.connect(self._open_program_folder)
        title_layout.addStretch()
        title_layout.addWidget(open_folder_btn)

        layout.addLayout(title_layout)
        layout.addSpacing(8)

        # 检查已安装的版本
        has_program, installed_versions = check_faster_whisper_exists()

        if has_program:
            # 显示已安装版本
            versions_text = " + ".join(installed_versions)
            program_status = BodyLabel(self.tr(f"已安装版本: {versions_text}"), self)
            program_status.setStyleSheet("color: green")
            layout.addWidget(program_status)

            # 添加说明标签
            if len(installed_versions) == 1:
                desc_label = BodyLabel(self.tr("您可以继续下载其他版本:"), self)
                layout.addWidget(desc_label)
        else:
            desc_label = BodyLabel(self.tr("未下载Faster Whisper 程序"), self)
            layout.addWidget(desc_label)

        # 下载控件
        program_layout = QHBoxLayout()
        self.program_combo = ComboBox(self)
        self.program_combo.setFixedWidth(300)
        self.program_combo.hide()

        # 只显示未安装的版本
        for program in FASTER_WHISPER_PROGRAMS:
            version_type = program["type"]
            if version_type not in installed_versions:
                self.program_combo.addItem(f"{program['label']} ({program['size']})")

        # 如果还有可下载的版本，显示下载控件
        if self.program_combo.count() > 0:
            self.program_combo.show()
            self.program_download_btn = PushButton(self.tr("下载程序"), self)
            self.program_download_btn.clicked.connect(self._start_download)
            program_layout.addWidget(self.program_combo)
            program_layout.addWidget(self.program_download_btn)
            program_layout.addStretch()
            layout.addLayout(program_layout)

    def _setup_model_section(self, layout):
        """设置模型下载部分UI"""
        # 标题和按钮的水平布局
        title_layout = QHBoxLayout()

        # 标题
        model_title = SubtitleLabel(self.tr("模型下载"), self)
        title_layout.addWidget(model_title)

        # 添加打开文件夹按钮
        open_folder_btn = HyperlinkButton("", self.tr("打开模型文件夹"), parent=self)
        open_folder_btn.setIcon(FIF.FOLDER)
        open_folder_btn.clicked.connect(self._open_model_folder)
        title_layout.addStretch()
        title_layout.addWidget(open_folder_btn)

        layout.addLayout(title_layout)
        layout.addSpacing(8)

        # 模型表格
        self.model_table = self._create_model_table()
        self._populate_model_table()
        layout.addWidget(self.model_table)

    def _create_model_table(self):
        """创建模型表格"""
        table = TableWidget(self)
        table.setEditTriggers(TableWidget.NoEditTriggers)
        table.setSelectionMode(TableWidget.NoSelection)
        table.setColumnCount(4)
        table.setHorizontalHeaderLabels(
            [self.tr("模型名称"), self.tr("大小"), self.tr("状态"), self.tr("操作")]
        )

        # 设置表格样式
        table.setBorderVisible(True)
        table.setBorderRadius(8)
        table.setItemDelegate(TableItemDelegate(table))

        # 设置列宽
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Fixed)
        header.setSectionResizeMode(2, QHeaderView.Fixed)
        header.setSectionResizeMode(3, QHeaderView.Fixed)

        table.setColumnWidth(1, 100)
        table.setColumnWidth(2, 80)
        table.setColumnWidth(3, 150)

        # 设置行高
        row_height = 45
        table.verticalHeader().setDefaultSectionSize(row_height)

        # 设置表格高度
        header_height = 20
        max_visible_rows = 6
        table_height = row_height * max_visible_rows + header_height + 15
        table.setFixedHeight(table_height)

        return table

    def _setup_progress_section(self, layout):
        """设置进度显示部分UI"""
        self.progress_bar = ProgressBar(self)
        self.progress_label = BodyLabel("", self)
        self.progress_bar.hide()
        self.progress_label.hide()

        layout.addWidget(self.progress_bar)
        layout.addWidget(self.progress_label)

    def _populate_model_table(self):
        """填充模型表格数据"""
        self.model_table.setRowCount(len(FASTER_WHISPER_MODELS))
        for i, model in enumerate(FASTER_WHISPER_MODELS):
            self._add_model_row(i, model)

    def _add_model_row(self, row, model):
        """添加模型表格行"""
        # 模型名称
        name_item = QTableWidgetItem(model["label"])
        name_item.setTextAlignment(Qt.AlignCenter)
        self.model_table.setItem(row, 0, name_item)

        # 大小
        size_item = QTableWidgetItem(f"{int(model['size'])/1024:.1f} MB")
        size_item.setTextAlignment(Qt.AlignCenter)
        self.model_table.setItem(row, 1, size_item)

        # 状态 - 检查model.bin文件是否存在
        model_path = os.path.join(MODEL_PATH, model["value"])
        model_bin_path = os.path.join(model_path, "model.bin")
        is_downloaded = os.path.exists(model_bin_path)

        status_item = QTableWidgetItem(
            self.tr("已下载") if is_downloaded else self.tr("未下载")
        )
        if is_downloaded:
            status_item.setForeground(Qt.green)
        status_item.setTextAlignment(Qt.AlignCenter)
        self.model_table.setItem(row, 2, status_item)

        # 下载按钮
        button_container = QWidget()
        button_layout = QHBoxLayout(button_container)
        button_layout.setContentsMargins(4, 4, 4, 4)

        download_btn = HyperlinkButton(
            "",
            self.tr("重新下载") if is_downloaded else self.tr("下载"),
            parent=self,
        )
        download_btn.setIcon(FIF.DOWNLOAD)
        download_btn.clicked.connect(lambda checked, r=row: self._download_model(r))

        button_layout.addStretch()
        button_layout.addWidget(download_btn)
        button_layout.addStretch()
        self.model_table.setCellWidget(row, 3, button_container)

    def _connect_signals(self):
        """连接信号"""
        self.rejected.connect(self._on_dialog_reject)

    def _start_download(self):
        """开始下载"""
        if FasterWhisperDownloadDialog.is_downloading:
            InfoBar.warning(
                self.tr("下载进行中"),
                self.tr("请等待当前下载任务完成"),
                duration=3000,
                parent=self,
            )
            return

        FasterWhisperDownloadDialog.is_downloading = True
        # 禁用所有下载按钮
        self._set_all_download_buttons_enabled(False)

        # 获取选中的文本
        selected_text = self.program_combo.currentText()

        # 从显示文本中提取程序标签
        selected_label = selected_text.split(" (")[0]

        # 根据标签找到对应的程序配置
        program = next(
            (p for p in FASTER_WHISPER_PROGRAMS if p["label"] == selected_label), None
        )

        if not program:
            InfoBar.error(
                self.tr("下载错误"),
                self.tr("未找到对应的程序配置"),
                duration=3000,
                parent=self,
            )
            FasterWhisperDownloadDialog.is_downloading = False
            self._set_all_download_buttons_enabled(True)
            return

        # 确保 BIN_PATH 目录存在
        os.makedirs(BIN_PATH, exist_ok=True)

        self.progress_bar.show()
        self.progress_label.show()
        self.program_download_btn.setEnabled(False)
        self.program_combo.setEnabled(False)

        # 直接下载到bin目录
        save_path = os.path.join(BIN_PATH, program["value"])

        self.program_download_thread = FileDownloadThread(
            program["downloadLink"], save_path
        )
        self.program_download_thread.progress.connect(
            self._on_program_download_progress
        )
        self.program_download_thread.finished.connect(
            lambda: self._on_program_download_finished(save_path)
        )
        self.program_download_thread.error.connect(self._on_program_download_error)
        self.program_download_thread.start()

    def _on_program_download_progress(self, value, status_msg):
        """更新程序下载进度"""
        self.progress_bar.setValue(int(value))
        self.progress_label.setText(status_msg)

    def _on_program_download_finished(self, save_path):
        """程序下载完成处理"""
        try:
            # 检查是否是 CPU 版本的直接下载
            if save_path.endswith(".exe"):
                # 如果是exe文件,重命名为faster-whisper.exe
                os.rename(save_path, os.path.join(BIN_PATH, "faster-whisper.exe"))
                self._finish_program_installation()
            else:
                # GPU 版本需要解压
                self.progress_label.setText(self.tr("正在解压文件..."))

                # 创建并启动解压线程
                candidate_dir = Path(BIN_PATH) / f"XXL-r245.4-install-{time.time_ns()}"
                self._pending_program = candidate_dir / "Faster-Whisper-XXL" / "faster-whisper-xxl.exe"
                self.unzip_thread = UnzipThread(save_path, candidate_dir)
                self.unzip_thread.finished.connect(self._finish_program_installation)
                self.unzip_thread.error.connect(self._on_unzip_error)
                self.unzip_thread.start()
                return  # 提前返回,等待解压完成

        except Exception as e:
            InfoBar.error(self.tr("安装失败"), str(e), duration=3000, parent=self)
            self._cleanup_installation()

    def _on_program_download_error(self, error):
        """程序下载错误处理"""
        InfoBar.error(self.tr("下载失败"), error, duration=3000, parent=self)
        FasterWhisperDownloadDialog.is_downloading = False
        self._set_all_download_buttons_enabled(True)
        self.program_download_btn.setEnabled(True)
        self.program_combo.setEnabled(True)
        self.progress_bar.hide()
        self.progress_label.hide()

    def _on_dialog_reject(self):
        """对话框关闭处理"""
        if self.program_download_thread and self.program_download_thread.isRunning():
            self.program_download_thread.stop()
        if self.model_download_thread and self.model_download_thread.isRunning():
            self.model_download_thread.terminate()
        FasterWhisperDownloadDialog.is_downloading = False
        self.reject()

    def closeEvent(self, event):
        """窗口关闭事件处理"""
        self._on_dialog_reject()
        super().closeEvent(event)

    def _download_model(self, row):
        """下载选中的模型"""
        if FasterWhisperDownloadDialog.is_downloading:
            InfoBar.warning(
                self.tr("下载进行中"),
                self.tr("请等待当前下载任务完成"),
                duration=3000,
                parent=self,
            )
            return

        FasterWhisperDownloadDialog.is_downloading = True
        self._set_all_download_buttons_enabled(False)

        model = FASTER_WHISPER_MODELS[row]
        self.progress_bar.show()
        self.progress_label.show()
        self.progress_label.setText(self.tr(f"正在下载 {model['label']} 模型..."))

        # 禁用当前行的下载按钮
        button_container = self.model_table.cellWidget(row, 3)
        download_btn = button_container.findChild(HyperlinkButton)
        if download_btn:
            download_btn.setEnabled(False)

        # 创建并启动下载线程，保存到类属性
        self.model_download_thread = ModelscopeDownloadThread(
            model["modelScopeLink"], os.path.join(MODEL_PATH, model["value"])
        )

        def _on_model_download_progress(value, msg):
            self.progress_bar.setValue(value)
            self.progress_label.setText(msg)

        def _on_model_download_finished():
            FasterWhisperDownloadDialog.is_downloading = False
            self._set_all_download_buttons_enabled(True)
            # 更新状态
            status_item = QTableWidgetItem(self.tr("已下载"))
            status_item.setForeground(Qt.green)
            status_item.setTextAlignment(Qt.AlignCenter)
            self.model_table.setItem(row, 2, status_item)

            # 更新下载按钮文本
            if download_btn:
                download_btn.setText(self.tr("重新下载"))
                download_btn.setEnabled(True)

            model = FASTER_WHISPER_MODELS[row]

            # 更新主设置对话框的模型选择
            if self.setting_widget:
                model_text = model["label"]
                if self.setting_widget.model_card.comboBox.findText(model_text) == -1:
                    self.setting_widget.model_card.comboBox.addItem(model_text)

            InfoBar.success(
                self.tr("下载成功"),
                self.tr(f"{model['label']} 模型已下载完成"),
                duration=3000,
                parent=self,
            )
            self.progress_bar.hide()
            self.progress_label.hide()

        def _on_model_download_error(error):
            FasterWhisperDownloadDialog.is_downloading = False
            self._set_all_download_buttons_enabled(True)
            if download_btn:
                download_btn.setEnabled(True)

            InfoBar.error(self.tr("下载失败"), str(error), duration=3000, parent=self)
            self.progress_bar.hide()
            self.progress_label.hide()

        self.model_download_thread.progress.connect(_on_model_download_progress)
        self.model_download_thread.finished.connect(_on_model_download_finished)
        self.model_download_thread.error.connect(_on_model_download_error)
        self.model_download_thread.start()

    def _set_all_download_buttons_enabled(self, enabled: bool):
        """设置所有下载按钮的启用状态"""
        # 设置程序下载按钮
        if hasattr(self, "program_download_btn"):
            self.program_download_btn.setEnabled(enabled)
            self.program_combo.setEnabled(enabled)

        # 设置所有模型下载按钮
        for row in range(self.model_table.rowCount()):
            button_container = self.model_table.cellWidget(row, 3)
            if button_container:
                download_btn = button_container.findChild(HyperlinkButton)
                if download_btn:
                    download_btn.setEnabled(enabled)

    def _open_model_folder(self):
        """打开模型文件夹"""
        if os.path.exists(MODEL_PATH):
            # 根据操作系统打开文件夹
            if sys.platform == "win32":
                os.startfile(MODEL_PATH)
            elif sys.platform == "darwin":  # macOS
                subprocess.run(["open", MODEL_PATH])
            else:  # Linux
                subprocess.run(["xdg-open", MODEL_PATH])

    def _open_program_folder(self):
        """打开程序文件夹"""
        if os.path.exists(BIN_PATH):
            # 根据操作系统打开文件夹
            if sys.platform == "win32":
                os.startfile(BIN_PATH)
            elif sys.platform == "darwin":  # macOS
                subprocess.run(["open", BIN_PATH])
            else:  # Linux
                subprocess.run(["xdg-open", BIN_PATH])

    def _finish_program_installation(self):
        """完成程序安装"""
        if getattr(self, "_pending_program", None):
            cfg.set(cfg.faster_whisper_program, str(self._pending_program))
            self._pending_program = None
        InfoBar.success(
            self.tr("安装完成"),
            self.tr("Faster Whisper 程序已安装成功"),
            duration=3000,
            parent=self,
        )
        self.accept()
        self._cleanup_installation()

    def _on_unzip_error(self, error_msg):
        """处理解压错误"""
        InfoBar.error(self.tr("安装失败"), error_msg, duration=3000, parent=self)
        self._cleanup_installation()

    def _cleanup_installation(self):
        """清理安装状态"""
        self._pending_program = None
        FasterWhisperDownloadDialog.is_downloading = False
        self._set_all_download_buttons_enabled(True)
        self.progress_bar.hide()
        self.progress_label.hide()


class FasterWhisperSettingWidget(QWidget):
    _applying_preset = False

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setup_ui()
        self._connect_signals()

    def showEvent(self, a0: QShowEvent) -> None:
        super().showEvent(a0)
        try:
            resolve_program(cfg.faster_whisper_program.value, cfg.faster_whisper_device.value)
        except EnvironmentError as error:
            self.show_error_info(str(error))
            self._show_model_manager()
        return

    def setup_ui(self):
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)

        # 创建单向滚动区域和容器
        self.scrollArea = SingleDirectionScrollArea(orient=Qt.Vertical, parent=self)
        self.scrollArea.setStyleSheet(
            "QScrollArea{background: transparent; border: none}"
        )

        self.container = QWidget(self)
        self.container.setStyleSheet("QWidget{background: transparent}")
        self.containerLayout = QVBoxLayout(self.container)
        self.containerLayout.setContentsMargins(0, 0, 0, 0)

        self.setting_group = SettingCardGroup(
            self.tr("Faster Whisper 设置"), self
        )

        self.program_card = LineEditSettingCard(
            cfg.faster_whisper_program, FIF.FOLDER, self.tr("程序路径"),
            self.tr("选择完整的 XXL 安装目录中的程序，可切换备份版和候选版"),
            "faster-whisper-xxl.exe", self.setting_group,
        )
        self.preset_card = MyComboBoxSettingCard(
            FIF.SETTING, self.tr("转录预设"),
            self.tr("可选通用或“轻声对白”场景预设，切换前请先下载对应模型"),
            ["自定义", *PRESETS], self.setting_group,
        )
        self.preset_card.setCurrentText(cfg.faster_whisper_preset.value)
        self.batched_card = SwitchSettingCard(
            FIF.SPEED_HIGH, self.tr("GPU 批量推理"),
            self.tr("并行处理语音片段；关闭后按顺序识别"),
            cfg.faster_whisper_batched, self.setting_group,
        )
        self.batch_size_card = ComboBoxSettingCard(
            cfg.faster_whisper_batch_size, FIF.SPEED_HIGH, self.tr("批量大小"),
            self.tr("16、32 用于测试吞吐上限，实际速度与显存占用取决于模型和素材"),
            [str(size) for size in BATCH_SIZES], self.setting_group,
        )
        self.auto_reduce_card = SwitchSettingCard(
            FIF.SYNC, self.tr("显存不足时自动降低批量"),
            self.tr("批量逐次减半至 1；性能基准测试时关闭"),
            cfg.faster_whisper_auto_reduce_batch, self.setting_group,
        )

        # 模型选择
        self.model_card = ComboBoxSettingCard(
            cfg.faster_whisper_model,
            FIF.ROBOT,
            self.tr("模型"),
            self.tr("选择 Faster Whisper 模型"),
            [model.value for model in FasterWhisperModelEnum],
            self.setting_group,
        )

        # Show supported models; downloads are checked before a task or preset.

        # 创建管理模型卡片
        self.manage_model_card = HyperlinkCard(
            "",  # 无链接
            self.tr("管理模型"),
            FIF.DOWNLOAD,  # 使用下载图标
            self.tr("模型管理"),
            self.tr("下载或更新 Faster Whisper 模型"),
            self.setting_group,  # 添加到设置组
        )

        # 语言选择
        self.language_card = ComboBoxSettingCard(
            cfg.transcribe_language,
            FIF.LANGUAGE,
            self.tr("源语言"),
            self.tr("音频的源语言"),
            [lang.value for lang in TranscribeLanguageEnum],
            self.setting_group,
        )
        self.language_card.comboBox.setMaxVisibleItems(6)

        # 设备选择
        self.device_card = ComboBoxSettingCard(
            cfg.faster_whisper_device,
            FIF.IOT,
            self.tr("运行设备"),
            self.tr("模型运行设备"),
            ["cuda", "cpu"],
            self.setting_group,
        )
        # _, available_devices = check_faster_whisper_exists()
        # if "GPU" not in available_devices:
        #     self.device_card.comboBox.removeItem(0)

        # VAD设置组
        self.vad_group = SettingCardGroup(self.tr("语音检测与音频预处理"), self)

        # 统一的人声分离模式选择（避免先降采样单声道再分离的陷阱）
        self._syncing_vocal_mode = False
        self._vocal_modes = [
            ("off", self.tr("不分离（推荐轻声/耳语）"),
             self.tr("直接识别原音轨，避免人声分离器把轻声或耳语对白当底噪抹掉")),
            ("source_mdx", self.tr("原声轨分离人声（推荐有BGM）"),
             self.tr("保留原始声道和采样率再交给 MDX-Kim2 分离，减少漏句")),
            ("mono_mdx", self.tr("单声道降采样分离（兼容）"),
             self.tr("先转为 16kHz 单声道再做 MDX 分离，临时音频较小但可能损失轻声")),
        ]
        self.vocal_separation_card = MyComboBoxSettingCard(
            FIF.MUSIC,
            self.tr("人声分离模式"),
            self._vocal_modes[0][2],
            [item[1] for item in self._vocal_modes],
            self.vad_group,
        )

        # 轻声对白增强（--ff_speechnorm）
        self.ff_speechnorm_card = SwitchSettingCard(
            FIF.VOLUME,
            self.tr("轻声对白增强"),
            self.tr("识别前动态放大低音量语音（--ff_speechnorm），减少轻声被 VAD 判为静音"),
            cfg.faster_whisper_ff_speechnorm,
            self.vad_group,
        )

        # VAD过滤开关
        self.vad_filter_card = SwitchSettingCard(
            FIF.CHECKBOX,
            self.tr("VAD过滤"),
            self.tr("过滤无人声语音片断，减少幻觉"),
            cfg.faster_whisper_vad_filter,
            self.vad_group,
        )

        # VAD阈值
        self.vad_threshold_card = DoubleSpinBoxSettingCard(
            cfg.faster_whisper_vad_threshold,
            FIF.VOLUME,
            self.tr("VAD阈值"),
            self.tr("语音概率阈值，高于此值视为语音；轻声对白建议降至 0.25"),
            minimum=0.00,
            maximum=1.00,
            decimals=2,
            step=0.05,
        )

        # VAD方法
        self.vad_method_card = ComboBoxSettingCard(
            cfg.faster_whisper_vad_method,
            FIF.MUSIC,
            self.tr("VAD方法"),
            self.tr("选择VAD检测方法"),
            [method.value for method in VadMethodEnum],
            self.vad_group,
        )

        # 其他设置组
        self.other_group = SettingCardGroup(self.tr("其他设置"), self)

        # 单词时间戳
        self.one_word_card = SwitchSettingCard(
            FIF.UNIT,
            self.tr("单字时间戳"),
            self.tr("开启生成单字级时间戳；关闭后使用原始分段断句"),
            cfg.faster_whisper_one_word,
            self.other_group,
        )

        # 提示词
        self.prompt_card = LineEditSettingCard(
            cfg.faster_whisper_prompt,
            FIF.CHAT,
            self.tr("提示词"),
            self.tr("可选的提示词（日语专名建议放在字幕编辑器的“文稿提示”中校对，默认留空）"),
            "",
            self.other_group,
        )

        # 添加模型设置组的卡片
        self.setting_group.addSettingCard(self.program_card)
        self.setting_group.addSettingCard(self.preset_card)
        self.setting_group.addSettingCard(self.model_card)
        self.setting_group.addSettingCard(self.manage_model_card)
        self.setting_group.addSettingCard(self.device_card)
        self.setting_group.addSettingCard(self.language_card)
        self.setting_group.addSettingCard(self.batched_card)
        self.setting_group.addSettingCard(self.batch_size_card)
        self.setting_group.addSettingCard(self.auto_reduce_card)

        # 添加语音检测与音频预处理组的卡片
        self.vad_group.addSettingCard(self.vocal_separation_card)
        self.vad_group.addSettingCard(self.ff_speechnorm_card)
        self.vad_group.addSettingCard(self.vad_filter_card)
        self.vad_group.addSettingCard(self.vad_threshold_card)
        self.vad_group.addSettingCard(self.vad_method_card)

        # 添加其他设置的卡片
        self.other_group.addSettingCard(self.one_word_card)
        self.other_group.addSettingCard(self.prompt_card)

        # 将所有设置组添加到容器布局
        self.containerLayout.addWidget(self.setting_group)
        self.containerLayout.addWidget(self.vad_group)
        self.hallucination_group = HallucinationSettingGroup(self)
        self.containerLayout.addWidget(self.hallucination_group)
        self.containerLayout.addWidget(self.other_group)
        self.containerLayout.addStretch(1)

        # 设置组件最小宽度
        self.model_card.comboBox.setMinimumWidth(200)
        self.device_card.comboBox.setMinimumWidth(200)
        self.language_card.comboBox.setMinimumWidth(200)
        self.vad_method_card.comboBox.setMinimumWidth(200)
        self.vocal_separation_card.comboBox.setMinimumWidth(240)
        self.prompt_card.lineEdit.setMinimumWidth(200)

        # 设置滚动区域
        self.scrollArea.setWidget(self.container)
        self.scrollArea.setWidgetResizable(True)

        # 将滚动区域添加到主布局
        self.main_layout.addWidget(self.scrollArea)

    def _connect_signals(self):
        """连接信号"""
        self.manage_model_card.linkButton.clicked.connect(self._show_model_manager)
        self.vad_filter_card.checkedChanged.connect(self._on_vad_filter_changed)
        self.vocal_separation_card.currentIndexChanged.connect(self._on_vocal_mode_changed)
        cfg.faster_whisper_ff_mdx_kim2.valueChanged.connect(self._sync_vocal_mode_from_cfg)
        cfg.faster_whisper_preserve_source_audio.valueChanged.connect(self._sync_vocal_mode_from_cfg)
        self.preset_card.currentTextChanged.connect(lambda name: cfg.set(cfg.faster_whisper_preset, name))
        cfg.faster_whisper_preset.valueChanged.connect(self._apply_preset)
        for item in (
            cfg.faster_whisper_model, cfg.faster_whisper_device,
            cfg.faster_whisper_batched, cfg.faster_whisper_batch_size,
            cfg.faster_whisper_vad_method, cfg.faster_whisper_vad_threshold,
            cfg.faster_whisper_vad_filter, cfg.transcribe_language,
            cfg.faster_whisper_ff_speechnorm,
        ):
            item.valueChanged.connect(self._mark_custom)
        cfg.faster_whisper_device.valueChanged.connect(self._update_batch_controls)
        cfg.faster_whisper_batched.valueChanged.connect(self._update_batch_controls)
        self._update_batch_controls()
        self._on_vad_filter_changed(cfg.faster_whisper_vad_filter.value)
        self._sync_vocal_mode_from_cfg()

    def _sync_vocal_mode_from_cfg(self, *_):
        if self._syncing_vocal_mode:
            return
        self._syncing_vocal_mode = True
        try:
            if not cfg.faster_whisper_ff_mdx_kim2.value:
                index = 0
            elif cfg.faster_whisper_preserve_source_audio.value:
                index = 1
            else:
                index = 2
            self.vocal_separation_card.setCurrentIndex(index)
            self.vocal_separation_card.setContent(self._vocal_modes[index][2])
        finally:
            self._syncing_vocal_mode = False

    def _on_vocal_mode_changed(self, index: int):
        if self._syncing_vocal_mode or not 0 <= index < len(self._vocal_modes):
            return
        self._syncing_vocal_mode = True
        try:
            mode, _label, desc = self._vocal_modes[index]
            self.vocal_separation_card.setContent(desc)
            if mode == "off":
                cfg.set(cfg.faster_whisper_ff_mdx_kim2, False)
            elif mode == "source_mdx":
                cfg.set(cfg.faster_whisper_preserve_source_audio, True)
                cfg.set(cfg.faster_whisper_ff_mdx_kim2, True)
            else:
                cfg.set(cfg.faster_whisper_preserve_source_audio, False)
                cfg.set(cfg.faster_whisper_ff_mdx_kim2, True)
        finally:
            self._syncing_vocal_mode = False
        if not self._applying_preset and cfg.faster_whisper_preset.value == "轻声对白":
            cfg.set(cfg.faster_whisper_preset, "自定义")

    def _update_batch_controls(self, *_):
        cuda = cfg.faster_whisper_device.value == "cuda"
        enabled = cuda and cfg.faster_whisper_batched.value
        self.batched_card.setEnabled(cuda)
        self.batch_size_card.setEnabled(enabled)
        self.auto_reduce_card.setEnabled(enabled)

    def _mark_custom(self, *_):
        if not self._applying_preset:
            cfg.set(cfg.faster_whisper_preset, "自定义")

    def _apply_preset(self, name):
        # Another open settings page can already have rejected this selection.
        if name != cfg.faster_whisper_preset.value:
            return
        with QSignalBlocker(self.preset_card.comboBox):
            self.preset_card.setCurrentText(name)
        if name not in PRESETS or self._applying_preset:
            return
        preset = PRESETS[name]
        if not (Path(MODEL_PATH) / f"faster-whisper-{preset['model']}" / "model.bin").is_file():
            cfg.set(cfg.faster_whisper_preset, "自定义")
            self.show_error_info(self.tr("请先在模型管理中下载模型：") + preset["model"])
            return
        FasterWhisperSettingWidget._applying_preset = True
        try:
            cfg.set(cfg.faster_whisper_model, FasterWhisperModelEnum(preset["model"]))
            cfg.set(cfg.faster_whisper_device, "cuda")
            cfg.set(cfg.faster_whisper_batched, preset["batched"])
            cfg.set(cfg.faster_whisper_batch_size, preset["batch_size"])
            cfg.set(cfg.faster_whisper_vad_filter, True)
            cfg.set(cfg.faster_whisper_vad_method, VadMethodEnum.SILERO_V4)
            cfg.set(cfg.faster_whisper_vad_threshold, preset.get("vad_threshold", 0.4))
            cfg.set(cfg.transcribe_language, TranscribeLanguageEnum("日本語"))
            if "ff_mdx_kim2" in preset:
                cfg.set(cfg.faster_whisper_ff_mdx_kim2, preset["ff_mdx_kim2"])
            cfg.set(cfg.faster_whisper_ff_speechnorm, preset.get("ff_speechnorm", False))
        finally:
            FasterWhisperSettingWidget._applying_preset = False
        self._sync_vocal_mode_from_cfg()

    def _on_vad_filter_changed(self, checked: bool):
        """VAD过滤开关状态改变时的处理"""
        self.vad_threshold_card.setEnabled(checked)
        self.vad_method_card.setEnabled(checked)

    def _show_model_manager(self):
        """显示模型管理对话框"""
        dialog = FasterWhisperDownloadDialog(self.window(), self)
        dialog.exec_()

    def show_error_info(self, error_msg):
        """显示错误信息"""
        from qfluentwidgets import InfoBar, InfoBarPosition

        InfoBar.error(
            title=self.tr("错误"),
            content=error_msg,
            parent=self.window(),
            duration=5000,
            position=InfoBarPosition.BOTTOM,
        )

    def check_faster_whisper_model(self):
        """检查选定的Faster Whisper模型是否存在

        Returns:
            bool: 如果模型存在且配置正确返回True，否则返回False
        """
        try:
            resolve_program(cfg.faster_whisper_program.value, cfg.faster_whisper_device.value)
        except EnvironmentError as error:
            self.show_error_info(str(error))
            return False

        model_value = cfg.faster_whisper_model.value.value
        # 检查模型配置是否存在
        model_config = next(
            (
                m
                for m in FASTER_WHISPER_MODELS
                if m["label"].lower() == model_value.lower()
            ),
            None,
        )
        if not model_config:
            self.show_error_info(self.tr("模型配置不存在"))
            return False

        model_path = MODEL_PATH / model_config["value"]
        model_files = model_path / "model.bin"
        # 检查模型文件是否存在
        if not model_files.is_file():
            self.show_error_info(self.tr("模型文件不存在: ") + model_value)
            return False
        return True
