from PyQt5.QtCore import Qt, QUrl, pyqtSignal
from PyQt5.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QComboBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QProgressBar,
    QFileDialog,
    QSizePolicy,
)
from PyQt5.QtGui import QDesktopServices, QColor, QFont
from qfluentwidgets import (
    ComboBox,
    CaptionLabel,
    PushButton,
    TableWidget,
    ProgressBar,
    PrimaryPushButton,
    InfoBar,
    InfoBarPosition,
    RoundMenu,
    Action,
    FluentIcon as FIF,
)
import os
from pathlib import Path

from app.common.config import cfg
from app.core.task_factory import TaskFactory

from app.thread.batch_process_thread import (
    BatchProcessThread,
    BatchTask,
    BatchTaskStatus,
)
from app.core.entities import (
    SupportedAudioFormats,
    SupportedVideoFormats,
    SupportedSubtitleFormats,
)
from app.core.entities import BatchTaskType, BatchTaskStatus
from app.components.page_style import (
    CONTROL_HEIGHT,
    PAGE_MARGINS,
    PAGE_SPACING,
    PageHeader,
    RADIUS_MD,
    apply_page_font,
    apply_table_polish,
    mono_font,
)


class TaskProgressCell(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(8)
        self.bar = ProgressBar(self)
        self.percent = CaptionLabel("0%", self)
        self.percent.setFont(mono_font(12))
        self.percent.setFixedWidth(44)
        self.percent.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(self.bar, 1)
        layout.addWidget(self.percent)

    def setValue(self, value):
        value = max(0, min(int(value), 100))
        self.bar.setValue(value)
        self.percent.setText(f"{value}%")


class BatchProcessInterface(QWidget):
    open_review_requested = pyqtSignal(str, str)  # subtitle_path, video_path

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("batchProcessInterface")
        self.setWindowTitle(self.tr("批量处理"))
        self.setAcceptDrops(True)
        self.batch_thread = BatchProcessThread()

        self.init_ui()
        self.setup_connections()
        apply_page_font(self)

    def init_ui(self):
        # 创建主布局
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(*PAGE_MARGINS)
        main_layout.setSpacing(PAGE_SPACING)
        self.page_header = PageHeader(self.tr("批量处理"), self.tr("添加多个文件，按队列完成转录与字幕处理"), self)
        main_layout.addWidget(self.page_header)

        # 顶部控制区域
        top_layout = QHBoxLayout()
        top_layout.setSpacing(8)

        # 任务类型选择（仅影响后续添加的文件，不影响列表中已有任务）
        self.task_type_combo = ComboBox()
        self.task_type_combo.addItems([str(task_type) for task_type in BatchTaskType])
        self.task_type_combo.setCurrentText(str(BatchTaskType.FULL_PROCESS))
        self.task_type_combo.setToolTip(self.tr("选择新添加文件的处理类型，不会影响已在列表中的任务"))

        # 控制按钮
        self.add_file_btn = PushButton("添加文件", icon=FIF.ADD)
        self.start_all_btn = PrimaryPushButton("开始处理", icon=FIF.PLAY)
        self.clear_btn = PushButton("清空列表", icon=FIF.DELETE)
        for control in (self.task_type_combo, self.add_file_btn, self.start_all_btn, self.clear_btn):
            control.setFixedHeight(CONTROL_HEIGHT)

        # 添加到顶部布局
        top_layout.addWidget(self.task_type_combo)
        top_layout.addWidget(self.add_file_btn)
        top_layout.addWidget(self.clear_btn)

        top_layout.addStretch()
        top_layout.addWidget(self.start_all_btn)

        # 创建任务表格
        self.task_table = TableWidget()
        self.task_table.setColumnCount(4)
        self.task_table.setHorizontalHeaderLabels(["文件名", "任务类型", "进度", "状态"])

        # 设置表格样式
        self.task_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.task_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.task_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self.task_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Fixed)
        self.task_table.setColumnWidth(1, 110)
        self.task_table.setColumnWidth(2, 180)
        self.task_table.setColumnWidth(3, 160)

        # 设置行高
        self.task_table.verticalHeader().setDefaultSectionSize(40)  # 设置默认行高

        # 设置表格边框与统一表头样式
        apply_table_polish(self.task_table, radius=RADIUS_MD)

        # 设置表格不可编辑
        self.task_table.setEditTriggers(QTableWidget.NoEditTriggers)

        # 设置表格大小策略
        self.task_table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.task_table.setMinimumHeight(200)

        # 连接双击信号
        self.task_table.doubleClicked.connect(self.on_table_double_clicked)

        # 添加到主布局
        main_layout.addLayout(top_layout)
        main_layout.addWidget(self.task_table)

        # 连接信号
        self.add_file_btn.clicked.connect(self.on_add_file_clicked)
        self.start_all_btn.clicked.connect(self.start_all_tasks)
        self.clear_btn.clicked.connect(self.clear_tasks)
        self.task_type_combo.currentTextChanged.connect(self.on_task_type_changed)

    def setup_connections(self):
        # 批处理线程信号连接
        self.batch_thread.task_progress.connect(self.update_task_progress)
        self.batch_thread.task_error.connect(self.on_task_error)
        self.batch_thread.task_completed.connect(self.on_task_completed)
        self.batch_thread.task_needs_review.connect(self.on_task_needs_review)

        # 表格右键菜单
        self.task_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.task_table.customContextMenuRequested.connect(self.show_context_menu)

    def on_add_file_clicked(self):
        task_type = BatchTaskType(self.task_type_combo.currentText())
        file_filter = ""
        if task_type in [
            BatchTaskType.TRANSCRIBE,
            BatchTaskType.TRANS_SUB,
            BatchTaskType.FULL_PROCESS,
        ]:
            # 获取所有支持的音视频格式
            audio_formats = [f"*.{fmt.value}" for fmt in SupportedAudioFormats]
            video_formats = [f"*.{fmt.value}" for fmt in SupportedVideoFormats]
            formats = audio_formats + video_formats
            file_filter = f"音视频文件 ({' '.join(formats)})"
        elif task_type == BatchTaskType.SUBTITLE:
            # 获取所有支持的字幕格式
            subtitle_formats = [f"*.{fmt.value}" for fmt in SupportedSubtitleFormats]
            file_filter = f"字幕文件 ({' '.join(subtitle_formats)})"

        files, _ = QFileDialog.getOpenFileNames(self, "选择文件", "", file_filter)
        if files:
            self.add_files(files)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        files = [url.toLocalFile() for url in event.mimeData().urls()]
        self.add_files(files)

    def add_files(self, file_paths):
        task_type = BatchTaskType(self.task_type_combo.currentText())

        # 检查文件是否存在并收集不存在的文件
        non_existent_files = []
        valid_files = []
        for file_path in file_paths:
            if not os.path.exists(file_path):
                non_existent_files.append(os.path.basename(file_path))
            else:
                valid_files.append(file_path)

        # 如果有不存在的文件，显示警告
        if non_existent_files:
            InfoBar.warning(
                title="文件不存在",
                content=f"以下文件不存在：\n{', '.join(non_existent_files)}",
                duration=3000,
                position=InfoBarPosition.TOP,
                parent=self,
            )

        # 如果没有有效文件，直接返回
        if not valid_files:
            return

        # 对有效文件按文件名排序
        valid_files.sort(key=lambda x: os.path.basename(x).lower())

        # 如果表格为空，自动检测文件类型并设置任务类型
        if self.task_table.rowCount() == 0 and self.task_type_combo.currentIndex() == 0:
            first_file = valid_files[0].lower()
            is_subtitle = any(
                first_file.endswith(f".{fmt.value}") for fmt in SupportedSubtitleFormats
            )
            is_media = any(
                first_file.endswith(f".{fmt.value}") for fmt in SupportedAudioFormats
            ) or any(
                first_file.endswith(f".{fmt.value}") for fmt in SupportedVideoFormats
            )
            if is_subtitle:
                self.task_type_combo.setCurrentText(str(BatchTaskType.SUBTITLE))
                task_type = BatchTaskType.SUBTITLE
            # elif is_media:
            #     self.task_type_combo.setCurrentText(str(BatchTaskType.FULL_PROCESS))
            #     task_type = BatchTaskType.FULL_PROCESS

        # 过滤文件类型
        valid_files = self.filter_files(valid_files, task_type)

        if not valid_files:
            InfoBar.warning(
                title="无效文件",
                content=f"请选择正确的文件类型",
                duration=3000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return

        for file_path in valid_files:
            # 检查是否已存在相同任务
            exists = False
            for row in range(self.task_table.rowCount()):
                if self.task_table.item(row, 0).toolTip() == file_path:
                    exists = True
                    InfoBar.warning(
                        title="任务已存在",
                        content=f"任务已存在",
                        duration=2000,
                        position=InfoBarPosition.TOP_RIGHT,
                        parent=self,
                    )
                    break

            if not exists:
                self.add_task_to_table(file_path, task_type)

    def _row_task_type(self, row: int) -> BatchTaskType:
        item = self.task_table.item(row, 0)
        bound = item.data(Qt.UserRole) if item is not None else None
        if isinstance(bound, BatchTaskType):
            return bound
        return BatchTaskType(self.task_type_combo.currentText())

    def _find_row(self, file_path: str) -> int:
        for row in range(self.task_table.rowCount()):
            item = self.task_table.item(row, 0)
            if item is not None and item.toolTip() == file_path:
                return row
        return -1

    def filter_files(self, file_paths, task_type: BatchTaskType):
        valid_extensions = {}

        # 根据任务类型设置有效的扩展名
        if task_type in [
            BatchTaskType.TRANSCRIBE,
            BatchTaskType.TRANS_SUB,
            BatchTaskType.FULL_PROCESS,
        ]:
            valid_extensions = {f".{fmt.value}" for fmt in SupportedAudioFormats} | {
                f".{fmt.value}" for fmt in SupportedVideoFormats
            }
        elif task_type == BatchTaskType.SUBTITLE:
            valid_extensions = {f".{fmt.value}" for fmt in SupportedSubtitleFormats}

        return [
            f
            for f in file_paths
            if any(f.lower().endswith(ext) for ext in valid_extensions)
        ]

    def add_task_to_table(self, file_path, task_type: BatchTaskType = None):
        bound_type = task_type or BatchTaskType(self.task_type_combo.currentText())
        row = self.task_table.rowCount()
        self.task_table.insertRow(row)

        # 文件名（将任务类型绑定到当前行）
        file_name = QTableWidgetItem(os.path.basename(file_path))
        file_name.setToolTip(file_path)
        file_name.setData(Qt.UserRole, bound_type)
        self.task_table.setItem(row, 0, file_name)

        # 任务类型
        type_item = QTableWidgetItem(str(bound_type))
        type_item.setTextAlignment(Qt.AlignCenter)
        self.task_table.setItem(row, 1, type_item)

        # 进度条
        progress_bar = TaskProgressCell()
        self.task_table.setCellWidget(row, 2, progress_bar)

        # 状态
        status = QTableWidgetItem(str(BatchTaskStatus.WAITING))
        status.setTextAlignment(Qt.AlignCenter)
        self.task_table.setItem(row, 3, status)

    def show_context_menu(self, pos):
        row = self.task_table.rowAt(pos.y())
        if row < 0:
            return

        menu = RoundMenu(parent=self)
        file_path = self.task_table.item(row, 0).toolTip()
        status = self.task_table.item(row, 3).text()
        task = self.batch_thread.current_tasks.get(file_path)
        is_needs_review = bool(
            (task is not None and task.status == BatchTaskStatus.NEEDS_REVIEW)
            or status.startswith(str(BatchTaskStatus.NEEDS_REVIEW))
        )

        if is_needs_review:
            review_action = Action(FIF.EDIT, "打开审校补翻")
            review_action.triggered.connect(lambda: self._open_task_in_review(file_path))
            menu.addAction(review_action)

            resume_action = Action(FIF.PLAY, "补齐后仅继续合成")
            resume_action.triggered.connect(lambda: self.resume_synthesis_task(file_path))
            menu.addAction(resume_action)
        else:
            start_action = Action(FIF.PLAY, "重试" if status == str(BatchTaskStatus.FAILED) else "开始")
            start_action.triggered.connect(lambda: self.start_task(file_path))
            if status not in (str(BatchTaskStatus.WAITING), str(BatchTaskStatus.FAILED)):
                start_action.setEnabled(False)
            menu.addAction(start_action)

        cancel_action = Action(FIF.CLOSE, "取消")
        cancel_action.triggered.connect(lambda: self.cancel_task(file_path))
        menu.addAction(cancel_action)

        menu.addSeparator()
        open_folder_action = Action(FIF.FOLDER, "打开输出文件夹")
        open_folder_action.triggered.connect(lambda: self.open_output_folder(file_path))
        menu.addAction(open_folder_action)

        menu.exec_(self.task_table.viewport().mapToGlobal(pos))

    def _open_task_in_review(self, file_path: str):
        task = self.batch_thread.current_tasks.get(file_path)
        sub_path = (
            (task.source_subtitle_path if task and task.source_subtitle_path and Path(task.source_subtitle_path).is_file() else None)
            or (task.subtitle_output_path if task and task.subtitle_output_path and Path(task.subtitle_output_path).is_file() else None)
        )
        if not sub_path:
            InfoBar.warning("无法打开审校", "找不到该任务的字幕文件", duration=3000, parent=self)
            return
        self.open_review_requested.emit(str(sub_path), str(file_path))

    def open_output_folder(self, file_path: str):
        task = self.batch_thread.current_tasks.get(file_path)
        row = self._find_row(file_path)
        task_type = (
            task.task_type
            if task
            else (self._row_task_type(row) if row >= 0 else BatchTaskType(self.task_type_combo.currentText()))
        )
        if task and task.subtitle_output_path:
            directory = Path(task.subtitle_output_path).parent
        elif task_type in (BatchTaskType.TRANS_SUB, BatchTaskType.FULL_PROCESS):
            isolated = TaskFactory.work_project_dir(file_path) / "subtitle"
            legacy = Path(cfg.work_dir.value) / Path(file_path).stem / "subtitle"
            directory = isolated if isolated.is_dir() or not legacy.is_dir() else legacy
        else:
            directory = Path(file_path).parent
        if directory.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory.resolve())))
        else:
            InfoBar.warning("输出文件夹尚未生成", str(directory), duration=3000, parent=self)

    def update_task_progress(self, file_path: str, progress: int, status: str):
        row = self._find_row(file_path)
        if row >= 0:
            self.task_table.cellWidget(row, 2).setValue(progress)
            self.task_table.item(row, 3).setText(status)

    def on_task_error(self, file_path: str, error: str):
        row = self._find_row(file_path)
        if row >= 0:
            status_item = self.task_table.item(row, 3)
            status_item.setText(str(BatchTaskStatus.FAILED))
            status_item.setToolTip(error)
            self.task_table.cellWidget(row, 2).bar.error()

    def on_task_needs_review(self, file_path: str, missing_count: int):
        row = self._find_row(file_path)
        if row >= 0:
            status_item = self.task_table.item(row, 3)
            status_item.setText(self.tr(f"待补翻（{missing_count} 行）"))
            task = self.batch_thread.current_tasks.get(file_path)
            lines = []
            if task and task.untranslated_rows:
                lines.append(f"缺译行：第 {', '.join(task.untranslated_rows[:12])} 行")
            if task and task.review_rows:
                lines.extend(
                    f"第 {entry['row_key']} 行：{entry['reason']}"
                    for entry in task.review_rows[:10]
                    if entry.get("row_key")
                )
            lines.append("右键可「打开审校补翻」，补齐保存后点「补齐后仅继续合成」")
            status_item.setToolTip("\n".join(lines))
            self.task_table.cellWidget(row, 2).setValue(66)

    def on_task_completed(self, file_path: str):
        row = self._find_row(file_path)
        if row >= 0:
            item = self.task_table.item(row, 3)
            item.setText(str(BatchTaskStatus.COMPLETED))
            task = self.batch_thread.current_tasks.get(file_path)
            if task and task.review_rows:
                keys = {entry["row_key"] for entry in task.review_rows}
                item.setText(self.tr(f"已完成 · {len(keys)} 行待复核"))
                item.setToolTip("\n".join(f"第 {entry['row_key']} 行：{entry['reason']}" for entry in task.review_rows))
            else:
                item.setToolTip("")
            self.task_table.cellWidget(row, 2).setValue(100)

    def start_all_tasks(self):
        # 检查是否有任务
        if self.task_table.rowCount() == 0:
            InfoBar.warning(
                title="无任务",
                content="请先添加需要处理的文件",
                duration=2000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return

        # 检查是否有等待处理的任务
        waiting_tasks = 0
        for row in range(self.task_table.rowCount()):
            if self.task_table.item(row, 3).text() == str(BatchTaskStatus.WAITING):
                waiting_tasks += 1

        if waiting_tasks == 0:
            InfoBar.warning(
                title="无待处理任务",
                content="所有任务已经在处理或已完成",
                duration=2000,
                position=InfoBarPosition.TOP,
                parent=self,
            )
            return

        # 显示开始处理的提示
        InfoBar.success(
            title="开始处理",
            content=f"开始处理 {waiting_tasks} 个任务",
            duration=2000,
            position=InfoBarPosition.TOP,
            parent=self,
        )
        # 开始处理任务（每条任务使用其绑定类型）
        for row in range(self.task_table.rowCount()):
            file_path = self.task_table.item(row, 0).toolTip()
            status = self.task_table.item(row, 3).text()
            if status == str(BatchTaskStatus.WAITING):
                task_type = self._row_task_type(row)
                batch_task = BatchTask(file_path, task_type)
                self.batch_thread.add_task(batch_task)

    def resume_synthesis_task(self, file_path: str, *, force: bool = False) -> bool:
        if not self.batch_thread.resume_synthesis(file_path, force=force):
            task = self.batch_thread.current_tasks.get(file_path)
            if task is not None and task.untranslated_rows:
                rows_preview = ", ".join(task.untranslated_rows[:10])
                InfoBar.warning(
                    title="仍有缺译行未补齐",
                    content=f"第 {rows_preview} 行仍缺少译文，请先右键「打开审校补翻」补齐并保存后再继续合成",
                    duration=4500,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
            return False
        row = self._find_row(file_path)
        if row >= 0:
            cell = self.task_table.cellWidget(row, 2)
            cell.bar.resume()
            cell.setValue(66)
            status = self.task_table.item(row, 3)
            status.setText(self.tr("等待合成"))
            status.setToolTip("")
        InfoBar.success(
            title="继续合成",
            content=f"已加入仅合成队列：{os.path.basename(file_path)}",
            duration=2000,
            position=InfoBarPosition.TOP,
            parent=self,
        )
        return True

    def start_task(self, file_path: str):
        previous = self.batch_thread.current_tasks.get(file_path)
        if previous is not None and previous.status == BatchTaskStatus.NEEDS_REVIEW:
            self.resume_synthesis_task(file_path)
            return
        row = self._find_row(file_path)
        task_type = (
            previous.task_type
            if previous
            else (self._row_task_type(row) if row >= 0 else BatchTaskType(self.task_type_combo.currentText()))
        )
        if not self.batch_thread.add_task(BatchTask(file_path, task_type)):
            return
        if row >= 0:
            cell = self.task_table.cellWidget(row, 2)
            cell.bar.resume()
            cell.setValue(0)
            status = self.task_table.item(row, 3)
            status.setText(str(BatchTaskStatus.WAITING))
            status.setToolTip("")
        file_name = os.path.basename(file_path)
        InfoBar.success(
            title="开始处理",
            content=f"开始处理文件：{file_name}",
            duration=2000,
            position=InfoBarPosition.TOP,
            parent=self,
        )

    @property
    def is_processing(self) -> bool:
        return any(task.status in (BatchTaskStatus.WAITING, BatchTaskStatus.RUNNING)
                   for task in self.batch_thread.current_tasks.values())

    def cancel_task(self, file_path: str):
        self.batch_thread.stop_task(file_path)
        row = self._find_row(file_path)
        if row >= 0:
            self.task_table.removeRow(row)

    def clear_tasks(self):
        self.batch_thread.stop_all()
        self.task_table.setRowCount(0)

    def on_task_type_changed(self, task_type):
        # 仅更新后续添加文件所使用的默认任务类型，不取消或清空已有任务
        self.add_file_btn.setToolTip(
            self.tr(f"按「{task_type}」添加文件（不影响列表中已有任务）")
        )

    def closeEvent(self, event):
        self.batch_thread.stop_all()
        super().closeEvent(event)

    def on_table_double_clicked(self, index):
        """处理表格双击事件"""
        row = index.row()
        file_path = self.task_table.item(row, 0).toolTip()
        self.open_output_folder(file_path)
