import json
from copy import copy
from dataclasses import asdict
from PyQt5.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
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
    QMessageBox,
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
    FlowLayout,
)
import os
from pathlib import Path

from app.common.config import cfg
from app.config import APPDATA_PATH
from app.core.task_factory import TaskFactory
from app.core.subtitle_processor.translation_state import atomic_write_json
from app.core.utils.logger import setup_logger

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
from app.core.entities import BatchTaskType, SubtitleConfig, SynthesisConfig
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


logger = setup_logger("batch_process_interface")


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
        self._paused_tasks: dict[str, BatchTask] = {}
        self._home_conflict_checker = None
        self._queue_path = APPDATA_PATH / "batch_queue.json"
        self._restoring_queue = False
        self._closing = False

        self.init_ui()
        self.setup_connections()
        self._load_queue()
        apply_page_font(self)

    def init_ui(self):
        # 创建主布局
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(*PAGE_MARGINS)
        main_layout.setSpacing(PAGE_SPACING)
        self.page_header = PageHeader(self.tr("批量处理"), self.tr("添加多个文件，按队列完成转录与字幕处理"), self)
        main_layout.addWidget(self.page_header)

        # 顶部控制区域
        toolbar = QWidget(self)
        top_layout = FlowLayout(toolbar)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setHorizontalSpacing(8)
        top_layout.setVerticalSpacing(6)

        # 任务类型选择（仅影响后续添加的文件，不影响列表中已有任务）
        self.task_type_combo = ComboBox()
        self.task_type_combo.addItems([str(task_type) for task_type in BatchTaskType])
        self.task_type_combo.setCurrentText(str(BatchTaskType.FULL_PROCESS))
        self.task_type_combo.setToolTip(self.tr("选择新添加文件的处理类型，不会影响已在列表中的任务"))

        # 控制按钮
        self.add_file_btn = PushButton("添加文件", icon=FIF.ADD)
        self.start_all_btn = PrimaryPushButton("开始处理", icon=FIF.PLAY)
        self.clear_btn = PushButton("清空列表", icon=FIF.DELETE)
        self.stop_all_btn = PushButton(self.tr("停止全部"), icon=FIF.CLOSE)
        self.retry_failed_btn = PushButton(self.tr("重试失败项"), icon=FIF.SYNC)
        for control in (self.task_type_combo, self.add_file_btn, self.start_all_btn,
                        self.stop_all_btn, self.retry_failed_btn, self.clear_btn):
            control.setFixedHeight(CONTROL_HEIGHT)

        # 添加到顶部布局
        top_layout.addWidget(self.task_type_combo)
        top_layout.addWidget(self.add_file_btn)
        top_layout.addWidget(self.start_all_btn)
        top_layout.addWidget(self.stop_all_btn)
        top_layout.addWidget(self.retry_failed_btn)
        top_layout.addWidget(self.clear_btn)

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
        main_layout.addWidget(toolbar)
        main_layout.addWidget(self.task_table)

        # 连接信号
        self.add_file_btn.clicked.connect(self.on_add_file_clicked)
        self.start_all_btn.clicked.connect(self.start_all_tasks)
        self.clear_btn.clicked.connect(self.clear_tasks)
        self.stop_all_btn.clicked.connect(self.stop_all_tasks)
        self.retry_failed_btn.clicked.connect(self.retry_failed_tasks)
        self.task_type_combo.currentTextChanged.connect(self.on_task_type_changed)

    def setup_connections(self):
        # 批处理线程信号连接
        self.batch_thread.task_progress.connect(self.update_task_progress)
        self.batch_thread.task_error.connect(self.on_task_error)
        self.batch_thread.task_completed.connect(self.on_task_completed)
        self.batch_thread.task_needs_review.connect(self.on_task_needs_review)
        self.batch_thread.task_checkpoint.connect(self._save_queue)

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
        files = sorted((path for path in file_paths if path), key=lambda path: Path(path).name.casefold())
        present = [path for path in files if Path(path).is_file()]
        if not self.task_table.rowCount() and present:
            first = present[0].lower()
            if any(first.endswith(f".{item.value}") for item in SupportedSubtitleFormats):
                task_type = BatchTaskType.SUBTITLE
                self.task_type_combo.setCurrentText(str(task_type))

        supported = set(self.filter_files(present, task_type))
        existing = {os.path.normcase(os.path.realpath(self.task_table.item(row, 0).toolTip()))
                    for row in range(self.task_table.rowCount())}
        skipped = []
        for path in files:
            name = Path(path).name
            identity = os.path.normcase(os.path.realpath(path))
            if identity in existing:
                skipped.append(f"{name}（已在列表中）")
            elif path not in supported:
                reason = "格式与任务类型不符" if path in present else "找不到文件"
                skipped.append(f"{name}（{reason}）")
            else:
                self.add_task_to_table(path, task_type)
                existing.add(identity)
        if skipped:
            detail = "\n".join(skipped[:8])
            if len(skipped) > 8:
                detail += self.tr("\n另有 {0} 项").format(len(skipped) - 8)
            InfoBar.warning(self.tr("有文件未加入队列"), detail, duration=4500, parent=self)
        self._save_queue()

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

            resume_action = Action(FIF.PLAY, "补齐后继续任务")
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
        if task and (task.video_output_path or task.subtitle_output_path):
            directory = Path(task.video_output_path or task.subtitle_output_path).parent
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
        self._save_queue()

    def on_task_needs_review(self, file_path: str, missing_count: int):
        row = self._find_row(file_path)
        if row >= 0:
            status_item = self.task_table.item(row, 3)
            task = self.batch_thread.current_tasks.get(file_path)
            stale = len(getattr(task, "stale_rows", ()))
            label = f"待审校 · 缺译 {max(0, missing_count - stale)} · 过期 {stale}" if stale else f"待补翻（{missing_count} 行）"
            status_item.setText(self.tr(label))
            lines = []
            if task and task.untranslated_rows:
                lines.append(f"缺译或译文已过期：第 {', '.join(task.untranslated_rows[:12])} 行")
            if task and task.review_rows:
                lines.extend(
                    f"第 {entry['row_key']} 行：{entry['reason']}"
                    for entry in task.review_rows[:10]
                    if entry.get("row_key")
                )
            lines.append("双击打开审校，修订后点「保存并继续此批量任务」")
            status_item.setToolTip("\n".join(lines))
            self.task_table.cellWidget(row, 2).setValue(66)
        self._save_queue()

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
        self._save_queue()

    def set_home_conflict_checker(self, checker):
        self._home_conflict_checker = checker

    def _may_start(self, file_path: str, *, notify=True) -> bool:
        if self._home_conflict_checker is None:
            return True
        reason = self._home_conflict_checker(file_path)
        if reason and notify:
            InfoBar.warning(self.tr("已暂停启动"), reason, duration=4000, parent=self)
        return not reason

    def start_all_tasks(self):
        return self._start_rows({str(BatchTaskStatus.WAITING)})

    def retry_failed_tasks(self):
        return self._start_rows({str(BatchTaskStatus.FAILED)})

    def _start_rows(self, statuses):
        selected = [self.task_table.item(row, 0).toolTip() for row in range(self.task_table.rowCount())
                    if self.task_table.item(row, 3).text() in statuses]
        blocked = [file_path for file_path in selected if not self._may_start(file_path, notify=False)]
        started = sum(self.start_task(file_path, notify=False) for file_path in selected if file_path not in blocked)
        if blocked:
            names = "、".join(Path(path).name for path in blocked[:5])
            InfoBar.warning(self.tr("已有文件在主页处理或审校"), names, duration=4500, parent=self)
        if started:
            InfoBar.success(self.tr("已加入运行队列"), self.tr("{0} 项").format(started), duration=2000, parent=self)
        elif not blocked:
            InfoBar.info(self.tr("没有可启动的任务"), "", duration=2000, parent=self)
        return started

    def resume_synthesis_task(self, file_path: str, *, force: bool = False, notify=True, from_review=False) -> bool:
        if not from_review and not self._may_start(file_path, notify=notify):
            return False
        if not self.batch_thread.resume_synthesis(file_path, force=force):
            task = self.batch_thread.current_tasks.get(file_path)
            if notify and task is not None and task.status == BatchTaskStatus.FAILED and task.error_message:
                InfoBar.warning(self.tr("无法继续合成"), task.error_message, duration=4500, parent=self)
            elif notify and task is not None and task.untranslated_rows:
                rows_preview = ", ".join(task.untranslated_rows[:10])
                InfoBar.warning(
                    title="仍有缺译或过期译文",
                    content=f"第 {rows_preview} 行需要补翻或重译，请右键「打开审校补翻」修订并保存后再继续合成",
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
            status.setText(self.tr("等待发布" if self._row_task_type(row) == BatchTaskType.TRANS_SUB else "等待合成"))
            status.setToolTip("")
        self._save_queue()
        if notify:
            InfoBar.success(
                self.tr("继续批量任务"), os.path.basename(file_path), duration=2000, parent=self,
            )
        return True

    def start_task(self, file_path: str, *, notify=True) -> bool:
        previous = self.batch_thread.current_tasks.get(file_path)
        if previous is not None and (previous.status == BatchTaskStatus.NEEDS_REVIEW or (
            previous.status == BatchTaskStatus.FAILED and previous.synthesis_only
            and self.batch_thread._resolve_latest_subtitle_for_synthesis(previous)
        )):
            return self.resume_synthesis_task(file_path, notify=notify)
        if not self._may_start(file_path, notify=notify):
            return False
        row = self._find_row(file_path)
        task_type = previous.task_type if previous else self._row_task_type(row) if row >= 0 else BatchTaskType(self.task_type_combo.currentText())
        paused = self._paused_tasks.get(file_path)
        task = copy(paused) if paused is not None else BatchTask(file_path, task_type)
        task.current_thread = None
        task.cancelled = False
        if not self.batch_thread.add_task(task):
            return False
        self._paused_tasks.pop(file_path, None)
        if row >= 0:
            cell = self.task_table.cellWidget(row, 2)
            cell.bar.resume()
            cell.setValue(66 if task.synthesis_only else 0)
            status = self.task_table.item(row, 3)
            status.setText(str(BatchTaskStatus.WAITING))
            status.setToolTip("")
        self._save_queue()
        if notify:
            InfoBar.success(self.tr("开始处理"), os.path.basename(file_path), duration=2000, parent=self)
        return True

    @property
    def is_processing(self) -> bool:
        return any(task.status in (BatchTaskStatus.WAITING, BatchTaskStatus.RUNNING)
                   for task in list(self.batch_thread.current_tasks.values()))

    def cancel_task(self, file_path: str):
        self.batch_thread.stop_task(file_path)
        self._paused_tasks.pop(file_path, None)
        row = self._find_row(file_path)
        if row >= 0:
            self.task_table.removeRow(row)
        self._save_queue()

    def stop_all_tasks(self):
        active = [task for task in self.batch_thread.current_tasks.values()
                  if task.status in (BatchTaskStatus.WAITING, BatchTaskStatus.RUNNING)]
        for task in active:
            self.batch_thread.stop_task(task.file_path)
            task.status = BatchTaskStatus.WAITING
            task.progress = 66 if task.synthesis_only else 0
            self._paused_tasks[task.file_path] = task
            self.update_task_progress(task.file_path, task.progress, str(task.status))
        self._save_queue()

    def clear_tasks(self):
        if not self.task_table.rowCount():
            return
        answer = QMessageBox.question(
            self, self.tr("清空批量列表"),
            self.tr("清空会停止正在运行的任务，并从列表移除待补翻、失败和已完成条目。继续清空？"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.batch_thread.stop_all()
        self._paused_tasks.clear()
        self.task_table.setRowCount(0)
        self._save_queue()

    def on_task_type_changed(self, task_type):
        # 仅更新后续添加文件所使用的默认任务类型，不取消或清空已有任务
        self.add_file_btn.setToolTip(
            self.tr(f"按「{task_type}」添加文件（不影响列表中已有任务）")
        )

    def _save_queue(self):
        if self._restoring_queue or self._closing:
            return
        rows = []
        for row in range(self.task_table.rowCount()):
            path = self.task_table.item(row, 0).toolTip()
            task = self.batch_thread.current_tasks.get(path) or self._paused_tasks.get(path)
            task = task or BatchTask(path, self._row_task_type(row))
            sub_cfg = task.subtitle_config
            subtitle = None
            if sub_cfg:
                language = sub_cfg.target_language
                subtitle = {"need_translate": sub_cfg.need_translate, "subtitle_layout": sub_cfg.subtitle_layout,
                            "target_language": getattr(language, "value", language),
                            "export_all_layouts": sub_cfg.export_all_layouts}
            rows.append({
                "path": path, "type": task.task_type.name, "status": task.status.name,
                "source_subtitle": task.source_subtitle_path, "subtitle_output": task.subtitle_output_path,
                "video_output": task.video_output_path, "synthesis_only": task.synthesis_only,
                "review_before_synthesis": task.review_before_synthesis,
                "untranslated_rows": list(task.untranslated_rows),
                "stale_rows": list(task.stale_rows),
                "review_rows": list(task.review_rows),
                "error": task.error_message,
                "subtitle_config": subtitle,
                "synthesis_config": asdict(task.synthesis_config) if task.synthesis_config else None,
            })
        try:
            atomic_write_json(self._queue_path, {"tasks": rows})
        except OSError:
            logger.exception("无法保存批量队列")

    def _load_queue(self):
        try:
            payload = json.loads(self._queue_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (ValueError, OSError):
            logger.warning("无法加载批量队列", exc_info=True)
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), list):
            return
        self._restoring_queue = True
        try:
            for entry in payload["tasks"]:
                try:
                    path = entry["path"]
                    if not isinstance(path, str) or not path or self._find_row(path) >= 0:
                        continue
                    task = BatchTask(path, BatchTaskType[entry["type"]],
                                     review_before_synthesis=entry.get("review_before_synthesis"))
                    status = BatchTaskStatus[entry["status"]]
                    task.status = BatchTaskStatus.WAITING if status == BatchTaskStatus.RUNNING else status
                    task.source_subtitle_path = entry.get("source_subtitle")
                    task.subtitle_output_path = entry.get("subtitle_output")
                    task.video_output_path = entry.get("video_output")
                    task.synthesis_only = bool(entry.get("synthesis_only"))
                    task.untranslated_rows = list(entry.get("untranslated_rows") or [])
                    task.stale_rows = list(entry.get("stale_rows") or [])
                    task.review_rows = list(entry.get("review_rows") or [])
                    task.error_message = str(entry.get("error") or "")
                    if entry.get("subtitle_config"):
                        task.subtitle_config = SubtitleConfig(**entry["subtitle_config"])
                    if entry.get("synthesis_config"):
                        task.synthesis_config = SynthesisConfig(**entry["synthesis_config"])
                except (KeyError, TypeError, ValueError):
                    continue
                self.add_task_to_table(path, task.task_type)
                if task.status == BatchTaskStatus.WAITING:
                    if task.synthesis_only:
                        self.update_task_progress(path, 66, str(task.status))
                    self._paused_tasks[path] = task
                    continue
                self.batch_thread.current_tasks[path] = task
                if task.status == BatchTaskStatus.NEEDS_REVIEW:
                    self.on_task_needs_review(path, len(task.untranslated_rows))
                elif task.status == BatchTaskStatus.FAILED:
                    self.on_task_error(path, task.error_message)
                elif task.status == BatchTaskStatus.COMPLETED:
                    self.on_task_completed(path)
        finally:
            self._restoring_queue = False

    def begin_shutdown(self):
        if self._closing:
            return
        # A queued checkpoint after stop_all() must not replace the last
        # recoverable snapshot with the now empty scheduler state.
        self._save_queue()
        self._closing = True
        self.batch_thread.stop_all(wait_for_scheduler=False)

    def closeEvent(self, event):
        self.begin_shutdown()
        if not self.batch_thread.wait(0):
            event.ignore()
            QTimer.singleShot(100, self.close)
            return
        super().closeEvent(event)

    def _show_task_error(self, file_path):
        task = self.batch_thread.current_tasks.get(file_path)
        row = self._find_row(file_path)
        error = task.error_message if task else self.task_table.item(row, 3).toolTip()
        prompt = QMessageBox(self)
        prompt.setWindowTitle(self.tr("批量任务失败"))
        prompt.setText(Path(file_path).name)
        prompt.setDetailedText(error)
        copy = prompt.addButton(self.tr("复制报错"), QMessageBox.ActionRole)
        prompt.addButton(QMessageBox.Close)
        prompt.exec_()
        if prompt.clickedButton() is copy:
            QApplication.clipboard().setText(error)

    def on_table_double_clicked(self, index):
        row = index.row()
        file_path = self.task_table.item(row, 0).toolTip()
        status = self.task_table.item(row, 3).text()
        if status.startswith((str(BatchTaskStatus.NEEDS_REVIEW), "待审校")):
            self._open_task_in_review(file_path)
        elif status == str(BatchTaskStatus.FAILED):
            self._show_task_error(file_path)
        else:
            self.open_output_folder(file_path)
