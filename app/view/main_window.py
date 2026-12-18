import os
import threading

from PyQt5.QtCore import QSize
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QApplication, QMessageBox, QWidget
from qfluentwidgets import FluentIcon as FIF
from qfluentwidgets import (
    FluentWindow,
    NavigationItemPosition,
    SplashScreen,
)

from app.common.config import cfg
from app.config import ASSETS_PATH, CACHE_PATH
from app.core.storage.constants import CACHE_CONFIG
from app.core.utils.cancellation import terminate_tracked_processes
from app.view.batch_process_interface import BatchProcessInterface
from app.view.glossary_interface import GlossaryInterface
from app.view.home_interface import HomeInterface
from app.view.log_interface import LogInterface
from app.view.setting_interface import SettingInterface
from app.view.subtitle_style_interface import SubtitleStyleInterface

LOGO_PATH = ASSETS_PATH / "logo.png"


class MainWindow(FluentWindow):

    def __init__(self):
        super().__init__()
        self.initWindow()

        # 创建子界面
        self.homeInterface = HomeInterface(self)
        QApplication.instance().aboutToQuit.connect(self.homeInterface.flush_subtitle_draft)
        self.glossaryInterface = GlossaryInterface(
            workspace=self.homeInterface.subtitle_workspace, parent=self
        )
        self.glossaryInterface.locate_row_requested.connect(self._locate_row_from_glossary)
        self.glossaryInterface.retranslate_rows_requested.connect(self._retranslate_rows_from_glossary)
        self.settingInterface = SettingInterface(self)
        self.subtitleStyleInterface = SubtitleStyleInterface(self)
        self.logInterface = LogInterface(self)
        self.batchProcessInterface = BatchProcessInterface(self)
        self.homeInterface.set_batch_conflict_checker(self._batch_conflict_reason)
        self.batchProcessInterface.set_home_conflict_checker(self._home_conflict_reason)
        self.batchProcessInterface.open_review_requested.connect(self._open_batch_item_in_review)
        self.homeInterface.subtitle_review_interface.batch_review_confirmed.connect(
            self._on_batch_review_confirmed
        )

        # 初始化导航界面
        self.initNavigation()
        self.splashScreen.finish()

        # 后台静默清理过期缓存与孤立证据
        self._start_background_cache_cleanup()

        # 注册退出处理， 清理进程
        import atexit

        atexit.register(self.stop)

    def initNavigation(self):
        """初始化导航栏"""
        # 添加导航项
        self.addSubInterface(self.homeInterface, FIF.HOME, self.tr("主页"))
        self.addSubInterface(self.batchProcessInterface, FIF.VIDEO, self.tr("批量处理"))
        self.addSubInterface(self.glossaryInterface, FIF.DICTIONARY, self.tr("术语表"))
        self.addSubInterface(self.subtitleStyleInterface, FIF.FONT, self.tr("字幕样式"))
        if hasattr(self, "logInterface"):
            self.addSubInterface(self.logInterface, FIF.DOCUMENT, self.tr("日志"))

        self.navigationInterface.addSeparator()

        # 在底部添加设置导航项
        self.addSubInterface(
            self.settingInterface,
            FIF.SETTING,
            self.tr("Settings"),
            NavigationItemPosition.BOTTOM,
        )

        # 设置默认界面
        self.switchTo(self.homeInterface)

    def switchTo(self, interface):
        if interface.windowTitle():
            self.setWindowTitle(interface.windowTitle())
        else:
            self.setWindowTitle("VideoCaptioner")
        self.stackedWidget.setCurrentWidget(interface, popOut=False)

    def open_glossary_page(self):
        """Switch the left sidebar directly to the Glossary & Do-Not-Translate workbench."""
        if hasattr(self, "glossaryInterface"):
            self.glossaryInterface.refresh()
            self.switchTo(self.glossaryInterface)

    def open_log_page(self):
        """Switch the left sidebar directly to the Logs viewer page."""
        if hasattr(self, "logInterface"):
            self.logInterface.update_log()
            self.switchTo(self.logInterface)

    def _locate_row_from_glossary(self, row_index: int, term_label: str):
        self.switchTo(self.homeInterface)
        self.homeInterface.focus_subtitle_row(row_index, term_label=term_label)

    def _retranslate_rows_from_glossary(self, row_indices: list):
        self.switchTo(self.homeInterface)
        self.homeInterface.retranslate_subtitle_rows(row_indices)

    def _batch_conflict_reason(self, media_path=None):
        batch_iface = getattr(self, "batchProcessInterface", None)
        if batch_iface is None or not media_path:
            return None
        from app.core.task_factory import TaskFactory
        from app.thread.batch_process_thread import BatchTaskStatus

        target_norm = os.path.normcase(os.path.abspath(str(media_path)))
        target_work = os.path.normcase(os.path.abspath(str(TaskFactory.work_project_dir(str(media_path)))))
        for task in batch_iface.batch_thread.current_tasks.values():
            if task.status not in (BatchTaskStatus.WAITING, BatchTaskStatus.RUNNING):
                continue
            task_norm = os.path.normcase(os.path.abspath(str(task.file_path)))
            task_work = os.path.normcase(os.path.abspath(str(TaskFactory.work_project_dir(str(task.file_path)))))
            if task_norm == target_norm or task_work == target_work:
                return self.tr("批量队列正在处理同一媒体文件，请等待该批量任务完成后再操作")
        return None

    def _home_conflict_reason(self, file_path: str):
        from app.core.task_factory import TaskFactory

        home = self.homeInterface
        workspace = home.subtitle_workspace
        active_paths = []
        if home.transcription_interface.is_processing:
            active_paths.append(getattr(home.transcription_interface.task, "file_path", None))
        if home.video_synthesis_interface.is_processing:
            synthesis = home.video_synthesis_interface.task
            active_paths.extend((getattr(synthesis, "video_path", None), getattr(synthesis, "subtitle_path", None)))
        editing = home.stackedWidget.currentWidget() in (
            home.asr_review_interface, home.subtitle_optimization_interface, home.subtitle_review_interface,
        )
        if workspace.is_processing or workspace.has_unsaved_changes or editing:
            active_paths.extend((workspace.subtitle_path, workspace.audition_media_path,
                                 getattr(workspace.task, "video_path", None)))
        candidate = os.path.normcase(os.path.realpath(file_path))
        project = os.path.normcase(str(TaskFactory.work_project_dir(file_path).resolve()))
        for path in filter(None, active_paths):
            if candidate == os.path.normcase(os.path.realpath(path)):
                return self.tr("此文件正在主页处理或审校")
            if project == os.path.normcase(str(TaskFactory.work_project_dir(str(path)).resolve())):
                return self.tr("此项目正在主页处理或审校")
        return None

    def _open_batch_item_in_review(self, subtitle_path: str, video_path: str):
        self.switchTo(self.homeInterface)
        task = self.batchProcessInterface.batch_thread.current_tasks.get(video_path)
        work_out = str(task.subtitle_output_path or "") if task is not None else ""
        if self.homeInterface.resume_last_session(
            subtitle_path,
            video_path,
            work_output_path=work_out,
        ):
            self.homeInterface.subtitle_workspace.batch_review_file_path = video_path
            review = self.homeInterface.subtitle_review_interface
            layout = getattr(getattr(task, "subtitle_config", None), "subtitle_layout", None)
            if layout:
                review._set_delivery_layout(layout)
            review._refresh_confirm_action_text()

    def _on_batch_review_confirmed(self, batch_file_path: str):
        task = self.batchProcessInterface.batch_thread.current_tasks.get(batch_file_path)
        if task is not None and task.subtitle_config is not None:
            task.subtitle_config.subtitle_layout = cfg.subtitle_layout.value
        if not self.batchProcessInterface.resume_synthesis_task(batch_file_path, force=True):
            return
        home = getattr(self, "homeInterface", None)
        if home is not None:
            home.subtitle_workspace.batch_review_file_path = None
            home.subtitle_workspace.pending_synthesis = None
            home.subtitle_review_interface._refresh_confirm_action_text()
        self.switchTo(self.batchProcessInterface)

    def initWindow(self):
        """初始化窗口"""
        self.resize(1050, 800)
        self.setMinimumWidth(700)
        self.setWindowIcon(QIcon(str(LOGO_PATH)))
        self.setWindowTitle("VideoCaptioner")

        self.setMicaEffectEnabled(cfg.get(cfg.micaEnabled))

        # 创建启动画面
        self.splashScreen = SplashScreen(self.windowIcon(), self)
        self.splashScreen.setIconSize(QSize(106, 106))
        self.splashScreen.raise_()

        # 设置窗口位置, 居中
        desktop = QApplication.desktop().availableGeometry()
        w, h = desktop.width(), desktop.height()
        self.move(w // 2 - self.width() // 2, h // 2 - self.height() // 2)

        self.show()
        QApplication.processEvents()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if hasattr(self, "splashScreen"):
            self.splashScreen.resize(self.size())

    def closeEvent(self, event):
        if not self._confirm_subtitle_close():
            event.ignore()
            return
        super().closeEvent(event)
        if event.isAccepted():
            if hasattr(self, "homeInterface"):
                self.homeInterface.close()
            if hasattr(self, "glossaryInterface"):
                self.glossaryInterface.close()
            if hasattr(self, "logInterface"):
                self.logInterface.close()
            if hasattr(self, "batchProcessInterface"):
                self.batchProcessInterface.close()
            QApplication.quit()

    def _save_workspace_for_exit(self, home) -> bool:
        workspace = home.subtitle_workspace
        error_parent = self if isinstance(self, QWidget) else home
        if not workspace.dirty and workspace.review_metadata_dirty:
            return home.asr_review_interface.save_review_dismissals(error_parent=error_parent)
        if workspace.editing_source_subtitle:
            return home.asr_review_interface.save_source_subtitle(error_parent=error_parent)
        return bool(home.subtitle_review_interface.save_current_subtitle(notify=False))

    def _confirm_subtitle_close(self) -> bool:
        home = getattr(self, "homeInterface", None)
        if home is None:
            return True
        review = home.subtitle_review_interface
        review._commit_subtitle_editor()
        home.subtitle_optimization_interface._commit_subtitle_editor()
        workspace = home.subtitle_workspace
        busy = home.is_processing or bool(getattr(getattr(self, "batchProcessInterface", None), "is_processing", False))
        if not workspace.has_unsaved_changes and not busy:
            return True

        if cfg.auto_save_on_exit.value and not busy:
            if MainWindow._save_workspace_for_exit(self, home):
                return True

        prompt = QMessageBox(self if isinstance(self, QWidget) else home)
        if not workspace.has_unsaved_changes:
            prompt.setWindowTitle(self.tr("后台任务正在运行"))
            prompt.setText(self.tr("退出会停止正在运行的任务。"))
            quit_button = prompt.addButton(self.tr("停止任务并退出"), QMessageBox.DestructiveRole)
            cancel = prompt.addButton(self.tr("取消"), QMessageBox.RejectRole)
            prompt.setDefaultButton(cancel)
            prompt.setEscapeButton(cancel)
            prompt.exec_()
            return prompt.clickedButton() is quit_button

        prompt.setWindowTitle(self.tr("字幕有未保存的修改"))
        prompt.setText(self.tr("退出会停止后台任务。可以保留草稿，下次继续审校。") if busy else
                       self.tr("保存当前修改，或保留草稿，下次打开同一字幕继续审校。"))
        save = prompt.addButton(self.tr("保存"), QMessageBox.AcceptRole)
        draft = prompt.addButton(self.tr("保存草稿并退出"), QMessageBox.ActionRole)
        discard = prompt.addButton(self.tr("放弃修改"), QMessageBox.DestructiveRole)
        cancel = prompt.addButton(self.tr("取消"), QMessageBox.RejectRole)
        prompt.setDefaultButton(draft)
        prompt.setEscapeButton(cancel)
        save.setEnabled(not busy)
        prompt.exec_()
        if prompt.clickedButton() is draft:
            if home.save_subtitle_draft_on_exit():
                return True
            QMessageBox.warning(self, self.tr("草稿未保存"), self.tr("当前无法保存草稿。请留在窗口，等待任务结束或检查保存目录。"))
            return False
        if prompt.clickedButton() is save and not busy:
            saved = MainWindow._save_workspace_for_exit(self, home)
            if saved and hasattr(home, "mark_exit_draft_finalized"):
                home.mark_exit_draft_finalized()
            return saved
        if prompt.clickedButton() is discard:
            try:
                workspace.project_service.discard_review_draft()
            except OSError as error:
                QMessageBox.warning(self, self.tr("无法放弃字幕草稿"), str(error))
                return False
            workspace.dirty = False
            workspace.review_metadata_dirty = False
            if hasattr(home, "mark_exit_draft_finalized"):
                home.mark_exit_draft_finalized()
            return True
        return False

    @staticmethod
    def _run_startup_cache_cleanup(cache_path=None):
        """在后台清理过期缓存与孤立 ASR 证据，不阻塞启动，失败仅忽略。"""
        target_dir = str(cache_path or CACHE_PATH)
        db_file = os.path.join(target_dir, CACHE_CONFIG["db_filename"])
        if not os.path.isfile(db_file):
            return
        manager = None
        try:
            from app.core.storage.cache_manager import CacheManager

            manager = CacheManager(target_dir)
            manager.cleanup_old_cache()
            manager.prune_orphaned_asr_evidence()
        except Exception:
            pass
        finally:
            if manager is not None:
                try:
                    manager.db_manager.close()
                except Exception:
                    pass

    def _start_background_cache_cleanup(self):
        thread = threading.Thread(
            target=self._run_startup_cache_cleanup,
            name="startup-cache-cleanup",
            daemon=True,
        )
        thread.start()

    def stop(self):
        # 仅终止应用登记的任务子进程，避免误杀系统打开的浏览器或文件夹等无关进程
        terminate_tracked_processes(timeout=2.0)
