# -*- coding: utf-8 -*-
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlparse

from PyQt5.QtCore import QThread, QSize, QStandardPaths, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    FluentIcon,
    HyperlinkButton,
    IconWidget,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    RoundMenu,
    SingleDirectionScrollArea,
    TitleLabel,
    TransparentDropDownPushButton,
    TransparentPushButton,
    TransparentToolButton,
    setFont,
)

from app.common.config import cfg
from app.common.signal_bus import signalBus
from app.components.LanguageSettingDialog import LanguageSettingDialog
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    CONTROL_HEIGHT,
    DesignTokens,
    RADIUS_LG,
    RADIUS_MD,
    RADIUS_SM,
    SurfaceCard,
    TaskErrorBar,
    VerticalSeparator,
    _connect_theme_listener,
    apply_page_font,
    mono_font,
    rgba_css,
)
from app.config import APPDATA_PATH, ASSETS_PATH, VERSION
from app.core.entities import (
    LLMServiceEnum,
    SupportedAudioFormats,
    SupportedSubtitleFormats,
    SupportedVideoFormats,
    TranscribeModelEnum,
    TranslatorServiceEnum,
)
from app.core.utils.faster_whisper_runtime import PRESETS as FASTER_WHISPER_PRESETS
from app.core.subtitle_processor.translation_state import atomic_write_json
from app.thread.video_download_thread import VideoDownloadThread
from app.view.log_window import LogWindow

LOGO_PATH = ASSETS_PATH / "logo.png"
RECENT_TASKS_PATH = APPDATA_PATH / "recent_tasks.json"
LAST_SESSION_PATH = APPDATA_PATH / "last_session.json"
MAX_RECENT_TASKS = 5


def _load_last_session(path: Path | None = None) -> dict | None:
    store_path = path or LAST_SESSION_PATH
    try:
        if not store_path.is_file():
            return None
        data = json.loads(store_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        subtitle_path = str(data.get("subtitle_path") or "").strip()
        if not subtitle_path or not os.path.isfile(subtitle_path):
            return None
        video_path = str(data.get("video_path") or "").strip()
        if video_path and not os.path.isfile(video_path):
            video_path = ""
        return {
            "subtitle_path": subtitle_path,
            "video_path": video_path,
            "work_output_path": str(data.get("work_output_path") or "").strip(),
            "publish_output_path": str(data.get("publish_output_path") or "").strip(),
            "target_language": str(data.get("target_language") or "").strip(),
            "review_position": data["review_position"] if isinstance(data.get("review_position"), dict) else {},
            "name": str(data.get("name") or Path(subtitle_path).name),
            "timestamp": str(data.get("timestamp") or ""),
        }
    except (OSError, ValueError):
        return None


def _save_last_session(
    subtitle_path: str,
    video_path: str = "",
    *,
    target_language: str = "",
    work_output_path: str = "",
    publish_output_path: str = "",
    review_position: dict | None = None,
    path: Path | None = None,
) -> None:
    target = str(subtitle_path or "").strip()
    if not target:
        return
    store_path = path or LAST_SESSION_PATH
    try:
        store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "subtitle_path": target,
            "video_path": str(video_path or "").strip(),
            "work_output_path": str(work_output_path or "").strip(),
            "publish_output_path": str(publish_output_path or "").strip(),
            "target_language": str(target_language or "").strip(),
            "review_position": review_position or {},
            "name": Path(target).name,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        atomic_write_json(store_path, payload, keep_backup=False)
    except OSError:
        pass


def _clear_last_session(path: Path | None = None) -> None:
    store_path = path or LAST_SESSION_PATH
    try:
        store_path.unlink(missing_ok=True)
    except OSError:
        pass


def _load_recent_tasks(path: Path | None = None) -> list[dict]:
    store_path = path or RECENT_TASKS_PATH
    try:
        if not store_path.is_file():
            return []
        data = json.loads(store_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return []
        cleaned = []
        seen = set()
        for entry in data:
            if not isinstance(entry, dict):
                continue
            target = str(entry.get("path", "")).strip()
            if not target or target in seen:
                continue
            seen.add(target)
            cleaned.append(
                {
                    "path": target,
                    "name": str(entry.get("name") or Path(target).name or target),
                    "kind": str(entry.get("kind") or "video"),
                    "timestamp": str(entry.get("timestamp") or ""),
                }
            )
            if len(cleaned) >= MAX_RECENT_TASKS:
                break
        return cleaned
    except (OSError, ValueError):
        return []


def _save_recent_tasks(entries: list[dict], path: Path | None = None) -> None:
    store_path = path or RECENT_TASKS_PATH
    try:
        store_path.parent.mkdir(parents=True, exist_ok=True)
        store_path.write_text(
            json.dumps(entries[:MAX_RECENT_TASKS], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass


def _current_llm_model_label(service: LLMServiceEnum) -> str:
    mapping = {
        LLMServiceEnum.OPENAI: cfg.openai_model.value,
        LLMServiceEnum.SILICON_CLOUD: cfg.silicon_cloud_model.value,
        LLMServiceEnum.DEEPSEEK: cfg.deepseek_model.value,
        LLMServiceEnum.OLLAMA: cfg.ollama_model.value,
        LLMServiceEnum.LM_STUDIO: cfg.lm_studio_model.value,
        LLMServiceEnum.GEMINI: cfg.gemini_model.value,
        LLMServiceEnum.CHATGLM: cfg.chatglm_model.value,
    }
    return str(mapping.get(service, "")).strip()


class DropZoneCard(QFrame):
    """Card-style large drag-and-drop hero with dashed border and active drag feedback."""

    browse_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._drag_active = False
        self._hovered = False
        self.setObjectName("HomeDropZoneCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setCursor(Qt.PointingHandCursor)
        self._apply_style()
        _connect_theme_listener(self, self._apply_style)

    def set_drag_active(self, active: bool):
        if self._drag_active != active:
            self._drag_active = active
            self._apply_style()

    def _apply_style(self):
        if self._drag_active:
            bg = DesignTokens.accent_soft_bg()
            border_color = DesignTokens.accent()
            border_style = "solid"
        elif self._hovered:
            bg = DesignTokens.surface_hover()
            border_color = DesignTokens.accent_soft_border()
            border_style = "dashed"
        else:
            bg = DesignTokens.surface_card()
            border_color = DesignTokens.border_strong()
            border_style = "dashed"
        self.setStyleSheet(
            f"#HomeDropZoneCard {{"
            f"  background-color: {rgba_css(bg)};"
            f"  border: 1.5px {border_style} {rgba_css(border_color)};"
            f"  border-radius: {RADIUS_LG}px;"
            f"}}"
        )

    def enterEvent(self, event):
        self._hovered = True
        self._apply_style()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self._apply_style()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            child = self.childAt(event.pos())
            if not isinstance(child, (LineEdit, PrimaryPushButton, TransparentPushButton)):
                self.browse_requested.emit()
        super().mouseReleaseEvent(event)


class _RecentScrollArea(SingleDirectionScrollArea):
    """Fluent scroll area that expands to full content height when space allows, yet shrinks cleanly."""

    def __init__(self, parent=None):
        super().__init__(orient=Qt.Vertical, parent=parent)
        self._preferred_height = 0

    def set_preferred_height(self, height: int):
        self._preferred_height = max(0, int(height))
        self.setMaximumHeight(self._preferred_height)
        self.updateGeometry()

    def sizeHint(self):
        hint = super().sizeHint()
        return QSize(hint.width(), self._preferred_height)

    def minimumSizeHint(self):
        return QSize(0, 0)


class RecentTaskRow(QFrame):
    """Single compact clickable row in the recent tasks list."""

    selected = pyqtSignal(str)
    run_requested = pyqtSignal(str)
    removed = pyqtSignal(str)

    def __init__(self, entry: dict, parent=None):
        super().__init__(parent)
        self.entry = entry
        self.target_path = entry["path"]
        self._is_url = entry.get("kind") == "url"
        self._exists = self._is_url or os.path.isfile(self.target_path)

        self.setObjectName("RecentTaskRow")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setFixedHeight(36)
        self.setCursor(Qt.PointingHandCursor)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 8, 4)
        layout.setSpacing(10)

        kind = entry.get("kind")
        icon_kind = (
            FluentIcon.LINK if self._is_url
            else (
                FluentIcon.DOCUMENT if kind == "subtitle"
                else (FluentIcon.MUSIC if kind == "audio" else FluentIcon.VIDEO)
            )
        )
        self.icon_widget = IconWidget(icon_kind, self)
        self.icon_widget.setFixedSize(16, 16)
        layout.addWidget(self.icon_widget)

        self.name_label = BodyLabel(entry.get("name") or Path(self.target_path).name, self)
        setFont(self.name_label, 12, QFont.Medium)
        self.name_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.name_label.setToolTip(self.target_path)
        layout.addWidget(self.name_label, 2)

        subtitle = (
            "在线链接" if self._is_url
            else (str(Path(self.target_path).parent) if self._exists else "文件已移动或不存在")
        )
        self.meta_label = CaptionLabel(subtitle, self)
        self.meta_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.meta_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.meta_label.setToolTip(self.target_path)
        layout.addWidget(self.meta_label, 2)

        self.run_btn = TransparentToolButton(FluentIcon.PLAY, self)
        self.run_btn.setFixedSize(26, 26)
        self.run_btn.setIconSize(QSize(12, 12))
        self.run_btn.setToolTip("直接开始处理")
        self.run_btn.setEnabled(self._exists)
        self.run_btn.clicked.connect(lambda: self.run_requested.emit(self.target_path))
        layout.addWidget(self.run_btn)

        self.remove_btn = TransparentToolButton(FluentIcon.CLOSE, self)
        self.remove_btn.setFixedSize(24, 24)
        self.remove_btn.setIconSize(QSize(10, 10))
        self.remove_btn.setToolTip("从最近记录中移除")
        self.remove_btn.clicked.connect(lambda: self.removed.emit(self.target_path))
        layout.addWidget(self.remove_btn)

        self._apply_style()
        _connect_theme_listener(self, self._apply_style)

    def _apply_style(self):
        hover = rgba_css(DesignTokens.surface_hover())
        name_col = rgba_css(DesignTokens.text_primary() if self._exists else DesignTokens.text_muted())
        meta_col = rgba_css(DesignTokens.text_muted())
        self.setStyleSheet(
            f"#RecentTaskRow {{ background-color: transparent; border-radius: {RADIUS_SM}px; }}"
            f"#RecentTaskRow:hover {{ background-color: {hover}; }}"
        )
        self.name_label.setStyleSheet(f"color: {name_col};")
        self.meta_label.setStyleSheet(f"color: {meta_col}; font-size: 11px;")

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            child = self.childAt(event.pos())
            if child not in (self.run_btn, self.remove_btn):
                self.selected.emit(self.target_path)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton and self._exists:
            self.run_requested.emit(self.target_path)
        super().mouseDoubleClickEvent(event)


class TaskCreationInterface(QWidget):
    """任务创建首页：卡片式大拖拽区 + 场景预设快速切换条 + 最近打开记录。"""

    finished = pyqtSignal(str)
    subtitle_file_selected = pyqtSignal(str)
    resume_session_requested = pyqtSignal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.task = None
        self.log_window = None
        self.host_busy_reason = None
        self._recent_entries: list[dict] = []
        self._last_session: dict | None = None
        self._downloaded_subtitles: dict[str, str] = {}
        self._download_threads: set = set()
        self._cancelled_downloads: set = set()

        self.setObjectName("TaskCreationInterface")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAcceptDrops(True)

        self.setup_ui()
        self.setup_values()
        self.setup_signals()
        self._refresh_preset_bar()
        self._reload_recent_tasks()
        self.refresh_last_session()
        apply_page_font(self)

    def setup_ui(self):
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setObjectName("main_layout")
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(10)

        # Centered editorial column so wide monitors feel composed and narrow windows fit cleanly
        center_row = QHBoxLayout()
        center_row.setContentsMargins(0, 0, 0, 0)
        center_row.addStretch(1)

        self.center_container = QWidget(self)
        self.center_container.setMaximumWidth(820)
        self.center_container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.center_layout = QVBoxLayout(self.center_container)
        self.center_layout.setContentsMargins(0, 4, 0, 0)
        self.center_layout.setSpacing(12)

        self._setup_resume_card()
        self._setup_dropzone_card()
        self.ocr_selected = False
        self._setup_preset_quick_bar()
        self._setup_recent_section()

        center_row.addWidget(self.center_container, 10)
        center_row.addStretch(1)

        self.main_layout.addStretch(1)
        self.main_layout.addLayout(center_row)
        self.main_layout.addStretch(2)
        self.setup_info_label()

    def _setup_resume_card(self):
        """Compact banner to resume the last reviewed subtitle project in one click."""
        self.resume_card = SurfaceCard(self.center_container, subtle=True, radius=RADIUS_MD)
        self.resume_card.setFixedHeight(50)
        layout = QHBoxLayout(self.resume_card)
        layout.setContentsMargins(14, 6, 10, 6)
        layout.setSpacing(10)

        self.resume_icon = IconWidget(FluentIcon.HISTORY, self.resume_card)
        self.resume_icon.setFixedSize(16, 16)
        layout.addWidget(self.resume_icon)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(1)
        self.resume_title_label = BodyLabel(self.tr("继续上次审校"), self.resume_card)
        setFont(self.resume_title_label, 12, QFont.DemiBold)
        self.resume_title_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.resume_subtitle_label = CaptionLabel("", self.resume_card)
        self.resume_subtitle_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        text_col.addWidget(self.resume_title_label)
        text_col.addWidget(self.resume_subtitle_label)
        layout.addLayout(text_col, 1)

        self.resume_button = PushButton(FluentIcon.PLAY, self.tr("继续审校"), self.resume_card)
        self.resume_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.resume_button, 12)
        self.resume_button.clicked.connect(self._on_resume_session_clicked)
        layout.addWidget(self.resume_button)

        self.dismiss_resume_button = TransparentToolButton(FluentIcon.CLOSE, self.resume_card)
        self.dismiss_resume_button.setFixedSize(26, 26)
        self.dismiss_resume_button.setIconSize(QSize(10, 10))
        self.dismiss_resume_button.setToolTip(self.tr("不再提示此会话"))
        self.dismiss_resume_button.clicked.connect(self._on_dismiss_resume_clicked)
        layout.addWidget(self.dismiss_resume_button)

        self.resume_card.hide()
        self.center_layout.addWidget(self.resume_card)

    def refresh_last_session(self):
        session = _load_last_session()
        self._last_session = session
        if not session:
            self.resume_card.hide()
            return
        name = session.get("name") or Path(session["subtitle_path"]).name
        self.resume_title_label.setText(self.tr("继续上次审校：") + name)
        self.resume_title_label.setToolTip(session["subtitle_path"])
        parent_dir = str(Path(session["subtitle_path"]).parent)
        self.resume_subtitle_label.setText(parent_dir)
        self.resume_subtitle_label.setToolTip(session["subtitle_path"])
        self.resume_card.show()

    def _on_resume_session_clicked(self):
        if not self._last_session:
            self.resume_card.hide()
            return
        sub_path = self._last_session.get("subtitle_path", "")
        vid_path = self._last_session.get("video_path", "")
        if not sub_path or not os.path.isfile(sub_path):
            _clear_last_session()
            self._last_session = None
            self.resume_card.hide()
            InfoBar.warning(self.tr("文件不存在"), self.tr("上次审校的字幕文件已被移动或删除"), duration=3000, parent=self)
            return
        self.resume_session_requested.emit(sub_path, vid_path)

    def _on_dismiss_resume_clicked(self):
        _clear_last_session()
        self._last_session = None
        self.resume_card.hide()

    def _setup_dropzone_card(self):
        self.drop_card = DropZoneCard(self.center_container)
        self.drop_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        card_layout = QVBoxLayout(self.drop_card)
        card_layout.setContentsMargins(24, 20, 24, 18)
        card_layout.setSpacing(12)

        # Compact brand + hero copy
        hero_row = QHBoxLayout()
        hero_row.setSpacing(16)
        hero_row.addStretch(1)

        self.logo_label = QLabel(self.drop_card)
        self.logo_pixmap = QPixmap(str(LOGO_PATH)).scaled(
            48, 48, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.logo_label.setPixmap(self.logo_pixmap)
        self.logo_label.setAlignment(Qt.AlignCenter)
        self.logo_label.setFixedSize(52, 52)
        hero_row.addWidget(self.logo_label, 0, Qt.AlignVCenter)

        hero_text = QVBoxLayout()
        hero_text.setSpacing(5)
        self.hero_title = TitleLabel(self.tr("添加视频、音频或字幕"), self.drop_card)
        setFont(self.hero_title, 20, QFont.DemiBold)
        self.hero_description = CaptionLabel(
            self.tr("拖拽本地文件到此处，或粘贴在线视频链接"),
            self.drop_card,
        )
        self.formats_caption = CaptionLabel("MP4 · MKV · MOV · AVI · MP3 · WAV · FLAC", self.drop_card)
        self.formats_caption.setFont(mono_font(11))
        hero_text.addWidget(self.hero_title)
        hero_text.addWidget(self.hero_description)
        hero_text.addWidget(self.formats_caption)
        hero_row.addLayout(hero_text)
        hero_row.addStretch(1)
        card_layout.addLayout(hero_row)

        # Search / input bar + THE single solid Primary button on this screen
        self.search_layout = QHBoxLayout()
        self.search_layout.setContentsMargins(0, 4, 0, 0)
        self.search_layout.setSpacing(10)
        self.search_input = LineEdit(self.drop_card)
        self.search_input.setPlaceholderText(self.tr("选择媒体或字幕文件，或输入视频链接"))
        self.search_input.setFixedHeight(38)
        self.search_input.setClearButtonEnabled(True)
        self.start_button = PrimaryPushButton(
            self.tr("选择文件"), self.drop_card, icon=FluentIcon.FOLDER
        )
        self.start_button.setFixedHeight(38)
        self.start_button.setMinimumWidth(116)
        self.search_layout.addWidget(self.search_input, 1)
        self.search_layout.addWidget(self.start_button)
        self.open_subtitle_button = PushButton(FluentIcon.DOCUMENT, self.tr("打开已有字幕"), self.drop_card)
        self.open_subtitle_button.setFixedHeight(38)
        self.open_subtitle_button.clicked.connect(self._open_existing_subtitle)
        self.search_layout.addWidget(self.open_subtitle_button)
        self.cancel_download_button = PushButton(FluentIcon.CLOSE, self.tr("取消下载"), self.drop_card)
        self.cancel_download_button.setFixedHeight(38)
        self.cancel_download_button.clicked.connect(self.cancel_downloads)
        self.cancel_download_button.hide()
        self.search_layout.addWidget(self.cancel_download_button)
        card_layout.addLayout(self.search_layout)

        # Inline download progress (hidden when idle)
        self.status_layout = QVBoxLayout()
        self.status_layout.setContentsMargins(0, 0, 0, 0)
        self.status_layout.setSpacing(4)
        self.status_label = CaptionLabel(self.tr("准备就绪"), self.drop_card)
        self.status_label.setAlignment(Qt.AlignCenter)
        self.progress_bar = ProgressBar(self.drop_card)
        self.progress_bar.setFixedWidth(320)
        self.status_label.hide()
        self.progress_bar.hide()
        self.status_layout.addWidget(self.status_label, 0, Qt.AlignCenter)
        self.status_layout.addWidget(self.progress_bar, 0, Qt.AlignCenter)
        card_layout.addLayout(self.status_layout)
        self.download_error = TaskErrorBar(self.drop_card)
        card_layout.addWidget(self.download_error)

        self.center_layout.addWidget(self.drop_card)

    def _setup_preset_quick_bar(self):
        """Scenario preset quick-switch bar exposing live ASR preset & LLM service."""
        self.preset_bar = SurfaceCard(self.center_container, subtle=True, radius=RADIUS_MD)
        self.preset_bar.setFixedHeight(46)
        bar_layout = QHBoxLayout(self.preset_bar)
        bar_layout.setContentsMargins(12, 6, 8, 6)
        bar_layout.setSpacing(6)

        self.preset_bar_caption = CaptionLabel(self.tr("当前预设"), self.preset_bar)
        bar_layout.addWidget(self.preset_bar_caption)

        self.asr_preset_button = TransparentDropDownPushButton(
            self.tr("ASR 预设"), self.preset_bar, FluentIcon.MICROPHONE
        )
        self.asr_preset_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.asr_preset_button, 12)
        self.asr_preset_button.setToolTip(self.tr("选择语音识别引擎、场景预设或本次视频的硬字幕 OCR"))
        bar_layout.addWidget(self.asr_preset_button)

        bar_layout.addWidget(VerticalSeparator(self.preset_bar, 16))

        self.llm_service_button = TransparentDropDownPushButton(
            self.tr("LLM 服务"), self.preset_bar, FluentIcon.ROBOT
        )
        self.llm_service_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.llm_service_button, 12)
        self.llm_service_button.setToolTip(self.tr("点击快捷切换大语言模型服务"))
        bar_layout.addWidget(self.llm_service_button)

        bar_layout.addWidget(VerticalSeparator(self.preset_bar, 16))

        self.translate_quick_button = TransparentDropDownPushButton(
            self.tr("翻译"), self.preset_bar, FluentIcon.LANGUAGE
        )
        self.translate_quick_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.translate_quick_button, 12)
        self.translate_quick_button.setToolTip(self.tr("点击切换字幕翻译开关或翻译服务"))
        bar_layout.addWidget(self.translate_quick_button)

        bar_layout.addStretch(1)

        self.open_settings_button = TransparentToolButton(FluentIcon.SETTING, self.preset_bar)
        self.open_settings_button.setFixedSize(COMPACT_CONTROL_HEIGHT, COMPACT_CONTROL_HEIGHT)
        self.open_settings_button.setToolTip(self.tr("打开详细设置"))
        self.open_settings_button.clicked.connect(self._open_settings_page)
        bar_layout.addWidget(self.open_settings_button)

        self.center_layout.addWidget(self.preset_bar)

    def _setup_recent_section(self):
        """Compact recent files section; hidden when empty and shrinks cleanly in short windows."""
        self.recent_section = QWidget(self.center_container)
        self.recent_section.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        sec_layout = QVBoxLayout(self.recent_section)
        sec_layout.setContentsMargins(0, 2, 0, 0)
        sec_layout.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(4, 0, 4, 0)
        self.recent_title = CaptionLabel(self.tr("最近打开"), self.recent_section)
        setFont(self.recent_title, 12, QFont.DemiBold)
        self.clear_recent_button = TransparentPushButton(
            FluentIcon.DELETE, self.tr("清空"), self.recent_section
        )
        self.clear_recent_button.setFixedHeight(24)
        setFont(self.clear_recent_button, 11)
        self.clear_recent_button.clicked.connect(self.clear_recent_tasks)
        header.addWidget(self.recent_title)
        header.addStretch(1)
        header.addWidget(self.clear_recent_button)
        sec_layout.addLayout(header)

        self.recent_card = SurfaceCard(self.recent_section, subtle=True, radius=RADIUS_MD)
        recent_card_layout = QVBoxLayout(self.recent_card)
        recent_card_layout.setContentsMargins(6, 6, 6, 6)
        recent_card_layout.setSpacing(0)

        # Fluent scroll area with minimumHeight=0 lets short 450px windows stay free of outer scrollbars
        self.recent_scroll = _RecentScrollArea(self.recent_card)
        self.recent_scroll.setWidgetResizable(True)
        self.recent_scroll.setFrameShape(QFrame.NoFrame)
        self.recent_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.recent_scroll.setMinimumHeight(0)
        self.recent_scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.recent_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.recent_scroll.viewport().setStyleSheet("background: transparent;")

        self.recent_list_widget = QWidget(self.recent_scroll)
        self.recent_list_widget.setStyleSheet("background: transparent;")
        self.recent_list_layout = QVBoxLayout(self.recent_list_widget)
        self.recent_list_layout.setContentsMargins(0, 0, 0, 0)
        self.recent_list_layout.setSpacing(2)
        self.recent_scroll.setWidget(self.recent_list_widget)

        recent_card_layout.addWidget(self.recent_scroll)
        sec_layout.addWidget(self.recent_card)

        self.recent_section.hide()
        self.center_layout.addWidget(self.recent_section)

    def setup_info_label(self):
        bottom_container = QWidget(self)
        bottom_container.setFixedHeight(28)
        bottom_layout = QHBoxLayout(bottom_container)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(6)

        self.log_button = HyperlinkButton(url="", text=self.tr("查看日志"), parent=bottom_container)
        self.log_button.setFixedHeight(26)
        setFont(self.log_button, 12)

        self.info_label = CaptionLabel(
            f"VideoCaptioner {VERSION}", bottom_container
        )
        self.info_label.setAlignment(Qt.AlignCenter)

        bottom_layout.addStretch(1)
        bottom_layout.addWidget(self.info_label)
        bottom_layout.addWidget(self.log_button)
        bottom_layout.addStretch(1)

        self.main_layout.addWidget(bottom_container)
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)

    def _apply_theme_style(self):
        muted = rgba_css(DesignTokens.text_muted())
        secondary = rgba_css(DesignTokens.text_secondary())
        self.hero_description.setStyleSheet(f"color: {secondary}; font-size: 12px;")
        self.formats_caption.setStyleSheet(f"color: {muted};")
        self.preset_bar_caption.setStyleSheet(f"color: {muted}; font-size: 11px;")
        self.recent_title.setStyleSheet(f"color: {muted};")
        self.resume_subtitle_label.setStyleSheet(f"color: {muted}; font-size: 11px;")
        self.info_label.setStyleSheet(f"color: {muted}; font-size: 11px;")

    def setup_signals(self):
        self.drop_card.browse_requested.connect(self._browse_media_file)
        self.start_button.clicked.connect(self.on_start_clicked)
        self.search_input.textChanged.connect(self.on_search_input_changed)
        self.log_button.clicked.connect(self.show_log_window)

        self._cfg_listeners = [
            cfg.transcribe_model,
            cfg.faster_whisper_preset,
            cfg.faster_whisper_model,
            cfg.llm_service,
            cfg.translator_service,
            cfg.need_translate,
            cfg.target_language,
            cfg.custom_prompt_text,
            cfg.openai_model,
            cfg.deepseek_model,
            cfg.gemini_model,
            cfg.silicon_cloud_model,
            cfg.ollama_model,
            cfg.lm_studio_model,
            cfg.chatglm_model,
        ]
        for item in self._cfg_listeners:
            item.valueChanged.connect(self._refresh_preset_bar)

    def closeEvent(self, event):
        self.cancel_downloads()
        if self.log_window is not None:
            self.log_window.close()
        for item in getattr(self, "_cfg_listeners", ()):
            try:
                item.valueChanged.disconnect(self._refresh_preset_bar)
            except (TypeError, RuntimeError):
                pass
        super().closeEvent(event)

    @staticmethod
    def _replace_preset_menu(button, menu: RoundMenu):
        previous = button.menu()
        button.setMenu(menu)
        # The old menu may still be dispatching the action that refreshed the bar.
        if previous is not None and previous is not menu:
            previous.deleteLater()

    def _refresh_preset_bar(self, *_):
        # 1. ASR preset & engine summary + dropdown menu
        model_enum = cfg.transcribe_model.value
        if model_enum == TranscribeModelEnum.FASTER_WHISPER:
            preset_name = cfg.faster_whisper_preset.value
            if preset_name == "自定义":
                asr_label = f"ASR · {cfg.faster_whisper_model.value.value}"
            else:
                asr_label = f"ASR · {preset_name}"
        else:
            asr_label = f"ASR · {model_enum.value.replace(' ✨', '')}"
        self.asr_preset_button.setText("硬字幕 OCR" if self.ocr_selected else asr_label)
        self.asr_preset_button.adjustSize()

        asr_menu = RoundMenu(parent=self)
        for preset_name in FASTER_WHISPER_PRESETS:
            is_active = (
                not self.ocr_selected and model_enum == TranscribeModelEnum.FASTER_WHISPER
                and cfg.faster_whisper_preset.value == preset_name
            )
            prefix = "✓ " if is_active else "    "
            action = Action(text=f"{prefix}场景预设 · {preset_name}")
            action.triggered.connect(lambda _checked=False, p=preset_name: self.select_asr_preset(p))
            asr_menu.addAction(action)
        asr_menu.addSeparator()
        for engine in TranscribeModelEnum:
            is_active = not self.ocr_selected and model_enum == engine
            prefix = "✓ " if is_active else "    "
            action = Action(text=f"{prefix}引擎 · {engine.value}")
            action.triggered.connect(lambda _checked=False, e=engine: self.select_asr_model(e))
            asr_menu.addAction(action)
        action = Action(text=("✓ " if self.ocr_selected else "    ") + "硬字幕 OCR · MangaOCR")
        action.triggered.connect(lambda: self.set_ocr_selected(True))
        asr_menu.addAction(action)
        self._replace_preset_menu(self.asr_preset_button, asr_menu)

        # 2. LLM service summary + dropdown menu
        llm_service = cfg.llm_service.value
        llm_model = _current_llm_model_label(llm_service)
        short_model = llm_model.split("/")[-1] if llm_model else ""
        if len(short_model) > 18:
            short_model = short_model[:16] + "…"
        llm_label = f"{llm_service.value} · {short_model}" if short_model else llm_service.value
        self.llm_service_button.setText(llm_label)

        llm_menu = RoundMenu(parent=self)
        for service in LLMServiceEnum:
            prefix = "✓ " if service == llm_service else "    "
            action = Action(text=f"{prefix}{service.value}")
            action.triggered.connect(lambda _checked=False, s=service: self.select_llm_service(s))
            llm_menu.addAction(action)
        self._replace_preset_menu(self.llm_service_button, llm_menu)

        # 3. Translation quick switch summary + dropdown menu
        need_tr = cfg.need_translate.value
        tr_service = cfg.translator_service.value
        if need_tr:
            tr_short = "LLM 翻译" if tr_service == TranslatorServiceEnum.OPENAI else tr_service.value
            self.translate_quick_button.setText(f"{tr_short} → {cfg.target_language.value.value}")
        else:
            self.translate_quick_button.setText(self.tr("仅保留原文"))

        tr_menu = RoundMenu(parent=self)
        toggle_action = Action(
            text=("✓ 开启字幕翻译" if need_tr else "    开启字幕翻译")
        )
        toggle_action.triggered.connect(
            lambda _checked=False: signalBus.subtitle_translation_changed.emit(not cfg.need_translate.value)
        )
        tr_menu.addAction(toggle_action)
        tr_menu.addSeparator()
        for service in TranslatorServiceEnum:
            prefix = "✓ " if (need_tr and service == tr_service) else "    "
            action = Action(text=f"{prefix}{service.value}")
            action.triggered.connect(lambda _checked=False, s=service: self.select_translator_service(s))
            tr_menu.addAction(action)
        if cfg.custom_prompt_text.value.strip():
            tr_menu.addSeparator()
            clear_prompt_action = Action(text=self.tr("清空已设文稿提示（避免串用旧片术语）"))
            clear_prompt_action.triggered.connect(lambda _checked=False: cfg.set(cfg.custom_prompt_text, ""))
            tr_menu.addAction(clear_prompt_action)
        self._replace_preset_menu(self.translate_quick_button, tr_menu)

    def set_ocr_selected(self, selected):
        self.ocr_selected = selected
        self._refresh_preset_bar()

    def select_asr_preset(self, preset_name: str):
        if preset_name not in FASTER_WHISPER_PRESETS:
            return
        self.ocr_selected = False
        cfg.set(cfg.transcribe_model, TranscribeModelEnum.FASTER_WHISPER)
        signalBus.transcription_model_changed.emit(TranscribeModelEnum.FASTER_WHISPER.value)
        cfg.set(cfg.faster_whisper_preset, preset_name)
        self._refresh_preset_bar()

    def select_asr_model(self, model: TranscribeModelEnum):
        self.ocr_selected = False
        cfg.set(cfg.transcribe_model, model)
        signalBus.transcription_model_changed.emit(model.value)
        self._refresh_preset_bar()

    def select_llm_service(self, service: LLMServiceEnum):
        cfg.set(cfg.llm_service, service)
        self._refresh_preset_bar()

    def select_translator_service(self, service: TranslatorServiceEnum):
        cfg.set(cfg.translator_service, service)
        if not cfg.need_translate.value:
            cfg.set(cfg.need_translate, True)
            signalBus.subtitle_translation_changed.emit(True)
        self._refresh_preset_bar()

    def _open_settings_page(self):
        win = self.window()
        if hasattr(win, "settingInterface") and hasattr(win, "switchTo"):
            win.switchTo(win.settingInterface)

    # ---------------- Recent tasks persistence & rendering ----------------

    def _reload_recent_tasks(self):
        self._recent_entries = _load_recent_tasks()
        self._render_recent_tasks()

    def record_recent_task(self, target: str):
        target = (target or "").strip()
        if not target:
            return
        if self._is_valid_url(target):
            kind = "url"
            name = target
        else:
            ext = Path(target).suffix.lstrip(".").lower()
            audio_exts = {fmt.value for fmt in SupportedAudioFormats}
            sub_exts = {fmt.value for fmt in SupportedSubtitleFormats}
            kind = "subtitle" if ext in sub_exts else ("audio" if ext in audio_exts else "video")
            name = Path(target).name
        entry = {
            "path": target,
            "name": name,
            "kind": kind,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        updated = [entry] + [e for e in self._recent_entries if e.get("path") != target]
        self._recent_entries = updated[:MAX_RECENT_TASKS]
        _save_recent_tasks(self._recent_entries)
        self._render_recent_tasks()

    def remove_recent_task(self, target: str):
        self._recent_entries = [e for e in self._recent_entries if e.get("path") != target]
        _save_recent_tasks(self._recent_entries)
        self._render_recent_tasks()

    def clear_recent_tasks(self):
        self._recent_entries = []
        _save_recent_tasks([])
        self._render_recent_tasks()

    def _render_recent_tasks(self):
        while self.recent_list_layout.count():
            item = self.recent_list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

        if not self._recent_entries:
            self.recent_section.hide()
            return

        for entry in self._recent_entries:
            row = RecentTaskRow(entry, self.recent_list_widget)
            row.selected.connect(self._on_recent_selected)
            row.run_requested.connect(self._on_recent_run_requested)
            row.removed.connect(self.remove_recent_task)
            self.recent_list_layout.addWidget(row)

        content_h = len(self._recent_entries) * 38 + 2
        self.recent_list_widget.setMinimumHeight(content_h)
        self.recent_scroll.set_preferred_height(min(196, content_h))
        self.recent_section.show()

    def _on_recent_selected(self, target: str):
        self.search_input.setText(target)

    def _on_recent_run_requested(self, target: str):
        self.search_input.setText(target)
        self.process()

    # ---------------- Task creation workflow (unchanged backend contracts) ----------------

    def setup_values(self):
        self.search_input.setText("")

    @staticmethod
    def _classify_local_file(file_path: str) -> str:
        ext = os.path.splitext(file_path)[1][1:].lower()
        if ext in {fmt.value for fmt in SupportedSubtitleFormats}:
            return "subtitle"
        if ext in {fmt.value for fmt in SupportedAudioFormats}:
            return "audio"
        if ext in {fmt.value for fmt in SupportedVideoFormats}:
            return "video"
        return "unsupported"

    def consume_downloaded_subtitle(self, file_path: str) -> str | None:
        if not file_path:
            return None
        key = os.path.normcase(os.path.abspath(file_path))
        return self._downloaded_subtitles.pop(key, None)

    def _browse_media_file(self):
        if self.is_downloading:
            return
        desktop_path = cfg.last_media_directory.value
        if not desktop_path or not Path(desktop_path).is_dir():
            desktop_path = QStandardPaths.writableLocation(QStandardPaths.DesktopLocation)
        file_dialog = QFileDialog()
        video_formats = " ".join(f"*.{fmt.value}" for fmt in SupportedVideoFormats)
        audio_formats = " ".join(f"*.{fmt.value}" for fmt in SupportedAudioFormats)
        subtitle_formats = " ".join(f"*.{fmt.value}" for fmt in SupportedSubtitleFormats)
        filter_str = (
            f"{self.tr('媒体与字幕文件')} ({video_formats} {audio_formats} {subtitle_formats});;"
            f"{self.tr('视频文件')} ({video_formats});;"
            f"{self.tr('音频文件')} ({audio_formats});;"
            f"{self.tr('字幕文件')} ({subtitle_formats})"
        )
        file_path, _ = file_dialog.getOpenFileName(
            self, self.tr("选择媒体或字幕文件"), desktop_path, filter_str
        )
        if file_path:
            cfg.set(cfg.last_media_directory, str(Path(file_path).parent))
            self.search_input.setText(file_path)

    def _open_existing_subtitle(self):
        if self.is_downloading:
            return
        formats = " ".join(f"*.{fmt.value}" for fmt in SupportedSubtitleFormats)
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("打开已有字幕"), cfg.last_media_directory.value,
            f"{self.tr('字幕文件')} ({formats})",
        )
        if path:
            cfg.set(cfg.last_media_directory, str(Path(path).parent))
            self.search_input.setText(path)
            self._process_file(path)

    def on_start_clicked(self):
        if self.is_downloading:
            return
        if not self.search_input.text().strip():
            self._browse_media_file()
            return
        self.process()

    def on_search_input_changed(self):
        if self.search_input.text().strip():
            self.start_button.setIcon(FluentIcon.PLAY)
            self.start_button.setText(self.tr("开始处理"))
        else:
            self.start_button.setIcon(FluentIcon.FOLDER)
            self.start_button.setText(self.tr("选择文件"))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            self.drop_card.set_drag_active(True)
            event.accept()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self.drop_card.set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self.drop_card.set_drag_active(False)
        files = [u.toLocalFile() for u in event.mimeData().urls()]
        for file_path in files:
            if not os.path.isfile(file_path):
                continue

            kind = self._classify_local_file(file_path)
            if kind in ("video", "audio", "subtitle"):
                self.search_input.setText(file_path)
                self.status_label.setText(self.tr("导入成功"))
                InfoBar.success(
                    self.tr("导入成功"),
                    self.tr("导入字幕文件成功") if kind == "subtitle" else self.tr("导入媒体文件成功"),
                    duration=1500,
                    parent=self,
                )
                break
            else:
                file_ext = os.path.splitext(file_path)[1][1:].lower()
                InfoBar.error(
                    self.tr("格式错误") + file_ext,
                    self.tr("不支持该文件格式"),
                    duration=3000,
                    parent=self,
                )

    def create_task(self):
        search_input = self.search_input.text().strip()
        if os.path.isfile(search_input):
            self._process_file(search_input)
        elif self._is_valid_url(search_input):
            self._process_url(search_input)
        else:
            InfoBar.error(
                self.tr("错误"),
                self.tr("请输入有效的文件路径或视频URL"),
                duration=3000,
                parent=self,
            )

    def _is_valid_url(self, url):
        try:
            result = urlparse(url)
            return result.scheme in ("http", "https") and bool(result.netloc)
        except ValueError:
            return False

    def _process_file(self, file_path):
        kind = self._classify_local_file(file_path)
        if kind == "subtitle":
            self.record_recent_task(file_path)
            self.subtitle_file_selected.emit(file_path)
            return
        if kind == "unsupported":
            InfoBar.error(
                self.tr("格式错误"),
                self.tr("不支持该文件格式，请选择音视频或字幕文件"),
                duration=3000,
                parent=self,
            )
            return
        self.record_recent_task(file_path)
        self.finished.emit(file_path)

    @property
    def is_downloading(self):
        return bool(self._download_threads)

    def _update_download_ui(self):
        running = self.is_downloading
        self.start_button.setEnabled(not running)
        # The selected engine belongs to the video that is downloading.
        self.asr_preset_button.setEnabled(not running)
        self.open_subtitle_button.setVisible(not running)
        self.search_input.setEnabled(not running)
        self.cancel_download_button.setVisible(running)
        self.cancel_download_button.setEnabled(bool(self._download_threads - self._cancelled_downloads))
        self.progress_bar.setVisible(running)
        self.status_label.setVisible(running)

    def cancel_downloads(self):
        for thread in self._download_threads - self._cancelled_downloads:
            self._cancelled_downloads.add(thread)
            thread.stop()
        if self.is_downloading:
            self.status_label.setText(self.tr("正在取消下载"))
            self._update_download_ui()

    def _complete_download(self, thread, callback=None, *values):
        if thread not in self._download_threads:
            return
        cancelled = thread in self._cancelled_downloads
        self._cancelled_downloads.discard(thread)
        self._download_threads.discard(thread)
        self._update_download_ui()
        if callback is not None and not cancelled:
            callback(*values)

    def _process_url(self, url):
        if any(thread.url == url for thread in self._download_threads):
            return
        self.record_recent_task(url)
        cookiefile_path = APPDATA_PATH / "cookies.txt"
        if not cookiefile_path.exists():
            InfoBar.warning(
                self.tr("警告"),
                self.tr("建议根据文档配置cookies.txt文件，以可以下载高清视频"),
                duration=5000,
                parent=self,
            )

        thread = VideoDownloadThread(url, cfg.work_dir.value)
        self.video_download_thread = thread
        self._download_threads.add(thread)
        thread.download_finished.connect(lambda *paths: self._complete_download(thread, self.on_video_download_finished, *paths))
        thread.progress.connect(lambda value, status: self.on_create_task_progress(value, status)
                                if thread in self._download_threads and thread not in self._cancelled_downloads else None)
        thread.error.connect(lambda error: self._complete_download(thread, self.on_create_task_error, error))
        thread.cancelled.connect(lambda: self._complete_download(thread))
        QThread.finished.__get__(thread).connect(lambda: self._complete_download(thread))
        self.download_error.clear()
        self.on_create_task_progress(0, self.tr("正在准备下载"))
        self._update_download_ui()
        try:
            thread.start()
        except Exception as error:
            self._complete_download(thread, self.on_create_task_error, str(error))
            return

        InfoBar.info(
            self.tr("开始下载"), self.tr("开始下载视频..."), duration=3000, parent=self
        )

    def on_video_download_finished(self, video_file_path, subtitle_file_path: str = ""):
        """视频下载完成的回调函数（视频与字幕由同一信号原子配对，避免多下载并发串字幕）"""
        if video_file_path:
            if subtitle_file_path and os.path.isfile(subtitle_file_path):
                key = os.path.normcase(os.path.abspath(video_file_path))
                self._downloaded_subtitles[key] = str(subtitle_file_path)
            self.record_recent_task(video_file_path)
            self.finished.emit(video_file_path)
            InfoBar.success(
                self.tr("下载成功"),
                self.tr("视频下载完成，开始自动处理..."),
                duration=2000,
                position=InfoBarPosition.BOTTOM,
                parent=self.parent(),
            )
        else:
            InfoBar.error(
                self.tr("错误"), self.tr("视频下载失败"), duration=3000, parent=self
            )

    def on_create_task_progress(self, value, status):
        self.progress_bar.show()
        self.status_label.show()
        self.progress_bar.setValue(value)
        self.status_label.setText(status)

    def on_create_task_error(self, error):
        self.download_error.show_error(error)

    def set_task(self, task):
        self.task = task
        self.update_info()

    def update_info(self):
        if self.task:
            self.search_input.setText(self.task.file_path)

    def process(self):
        if self.is_downloading:
            return
        search_input = self.search_input.text().strip()
        if self.host_busy_reason:
            path = search_input if os.path.isfile(search_input) else None
            reason = self.host_busy_reason(media_path=path)
            if reason:
                InfoBar.warning(self.tr("任务处理中"), reason, duration=3500, parent=self)
                return
        if os.path.isfile(search_input):
            kind = self._classify_local_file(search_input)
            if kind == "subtitle":
                self._process_file(search_input)
                return
            if kind == "unsupported":
                InfoBar.error(
                    self.tr("格式错误"),
                    self.tr("不支持该文件格式，请选择音视频或字幕文件"),
                    duration=3000,
                    parent=self,
                )
                return
        elif not self._is_valid_url(search_input):
            InfoBar.error(
                self.tr("错误"),
                self.tr("请输入音视频、字幕文件路径或URL"),
                duration=3000,
                parent=self,
            )
            return

        need_language_settings = cfg.transcribe_model.value in [
            TranscribeModelEnum.WHISPER_CPP,
            TranscribeModelEnum.WHISPER_API,
            TranscribeModelEnum.FASTER_WHISPER,
        ]
        if not self.ocr_selected and need_language_settings and not self.show_language_settings():
            return

        if os.path.isfile(search_input):
            self._process_file(search_input)
        elif self._is_valid_url(search_input):
            self._process_url(search_input)

    def show_language_settings(self):
        """显示语言设置对话框"""
        dialog = LanguageSettingDialog(self.window())
        if dialog.exec_():
            return True
        return False

    def show_log_window(self):
        """显示日志页面（优先切换到侧边栏日志页，独立运行时回退到独立窗口）"""
        win = self.window()
        if win is not None and hasattr(win, "open_log_page"):
            win.open_log_page()
            return
        if self.log_window is None:
            self.log_window = LogWindow(self)
        if self.log_window.isHidden():
            self.log_window.show()
        else:
            self.log_window.activateWindow()


if __name__ == "__main__":
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)

    app = QApplication(sys.argv)
    window = TaskCreationInterface()
    window.show()
    sys.exit(app.exec_())
