"""Configuration dialog for local CLI Agent subtitle adjudication backends."""

from __future__ import annotations

from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QDialog, QHBoxLayout, QVBoxLayout
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    ComboBox,
    FluentIcon as FIF,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    TransparentPushButton,
    setFont,
)

from app.common.config import cfg
from app.thread.cancellable_thread import AuxiliaryThread, cancellable_run
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    CONTROL_HEIGHT,
    DesignTokens,
    RADIUS_MD,
    SurfaceCard,
    _connect_theme_listener,
    apply_page_font,
    rgba_css,
)
from app.core.subtitle_processor.agent_reviewer import (
    AGENT_BACKENDS,
    AGENT_BACKEND_ANTIGRAVITY,
    AGENT_BACKEND_CLAUDE,
    AGENT_BACKEND_CODEX,
    AGENT_BACKEND_CUSTOM,
    AGENT_BACKEND_LABELS,
    detect_available_agent_clis,
    probe_agent_cli,
)


class _CliProbeThread(AuxiliaryThread):
    def __init__(self, backend=None, template=""):
        super().__init__()
        self.backend = backend
        self.template = template
        self.result = None
        self.failure = ""

    @cancellable_run
    def run(self):
        try:
            if self.backend is None:
                self.result = detect_available_agent_clis()
            else:
                self.result = probe_agent_cli(self.backend, custom_template=self.template)
        except Exception as exc:
            self.cancel_token.check()
            self.failure = str(exc) or type(exc).__name__


class AgentReviewConfigDialog(QDialog):
    """Configure local Agent CLI backend (`codex` / `agy` / `claude` / custom command)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("配置 Agent 字幕裁判后端"))
        self.resize(640, 460)
        self.setMinimumSize(580, 420)
        self._probe_thread = None
        self._cli_status = {}
        self._init_ui()
        apply_page_font(self)
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)

        title = BodyLabel(self.tr("Agent 字幕裁判后端设置"), self)
        setFont(title, 15, QFont.DemiBold)
        subtitle = CaptionLabel(
            self.tr("参考 FineSub 模式：复用本机已登录的 Codex / Antigravity / Claude CLI 订阅额度自动裁判高/中优先异常，高把握自动落表并支持一键撤销。"),
            self,
        )
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        # Environment detection card
        env_card = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
        env_layout = QVBoxLayout(env_card)
        env_layout.setContentsMargins(12, 8, 12, 8)
        env_layout.setSpacing(4)
        env_hdr = QHBoxLayout()
        env_hdr.setContentsMargins(0, 0, 0, 0)
        env_title = CaptionLabel(self.tr("本机 CLI 检测结果："), env_card)
        setFont(env_title, 12, QFont.DemiBold)
        self.refresh_detect_btn = TransparentPushButton(FIF.SYNC, self.tr("刷新检测"), env_card)
        self.refresh_detect_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(self.refresh_detect_btn, 11)
        self.refresh_detect_btn.clicked.connect(self._refresh_cli_status)
        env_hdr.addWidget(env_title)
        env_hdr.addStretch(1)
        env_hdr.addWidget(self.refresh_detect_btn)
        env_layout.addLayout(env_hdr)

        self.env_status_label = CaptionLabel("", env_card)
        self.env_status_label.setWordWrap(True)
        self.env_status_label.setMinimumHeight(64)
        env_layout.addWidget(self.env_status_label)
        layout.addWidget(env_card)

        # Backend selector
        row = QHBoxLayout()
        row.setSpacing(10)
        row_label = BodyLabel(self.tr("默认 CLI 后端"), self)
        self.backend_combo = ComboBox(self)
        self.backend_combo.setFixedHeight(CONTROL_HEIGHT)
        for key in AGENT_BACKENDS:
            self.backend_combo.addItem(AGENT_BACKEND_LABELS[key], userData=key)
        current_key = str(cfg.agent_review_backend.value or AGENT_BACKEND_ANTIGRAVITY)
        idx = list(AGENT_BACKENDS).index(current_key) if current_key in AGENT_BACKENDS else 0
        self.backend_combo.setCurrentIndex(idx)
        self.backend_combo.currentIndexChanged.connect(self._sync_custom_row)
        self.test_cli_btn = PushButton(FIF.PLAY, self.tr("测试连通性"), self)
        self.test_cli_btn.setFixedHeight(CONTROL_HEIGHT)
        self.test_cli_btn.clicked.connect(self._probe_selected_backend)
        row.addWidget(row_label)
        row.addWidget(self.backend_combo, 1)
        row.addWidget(self.test_cli_btn)
        layout.addLayout(row)

        self.probe_result_label = CaptionLabel("", self)
        self.probe_result_label.setWordWrap(True)
        self.probe_result_label.hide()
        layout.addWidget(self.probe_result_label)

        # Custom command template
        self.custom_label = CaptionLabel(
            self.tr("自定义命令模板（支持占位符 {pack_dir} {manifest} {prompt_file} {decisions} {schema} {prompt}）："),
            self,
        )
        self.custom_label.setWordWrap(True)
        self.custom_cmd_edit = LineEdit(self)
        self.custom_cmd_edit.setFixedHeight(CONTROL_HEIGHT)
        self.custom_cmd_edit.setPlaceholderText('例如：agy -p "{prompt}"')
        self.custom_cmd_edit.setText(str(cfg.agent_review_custom_cmd.value or ""))
        layout.addWidget(self.custom_label)
        layout.addWidget(self.custom_cmd_edit)

        # Audio options
        self.slice_audio_checkbox = CheckBox(
            self.tr("打包原声音频切片（clips/*.wav，含前后 1 秒语境，供 Antigravity 听原声）"),
            self,
        )
        self.slice_audio_checkbox.setChecked(bool(cfg.agent_review_slice_audio.value))
        self.boost_audio_checkbox = CheckBox(
            self.tr("音频切片启用轻声增强（FFmpeg speechnorm，适合低音量对白）"),
            self,
        )
        self.boost_audio_checkbox.setChecked(bool(cfg.agent_review_boost_audio.value))
        layout.addWidget(self.slice_audio_checkbox)
        layout.addWidget(self.boost_audio_checkbox)
        self.high_priority_checkbox = CheckBox(self.tr("自动裁判仅发送高优先级项（手动多选不受限）"), self)
        self.high_priority_checkbox.setChecked(cfg.agent_review_high_priority_only.value)
        layout.addWidget(self.high_priority_checkbox)

        tip = CaptionLabel(
            self.tr("提示：即使未安装 agy 命令行，也可使用「导出核查包」把音频切片直接交给桌面版 Antigravity 试听，再点「导入裁决」一键应用。"),
            self,
        )
        tip.setWordWrap(True)
        layout.addWidget(tip)
        layout.addStretch(1)

        # Strictly 1 solid PrimaryPushButton
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.cancel_btn = PushButton(self.tr("取消"), self)
        self.save_btn = PrimaryPushButton(self.tr("保存配置"), self)
        self.cancel_btn.setFixedHeight(CONTROL_HEIGHT)
        self.save_btn.setFixedHeight(CONTROL_HEIGHT)
        self.cancel_btn.clicked.connect(self.reject)
        self.save_btn.clicked.connect(self._save_and_accept)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.save_btn)
        layout.addLayout(btn_row)

        self._refresh_cli_status()
        self._sync_custom_row()

    def _apply_theme_style(self) -> None:
        self.setStyleSheet(
            f"AgentReviewConfigDialog {{ background-color: {rgba_css(DesignTokens.surface_dialog())}; }}"
        )

    def _refresh_cli_status(self) -> None:
        self._start_probe()

    def _probe_selected_backend(self) -> None:
        key = self.backend_combo.currentData() or AGENT_BACKEND_ANTIGRAVITY
        self._start_probe(key, self.custom_cmd_edit.text().strip())

    def _start_probe(self, backend=None, template=""):
        if self._probe_thread is not None:
            return
        self.refresh_detect_btn.setEnabled(False)
        self.test_cli_btn.setEnabled(False)
        if backend is None:
            self.env_status_label.setText(self.tr("正在检测本机 CLI…"))
        else:
            self.probe_result_label.setText(self.tr("正在检测所选后端…"))
            self.probe_result_label.show()
        thread = _CliProbeThread(backend, template)
        self._probe_thread = thread
        thread.finished.connect(self._on_probe_finished)
        thread.finished.connect(thread.deleteLater)
        self.destroyed.connect(thread.stop)
        try:
            thread.start()
        except Exception as exc:
            thread.failure = str(exc) or type(exc).__name__
            thread.deleteLater()
            self._finish_probe(thread)

    def _on_probe_finished(self):
        self._finish_probe(self.sender())

    def _finish_probe(self, thread):
        if thread is None or thread is not self._probe_thread:
            return
        self._probe_thread = None
        self.refresh_detect_btn.setEnabled(True)
        self.test_cli_btn.setEnabled(True)
        if thread.backend is not None:
            if (thread.backend != self.backend_combo.currentData()
                    or thread.template != self.custom_cmd_edit.text().strip()):
                self.probe_result_label.hide()
                return
            ok, msg = thread.result or (False, thread.failure)
            self.probe_result_label.setText(("✅ " if ok else "⚠ ") + msg)
            return
        if thread.failure:
            self.env_status_label.setText(self.tr("检测失败：") + thread.failure)
            return
        self._cli_status = thread.result or {}
        status_lines = []
        for key, name in (
            (AGENT_BACKEND_ANTIGRAVITY, "Antigravity CLI (agy · 原生支持听原声)"),
            (AGENT_BACKEND_CODEX, "Codex CLI (codex)"),
            (AGENT_BACKEND_CLAUDE, "Claude Code (claude)"),
        ):
            path = self._cli_status.get(key)
            if path:
                status_lines.append(f"• {name}：已就绪 ({path})")
            else:
                status_lines.append(f"• {name}：未检测到")
        self.env_status_label.setText("\n".join(status_lines))

    def done(self, result):
        thread, self._probe_thread = self._probe_thread, None
        if thread is not None:
            thread.stop()
        super().done(result)

    def _sync_custom_row(self) -> None:
        self.probe_result_label.hide()
        key = self.backend_combo.currentData()
        is_custom = key == AGENT_BACKEND_CUSTOM
        self.custom_label.setVisible(is_custom)
        self.custom_cmd_edit.setVisible(is_custom)

    def _save_and_accept(self) -> None:
        key = self.backend_combo.currentData() or AGENT_BACKEND_ANTIGRAVITY
        cfg.set(cfg.agent_review_backend, key)
        cfg.set(cfg.agent_review_custom_cmd, self.custom_cmd_edit.text().strip())
        cfg.set(cfg.agent_review_slice_audio, self.slice_audio_checkbox.isChecked())
        cfg.set(cfg.agent_review_boost_audio, self.boost_audio_checkbox.isChecked())
        cfg.set(cfg.agent_review_high_priority_only, self.high_priority_checkbox.isChecked())
        self.accept()
