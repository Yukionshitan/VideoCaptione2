"""Settings and a readable audit viewer for the Whisper result filter."""
from datetime import datetime

from PyQt5.QtCore import Qt, QUrl, QCoreApplication
from PyQt5.QtGui import QBrush, QDesktopServices
from PyQt5.QtWidgets import QAbstractItemView, QHeaderView, QTableWidgetItem
from qfluentwidgets import (
    BodyLabel, ComboBox, ComboBoxSettingCard, ExpandGroupSettingCard,
    FluentIcon as FIF, MessageBoxBase, PushSettingCard, SettingCardGroup,
    SubtitleLabel, SwitchSettingCard, TableWidget, TextEdit,
)

from app.common.config import cfg
from app.components.SpinBoxSettingCard import DoubleSpinBoxSettingCard, SpinBoxSettingCard
from app.components.page_style import CollapsibleGroupCard, DesignTokens, RADIUS_MD, apply_table_polish, mono_font
from app.core.bk_asr.hallucination_audit import load_reports
from app.core.bk_asr.hallucination_phrases import PHRASE_DIRECTORY
from app.core.bk_asr.hallucination_settings import FILTER_PRESETS, HallucinationConfig


REASONS = {
    "no_speech_and_low_confidence": "无语音概率高，解码置信度低",
    "outro_with_anomalous_alignment_and_gaps": "套话、词时长及上下文异常",
    "repetition_with_anomalous_alignment": "短语循环重复且词级时间异常",
    "collapsed_kana_alignment": "日语单假名坍缩重复且词级时间异常",
    "known_phrase_unconfirmed_on_retry": "可疑套话经二次复查未证实，已过滤",
    "known_phrase_verified_real": "套话经二次复查确认为真实对白，已保留",
    "unlisted_phrase_verified_real": "异常片段经二次复查读音相符，已保留",
    "phrase_repeated_by_whisper": "仅 Whisper 重听结果相同，保留原文待独立复核",
    "whisper_retry_diverged": "Whisper 重听与原文不一致，保留原文待独立复核",
    "whisper_retry_empty_unconfirmed": "Whisper 重听未识别出对白，保留原文待独立复核",
    "qwen_retry_diverged": "Qwen3-ASR 复核与原文不一致，保留原文待审校",
    "qwen_retry_empty_unconfirmed": "Qwen3-ASR 复核未识别出对白，保留原文待审校",
    "anomalous_with_word_support_kept_for_review": "词置信度较高，保守保留原文待试听确认",
    "isolated_greeting_with_anomalous_timing": "孤立问候/客套幻觉（词时长或静音间隔异常），已过滤",
    "unlisted_hallucination_unconfirmed_on_retry": "极端异常低置信片段经二次复查未证实，已过滤",
    "suspicious_unlisted_retry_failed": "极端异常片段复查失败，保守保留原文",
    "suspicious_unlisted_unverified": "极端异常片段未进行二次复查，保守保留",
    "suspicious_known_phrase_retry_failed": "可疑套话复查失败，保守保留原文",
    "suspicious_known_phrase_unverified": "可疑套话未进行二次复查，保守保留",
    "no_overlapping_cues": "异常重复区间已无对应字幕，无需复查",
    "repetition_retry_unavailable": "本地复转写模型不可用，保留原文",
    "repetition_retry_failed": "复转写未完成，保留原文待复核",
    "repetition_retry_unconfirmed": "复转写没有可用对白，保留原文",
    "repetition_retry_not_corroborated": "局部重听结果缺少独立模型佐证，请试听核对",
    "repetition_retry_introduced_phrase": "复转写引入了新的套话，保留原文待复核",
    "weak_acoustics_with_anomalous_alignment_and_gaps": "声学证据弱，词时长及上下文异常",
    "outside_scope": "不在当前过滤范围内", "normal_alignment": "词时长未达到异常门槛",
    "insufficient_support": "缺少套话或弱声学证据", "insufficient_context": "前后间隔条件不足",
    "cue_mapping_mismatch": "未匹配到对应字幕，保留原文",
}
DECISIONS = {"filtered": "过滤", "partially_filtered": "部分过滤", "retranscribed": "已复转写"}


class HallucinationRecordsDialog(MessageBoxBase):
    def __init__(self, parent, reports=None):
        super().__init__(parent)
        self.reports = load_reports(limit=20) if reports is None else reports
        self.current_decisions = []
        self.viewLayout.addWidget(SubtitleLabel(self.tr("防幻觉检查记录"), self))
        self.report_combo = ComboBox(self)
        self.report_combo.setMaxVisibleItems(8)
        for report in self.reports:
            created = report.get("created_at", "")
            try:
                created = datetime.fromisoformat(created).astimezone().strftime("%m-%d %H:%M")
            except ValueError:
                pass
            self.report_combo.addItem(f"{report.get('source', '音频')} · {report.get('strength', '保守')} · "
                                      f"处理 {report.get('removed_cues', 0)} 条 · {created}")
        self.viewLayout.addWidget(self.report_combo)
        self.summary = BodyLabel(self)
        self.summary.setWordWrap(True)
        self.viewLayout.addWidget(self.summary)
        self.table = TableWidget(self)
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["处理", "时间", "字幕", "判断依据"])
        self.table.verticalHeader().hide()
        apply_table_polish(self.table, radius=RADIUS_MD)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setColumnWidth(0, 65)
        self.table.setColumnWidth(1, 185)
        self.table.setColumnWidth(2, 240)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setMinimumHeight(180)
        self.viewLayout.addWidget(self.table, 1)
        self.details = TextEdit(self)
        self.details.setReadOnly(True)
        self.details.setMinimumHeight(150)
        self.details.setMaximumHeight(185)
        self.viewLayout.addWidget(self.details)
        self.yesButton.setText(self.tr("关闭"))
        self.hideCancelButton()
        self.widget.setMinimumSize(min(980, max(540, parent.width() - 48)), min(660, max(480, parent.height() - 48)))
        self.report_combo.currentIndexChanged.connect(self._select_report)
        self.table.currentCellChanged.connect(lambda row, *_: self._select_decision(row))
        self._select_report(0)

    def _select_report(self, index):
        self.table.setRowCount(0)
        self.details.clear()
        self.current_decisions = []
        if not self.reports or index < 0:
            self.summary.setText(self.tr("暂无检查记录。完成一次新的 Faster Whisper 转录后可在这里查看。"))
            return
        self.current_report = self.reports[index]
        report = self.current_report
        self.current_decisions = report.get("decisions", [])
        status = {"checked": "已完成检查", "disabled": "检查已关闭",
                  "metadata_unavailable": "词级信息不可用，已保留原文"}.get(report.get("status"), "已记录")
        diagnostic = report.get("settings", {}).get("diagnostics", False)
        refined = report.get("refined_boundaries", 0)
        refined_part = f" · 断句边界重整 {refined} 处" if refined else ""
        pending = report.get("unresolved_regions", report.get("unresolved_repetitions", 0)
                             + report.get("failed_phrase_verifications", 0))
        self.summary.setText(f"{status} · 处理 {report.get('removed_cues', 0)} 条 · "
                             f"复转写 {report.get('repaired_regions', 0)} 处 · "
                             f"待复核 {pending} 处{refined_part} · "
                             + ("含保留候选的原因" if diagnostic else "开启诊断日志可查看更多保留原因"))
        self.table.setRowCount(len(self.current_decisions))
        ts_font = mono_font(12)
        ts_brush = QBrush(DesignTokens.text_muted())
        for row, decision in enumerate(self.current_decisions):
            start = decision.get("start_ms", 0)
            end = decision.get("end_ms", 0)
            ts = lambda value: f"{value // 3600000:02}:{value // 60000 % 60:02}:{value / 1000 % 60:05.2f}"
            values = [DECISIONS.get(decision.get("decision"), "保留"), f"{ts(start)}–{ts(end)}",
                      decision.get("text", ""), REASONS.get(decision.get("reason"), decision.get("reason", ""))]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                if column == 1:
                    item.setFont(ts_font)
                    item.setForeground(ts_brush)
                    item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, column, item)
        if self.current_decisions:
            self.table.selectRow(0)
            self._select_decision(0)

    def _select_decision(self, row):
        if not 0 <= row < len(self.current_decisions):
            return
        decision = self.current_decisions[row]
        evidence = decision.get("evidence", {})
        settings = self.current_report.get("settings", {})
        number = lambda key: "未知" if evidence.get(key) is None else f"{evidence[key]:.3f}"
        yes = lambda key: "是" if evidence.get(key) else "否"
        verification_line = ""
        if "verification_confirmed" in evidence:
            verdict = "已证实为真实对白" if evidence.get("verification_confirmed") else "未证实"
            verification_line = (
                f"二次复查结果：{verdict}（复查文本：{evidence.get('verification_text') or '空'}）\n"
            )
        elif evidence.get("retry_text"):
            verification_line = f"复转写候选：{evidence['retry_text']}\n"
        refiner = self.current_report.get("refiner_version", "")
        refiner_text = f"；断句重整：{refiner}" if refiner else ""
        self.details.setPlainText(
            f"判断依据：{REASONS.get(decision.get('reason'), decision.get('reason', ''))}\n"
            f"{verification_line}"
            f"已匹配套话：{yes('known_phrase')}；词时长异常分：{number('timing_score')}；"
            f"补充分：{number('supplementary_score')}；总分：{number('total_score')}（门槛 {settings.get('anomaly_threshold', '未知')}）\n"
            f"低概率词：{evidence.get('weak_word_count', 0)}/{evidence.get('word_count', 0)}，"
            f"占比 {number('low_probability_fraction')}（词概率门槛 {settings.get('low_probability', '未知')}）；"
            f"无语音概率：{number('no_speech_probability')}；平均解码对数概率：{number('average_log_probability')}\n"
            f"字幕间隔：前 {number('gap_before_seconds')} 秒，后 {number('gap_after_seconds')} 秒；"
            f"相邻异常候选：前 {yes('previous_candidate')}，后 {yes('next_candidate')}\n"
            f"距文件结束：{number('distance_to_end_seconds')} 秒；采用片尾放宽：{yes('tail_context')}；"
            f"压缩比：{number('compression_ratio')}；重复次数：{evidence.get('repetition_count', 1)}\n"
            f"匹配原字幕 {decision.get('matched_cues', 0)} 条，未匹配 {decision.get('unmatched_cues', 0)} 条，"
            f"回填 {decision.get('replacement_cues', 0)} 条\n"
            f"规则：{self.current_report.get('rule_version', '')}{refiner_text}；短语表：{self.current_report.get('phrase_versions', {})}"
        )


class HallucinationSettingGroup(SettingCardGroup):
    _applying_values = False

    def __init__(self, parent=None):
        super().__init__(QCoreApplication.translate("HallucinationSettingGroup", "防幻觉检查"), parent)
        self.enabled_card = SwitchSettingCard(FIF.CHECKBOX, self.tr("防幻觉过滤"),
            self.tr("识别完成后检查可疑字幕，默认采用保守规则"), cfg.hallucination_enabled, self)
        self.strength_card = ComboBoxSettingCard(cfg.hallucination_strength, FIF.SETTING,
            self.tr("过滤强度"), self.tr("保守保留更多字幕；均衡、积极会检查更多可疑片段"),
            [*FILTER_PRESETS, "自定义"], self)
        self.diagnostics_card = SwitchSettingCard(FIF.DOCUMENT, self.tr("诊断日志"),
            self.tr("同时记录可疑字幕被保留的原因，便于排查漏网"), cfg.hallucination_diagnostics, self)
        self.records_card = PushSettingCard(self.tr("查看记录"), FIF.HISTORY, self.tr("过滤记录"),
            self.tr("查看最近 20 份检查结果、过滤条数及判断依据"), self)
        self.phrases_card = PushSettingCard(self.tr("打开短语表"), FIF.FOLDER, self.tr("常见套话"),
            self.tr("按语言维护短语，新建转录任务时采用更新内容"), self)
        self.advanced = CollapsibleGroupCard(FIF.SETTING, self.tr("高级参数"),
            self.tr("调整阈值后标记为自定义，可恢复保守默认值"), self)
        self.controls = {}
        numbers = [
            ("gap_seconds", "双侧空隙（秒）", "相邻异常候选也可满足对应一侧的条件", .1, 10, 1, .1),
            ("long_gap_seconds", "单侧大空隙（秒）", "与另一侧异常候选联合判断", .1, 30, 1, .5),
            ("low_probability", "低概率词阈值", "词概率低于此值时计为低概率词", .01, .99, 2, .01),
            ("weak_word_ratio", "低概率词比例", "至少有 3 个有效词时，达到此比例视为证据较弱", .1, 1, 2, .05),
            ("anomaly_threshold", "异常分门槛", "更低的门槛会检查更多时间对齐异常片段", .5, 20, 1, .5),
            ("tail_window_seconds", "片尾窗口（秒）", "按完整音频时长计算，不使用最后一条字幕代替", 1, 300, 0, 10),
            ("tail_gap_seconds", "片尾空隙（秒）", "片尾仍需异常对齐和套话或弱声学证据", .1, 10, 1, .1),
            ("compression_ratio_threshold", "压缩比门槛", "压缩比偏高只增加补充分，不独立删除字幕", 1, 10, 1, .1),
            ("japanese_long_word_seconds", "日语单字长时长（秒）", "仅对日语的单字对齐单元增加异常分", 3, 15, 1, .5),
        ]
        switches = [
            ("known_only", "仅处理已知套话", "只检查短语表匹配内容，其他内容保留"),
            ("tail_relaxation", "片尾放宽空隙", "默认关闭；仍保留异常对齐和其他证据要求"),
            ("supplementary_signals", "压缩比和重复辅助", "结合词级时间识别异常重复，并用本地模型复转写对应区间"),
            ("japanese_timing_boost", "日语单字长时长加权", "日语单字被异常拉长时增加判断分数"),
        ]
        for name, title, content, minimum, maximum, decimals, step in numbers:
            card = DoubleSpinBoxSettingCard(getattr(cfg, f"hallucination_{name}"), FIF.SETTING,
                self.tr(title), self.tr(content), minimum, maximum, decimals, step, self)
            self.controls[name] = card
        for name, title, content in switches:
            self.controls[name] = SwitchSettingCard(FIF.CHECKBOX, self.tr(title), self.tr(content),
                getattr(cfg, f"hallucination_{name}"), self)
        self.controls["repeat_min_count"] = SpinBoxSettingCard(cfg.hallucination_repeat_min_count,
            FIF.SYNC, self.tr("连续重复次数"), self.tr("达到次数后增加补充分，仍需其他异常证据"), 2, 10, self)
        for name in ("gap_seconds", "long_gap_seconds", "low_probability", "weak_word_ratio", "anomaly_threshold",
                     "known_only", "tail_relaxation", "tail_window_seconds", "tail_gap_seconds",
                     "supplementary_signals", "compression_ratio_threshold", "repeat_min_count",
                     "japanese_timing_boost", "japanese_long_word_seconds"):
            self.advanced.addGroupWidget(self.controls[name])
        self.reset_card = PushSettingCard(self.tr("恢复默认"), FIF.SYNC, self.tr("恢复保守默认值"),
            self.tr("恢复防幻觉参数，保留当前模型与转录设置"), self)
        self.advanced.addGroupWidget(self.reset_card)
        self.addSettingCards([self.enabled_card, self.strength_card, self.diagnostics_card,
                              self.records_card, self.phrases_card, self.advanced])
        cfg.hallucination_strength.valueChanged.connect(self._apply_strength)
        cfg.hallucination_enabled.valueChanged.connect(self._update_enabled)
        for name in self.controls:
            getattr(cfg, f"hallucination_{name}").valueChanged.connect(self._mark_custom)
        for name in ("tail_relaxation", "supplementary_signals", "japanese_timing_boost"):
            getattr(cfg, f"hallucination_{name}").valueChanged.connect(self._update_enabled)
        self.reset_card.clicked.connect(self._reset)
        self.records_card.clicked.connect(self._show_records)
        self.phrases_card.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(PHRASE_DIRECTORY))))
        self._update_enabled()

    def _mark_custom(self, *_):
        if not HallucinationSettingGroup._applying_values:
            cfg.set(cfg.hallucination_strength, "自定义")

    def _set_values(self, values):
        HallucinationSettingGroup._applying_values = True
        try:
            for name, value in values.items():
                cfg.set(getattr(cfg, f"hallucination_{name}"), value, save=False)
            cfg.save()
        finally:
            HallucinationSettingGroup._applying_values = False
        self._update_enabled()

    def _apply_strength(self, name):
        if not HallucinationSettingGroup._applying_values and name in FILTER_PRESETS:
            self._set_values(FILTER_PRESETS[name])

    def _reset(self):
        self._set_values(HallucinationConfig().to_dict())
        cfg.set(cfg.hallucination_strength, "保守")

    def _update_enabled(self, *_):
        enabled = cfg.hallucination_enabled.value
        self.strength_card.setEnabled(enabled)
        self.diagnostics_card.setEnabled(enabled)
        self.advanced.setEnabled(enabled)
        for name, card in self.controls.items():
            card.setEnabled(enabled)
        for name in ("tail_window_seconds", "tail_gap_seconds"):
            self.controls[name].setEnabled(enabled and cfg.hallucination_tail_relaxation.value)
        for name in ("compression_ratio_threshold", "repeat_min_count"):
            self.controls[name].setEnabled(enabled and cfg.hallucination_supplementary_signals.value)
        self.controls["japanese_long_word_seconds"].setEnabled(enabled and cfg.hallucination_japanese_timing_boost.value)

    def _show_records(self):
        dialog = HallucinationRecordsDialog(self.window())
        dialog.exec_()
        dialog.deleteLater()
