"""Delivery checklist. Recompute from the complete live queue each time it opens."""
from PyQt5.QtWidgets import (QDialog, QHBoxLayout, QLabel, QListWidget, QPushButton,
                             QTabWidget, QVBoxLayout)

from app.components.subtitle_edit_controls import output_review_summary, reveal_review_item
from app.core.subtitle_processor.agent_review.models import ACTION_LABELS_ZH
from app.core.subtitle_processor.review_delivery import character_warnings
from app.core.subtitle_processor.semantic_review import row_stamp
from app.core.subtitle_processor.review_policy import CATEGORY_ALIGNMENT, CATEGORY_MISSING


def show_delivery(page):
    page._commit_subtitle_editor()
    ws = page.workspace
    data = page.model._data
    lang = page._agent_target_language()
    summary = output_review_summary(page)
    rows = list(data.values())
    groups = {name: [] for name in ("补翻", "语义补检", "人名与称呼", "漏句", "时间轴", "其他核查", "裁决记录")}
    def add(group, index, reason, iid=""):
        text = f"第 {index + 1} 行" if index >= 0 else "区间"
        if 0 <= index < len(rows):
            row = rows[index]
            text += "    " + str(row.get("translated_subtitle") or row.get("original_subtitle") or "")[:45]
        groups[group].append((f"{text}    {reason}", index, iid))
    for idx in sorted(set(summary.stale + summary.missing)):
        add("补翻", idx, "译文过期" if idx in summary.stale else "缺译")
    results = {x[0]: x[1] for x in ws.semantic_report.results} if ws.semantic_report and summary.covered else {}
    for idx, row in enumerate(rows):
        if row.get("review_status") != "ignored" and results.get(row.get("segment_id")) != row_stamp(row):
            add("语义补检", idx, "未覆盖当前文字或时间轴")
    for idx, labels in sorted(character_warnings(data, ws.active_project_context, lang).items()):
        add("人名与称呼", idx, " · ".join(labels))
    for item in ws.review_service.build_queue(scope="all"):
        if item.is_dismissed or item.priority != "high" and item.item_id not in ws.agent_advisories:
            continue
        adv = ws.agent_advisories.get(item.item_id, {})
        kind = adv.get("suggestion", {}).get("kind")
        group = "其他核查"
        if item.category == CATEGORY_MISSING or kind == "insert":
            group = "漏句"
        elif item.category == CATEGORY_ALIGNMENT or kind in ("split", "retime"):
            group = "时间轴"
        add(group, item.row_index, item.title + "  " + adv.get("reason", ""), item.item_id)
    for idx in summary.unverified:
        add("其他核查", idx, "原文尚未核实")
    by_id = {row["segment_id"]: idx for idx, row in enumerate(rows) if row.get("segment_id")}
    applied = 0
    for receipt in ws.review_receipts.values():
        status = receipt.get("status", "已应用")
        applied += status in ("已应用", "关联已核查", "已采纳时间轴")
        index = by_id.get(str(receipt.get("segment_id", "")), -1)
        action = ACTION_LABELS_ZH.get(str(receipt.get("action")), "")
        title = receipt.get("title") or receipt.get("item_id")
        groups["裁决记录"].append((
            f"{status} · {action}    {title}    {receipt.get('reason', '')}", index, "",
        ))
    dialog = QDialog(page)
    dialog.setWindowTitle("交付检查")
    dialog.resize(860, 535)
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel(summary.describe() + f"\n累计应用 {applied} 项 · 仍匹配当前字幕的待确认建议 {len(ws.agent_advisories)} 项", dialog))
    layout.addWidget(QLabel("高风险按当前证据统计。字幕变动后，旧建议可能失效，仍需核查的区间会保留。", dialog))
    tabs = QTabWidget(dialog)
    layout.addWidget(tabs)
    def locate(target):
        _, index, iid = target
        if index < 0 and not iid:
            return
        dialog.accept()
        if iid:
            reveal_review_item(page, iid)
        elif index >= 0:
            page.focus_subtitle_row(index)
    for name, entries in groups.items():
        listing = QListWidget(tabs)
        listing.setWordWrap(True)
        listing.addItems([r[0] for r in entries])
        listing.itemActivated.connect(lambda item, group=entries: locate(group[item.listWidget().row(item)]))
        tabs.addTab(listing, f"{name} ({len(entries)})")
    tabs.setCurrentIndex(next((n for n, g in enumerate(groups.values()) if g), 0))
    layout.addWidget(QLabel("双击问题定位字幕。人名提示仅供比对，确认同一人物后再更新术语表。", dialog))
    buttons = QHBoxLayout()
    layout.addLayout(buttons)
    editable = [i for _, i, _ in groups["补翻"] if rows[i].get("review_status") != "frozen"]
    def action(title, enabled, callback):
        button = QPushButton(title, dialog)
        button.setEnabled(bool(enabled) and not page.is_processing)
        button.clicked.connect(lambda: (dialog.accept(), callback()))
        buttons.addWidget(button)
    action("补翻缺译及过期行", editable, lambda: page.retranslate_selected_rows(editable))
    action("补检未覆盖行", groups["语义补检"], page.start_semantic_scan)
    action("导出复核包", summary.risks, lambda: page.export_agent_review_pack(semantic_only=True))
    action("选择千问快听范围", rows, page.open_batch_relisten_picker)
    close = QPushButton("关闭", dialog)
    close.clicked.connect(dialog.reject)
    buttons.addWidget(close)
    dialog.exec_()
    dialog.deleteLater()
