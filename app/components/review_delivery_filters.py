"""Delivery filters share the editor's live queue and row inspector."""
from app.components.subtitle_edit_controls import output_review_summary
from app.core.subtitle_processor.agent_review.models import ACTION_LABELS_ZH
from app.core.subtitle_processor.review_delivery import character_warnings
from app.core.subtitle_processor.semantic_review import semantic_stamps
from app.core.subtitle_processor.review_policy import (
    CATEGORY_ALIGNMENT, CATEGORY_MISSING, CATEGORY_TRANSLATION,
    PRIORITY_HIGH, PRIORITY_LOW, PRIORITY_MEDIUM, ReviewQueueItem,
)

DELIVERY_FILTERS = {
    "delivery_translation": "缺译与过期",
    "delivery_scan": "语义补检",
    "delivery_names": "人名与称呼",
    "delivery_gaps": "漏句",
    "delivery_timing": "时间轴",
    "delivery_risks": "其他核查",
    "delivery_history": "裁决记录",
    "delivery_sample": "漏检抽查",
}


def delivery_groups(page, selected=None):
    """Include both review scopes. Never feed display-only entries back to Agent export."""
    ws = page.workspace
    data = page.model._data
    language = page._agent_target_language()
    queue = page._all_items if page._review_scope == "all" else ws.review_service.build_queue(scope="all")
    summary = output_review_summary(page, queue=queue)
    rows = list(data.values())
    groups = {name: [] for name in DELIVERY_FILTERS}

    def add_row(group, index, reason):
        row = rows[index]
        sid = row.get("segment_id") or ""
        groups[group].append(ReviewQueueItem(
            item_id=f"{group}:{sid or index}", source="manual", category=CATEGORY_TRANSLATION,
            priority=PRIORITY_MEDIUM, title=f"第 {index + 1} 行 · {reason}", plain_reason=reason,
            start_ms=row["start_time"], end_ms=row["end_time"], row_index=index, segment_id=sid,
            official_text=row.get("original_subtitle") or "", translated_text=row.get("translated_subtitle") or "",
        ))

    if selected == "delivery_sample":
        from app.core.subtitle_processor.review_detection import audit_sample
        for idx, label in audit_sample(data, queue, ws.review_audit, ws.effective_target_language(),
                                      getattr(ws.shadow_report, "evidence", ())):
            add_row("delivery_sample", idx, f"抽查 · {label}。在详情「更多」中标记发现问题或未发现问题。")
    if selected in (None, "delivery_translation"):
        stale = set(summary.stale)
        for idx in sorted(stale.union(summary.missing)):
            add_row("delivery_translation", idx, "译文过期" if idx in stale else "缺译")
    if selected in (None, "delivery_scan") and summary.covered < summary.total:
        results = {x[0]: x[1] for x in ws.semantic_report.results} if summary.covered else {}
        stamps = semantic_stamps(rows)
        for idx, row in enumerate(rows):
            if row.get("review_status") == "ignored":
                continue
            if results.get(row.get("segment_id")) != stamps.get(row.get("segment_id")):
                add_row("delivery_scan", idx, "未覆盖当前文字或时间轴")
    if selected in (None, "delivery_names"):
        warnings = character_warnings(data, ws.active_project_context, language)
        grouped = set()
        for item in queue:
            if item.source != "semantic" or not item.related_rows:
                continue
            matched = {label for label in warnings.get(item.row_index, ()) if label in item.plain_reason}
            if matched:
                grouped.update(matched)
                if not item.is_dismissed:
                    groups["delivery_names"].append(item)
        for idx, labels in sorted(warnings.items()):
            remaining = [label for label in labels if label not in grouped]
            if remaining:
                add_row("delivery_names", idx, " · ".join(remaining))
    missing = set(summary.missing)
    for item in queue:
        if item.is_dismissed or (item.priority != PRIORITY_HIGH and item.item_id not in ws.agent_advisories):
            continue
        if item.item_id.startswith("tr-empty:") and item.row_index in missing:
            continue
        adv = ws.agent_advisories.get(item.item_id, {})
        kind = adv.get("suggestion", {}).get("kind")
        if item.category == CATEGORY_MISSING or kind == "insert":
            groups["delivery_gaps"].append(item)
        elif item.category == CATEGORY_ALIGNMENT or kind in ("split", "retime"):
            groups["delivery_timing"].append(item)
        else:
            groups["delivery_risks"].append(item)
    if selected in (None, "delivery_risks"):
        flagged = {it.row_index for it in groups["delivery_risks"] if it.item_id.startswith(("tr-note:", "tr-corr:"))}
        for idx in summary.unverified:
            if idx not in flagged:
                add_row("delivery_risks", idx, "原文尚未核实")
    if selected in (None, "delivery_history"):
        by_id = {row["segment_id"]: row for row in rows if row.get("segment_id")}
        for key, receipt in ws.review_receipts.items():
            row = by_id.get(str(receipt.get("segment_id", "")), {})
            status = receipt.get("status", "已应用")
            action = ACTION_LABELS_ZH.get(str(receipt.get("action")), "")
            title = receipt.get("title") or receipt.get("item_id")
            reason = receipt.get("reason") or "未附裁决说明"
            groups["delivery_history"].append(ReviewQueueItem(
                item_id=f"receipt:{key}", source="receipt", category=CATEGORY_TRANSLATION,
                priority=PRIORITY_LOW, title=f"{status} · {action} · {title}", plain_reason=reason,
                start_ms=row.get("start_time", 0), end_ms=row.get("end_time", 0),
                segment_id=row.get("segment_id", ""), translated_text=reason,
            ))
    return summary, groups
