"""Time windows for audition and local decoding of subtitle row payloads."""


def group_relisten_rows(rows, *, max_span_ms=12000, consecutive=False):
    groups = []
    group_end = 0
    for item in sorted(rows, key=lambda row: (row[2], row[0])):
        idx, _, start, end, _ = item
        if groups:
            first, last = groups[-1][0], groups[-1][-1]
            if (start - group_end <= 400 and end > start and first[3] > first[2]
                    and max(end, group_end) - first[2] <= max_span_ms
                    and (not consecutive or idx == last[0] + 1)):
                group_end = max(end, group_end)
                groups[-1].append(item)
                continue
        group_end = end
        groups.append([item])
    return groups


def _needs_joint_audio(left, right):
    # Adjacent complete cues do not warrant a second decoding pass.
    if min(left[3] - left[2], right[3] - right[2]) < 300:
        return True
    a, b = left[4].strip(), right[4].strip()
    if not a or not b:
        return False
    if a == b:
        return True
    from app.core.bk_asr.japanese_segment_refiner import _is_midword_chop
    return right[2] - left[3] <= 150 and _is_midword_chop(a, b)


def relisten_targets(rows, include_merged, *, selective=False):
    groups = group_relisten_rows(rows, max_span_ms=15000, consecutive=True) if include_merged else []
    if selective:
        runs = []
        for group in groups:
            run = []
            for row in group:
                if run and not _needs_joint_audio(run[-1], row):
                    runs.append(run)
                    run = []
                run.append(row)
            runs.append(run)
        groups = runs
    targets = []
    grouped = set()
    for group in groups:
        if len(group) < 2:
            continue
        indices = tuple(row[0] for row in group)
        grouped.update(indices)
        targets.append(dict(row_index=-1, row_key=f"{group[0][1]}–{group[-1][1]} (合并整段)",
                            start_ms=group[0][2], end_ms=max(row[3] for row in group), is_merged=True,
                            current_text=" / ".join(dict.fromkeys(row[4].strip() for row in group if row[4].strip())),
                            source_rows=indices, member_spans=[(row[2], row[3]) for row in group]))
    for idx, key, start, end, text in sorted(rows):
        if selective and idx in grouped:
            continue
        targets.append(dict(row_index=idx, row_key=str(key), start_ms=start, end_ms=end,
                            current_text=text, source_rows=(idx,), is_merged=False))
        if idx in grouped and 0 < end - start < 300:
            targets[-1]["audition_only"] = True
    return targets
