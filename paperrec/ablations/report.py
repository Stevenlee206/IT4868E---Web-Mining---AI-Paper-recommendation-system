"""Write the Markdown report: setup, hand-written notes, figures and tables."""

from pathlib import Path

METRIC_TITLES = {
    "recall@20": "Recall@20",
    "ndcg@20": "NDCG@20",
    "precision@20": "Precision@20",
    "hit_rate@20": "Hit rate@20",
    "coverage@20": "Độ phủ catalog@20",
    "popularity@20": "Độ phổ biến của bài được gợi ý (số lượt lưu trong train)",
}


def _format(metric, value):
    digits = 1 if metric == "popularity@20" else 4
    return f"{value['mean']:.{digits}f} ± {value['std']:.{digits}f}"


def _metric_table(summary, groups, models, labels, scenario, metric):
    header = " | ".join(g.label for g in groups)
    lines = [f"| Model | {header} |", "|---|" + "---|" * len(groups)]
    for model in models:
        if model in summary[scenario]:
            cells = " | ".join(
                _format(metric, summary[scenario][model][g.key][metric]) for g in groups
            )
            lines.append(f"| {labels[model]} | {cells} |")
    return "\n".join(lines)


def _group_table(groups, group_sizes):
    lines = [
        "| Nhóm | Tổng số bài đã lưu | Số user | Bài trong train (warm, TB mỗi user) |",
        "|---|---|---|---|",
    ]
    for group in groups:
        size = group_sizes[group.key]
        lines.append(
            f"| {group.label} | {group.min_saves}–{group.max_saves} | {len(group.users)} "
            f"| {size:.1f} |"
        )
    return "\n".join(lines)


def _setup_notes(partition):
    return "\n".join(
        (
            "- Dùng top-20 đã lưu từ các lần chạy benchmark trên Kaggle, **không train lại**.",
            (
                f"- Partition: **{partition}**. Mỗi số là trung bình ± độ lệch chuẩn của 5 fold, "
                "mỗi fold lấy trung bình trên user của nhóm."
            ),
            (
                "- 3 nhóm cắt theo tertile của tổng số bài đã lưu, nên một user ở cùng một nhóm "
                "trong mọi fold và cả warm lẫn cold."
            ),
            "- Chạy lại: `python -m paperrec.ablations.user_activity`",
        )
    )


def write_report(
    path: Path, *, summary, groups, group_sizes, models, labels, figures, partition, notes
):
    """figures is a list of (file name, caption); notes is Markdown or an empty string."""
    parts = [
        "# Ablation: chất lượng gợi ý theo mức độ hoạt động của user",
        "## Cách làm",
        _setup_notes(partition),
        _group_table(groups, group_sizes),
    ]
    if notes:
        parts.append(notes.strip())
    parts.append("## Biểu đồ")
    parts += [f"![{caption}](figures/{name})" for name, caption in figures]
    parts.append("## Bảng số liệu")
    for scenario in summary:
        for metric, title in METRIC_TITLES.items():
            if metric in next(iter(summary[scenario].values()))["light"]:
                parts.append(f"### {scenario}-start: {title}")
                parts.append(_metric_table(summary, groups, models, labels, scenario, metric))
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
