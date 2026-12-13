"""Compare how every model serves users with small and large libraries.

Example: python -m paperrec.ablations.user_activity

Trains nothing: it regroups the per-user results saved by paperrec.benchmark.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..benchmark import MODELS
from ..datasets import load_citeulike_a
from ..datasets.splits import load_folds
from ..experiments.cli import add_data_args
from .figures import group_dot_plot
from .group_metrics import fold_metrics, summarize
from .report import write_report
from .stored_results import SCENARIOS, find_reports, load_folds_results
from .user_groups import activity_groups

LABELS = {
    "tfidf": "TF-IDF",
    "bm25": "BM25",
    "lsi": "LSI",
    "lda": "LDA",
    "item-knn": "ItemKNN",
    "wmf": "WMF (masked)",
    "wmf-unmasked": "WMF (unmasked, đối chứng)",
    "specter2-base": "SPECTER2 base",
    "specter2-adapter": "SPECTER2 + adapter",
    "node2vec-citation": "Node2Vec citation",
    "node2vec-bipartite": "Node2Vec bipartite",
    "gcn-bce": "GCN",
    "nograph-bce": "GCN không đồ thị",
    "gcn-bce-add": "GCN residual",
}

FIGURES = (
    ("recall@20", "recall_by_group.png", "Recall@20 theo nhóm user"),
    ("ndcg@20", "ndcg_by_group.png", "NDCG@20 theo nhóm user"),
    ("precision@20", "precision_by_group.png", "Precision@20 theo nhóm user"),
    ("hit_rate@20", "hit_rate_by_group.png", "Hit rate@20 theo nhóm user"),
    ("coverage@20", "coverage_by_group.png", "Độ phủ catalog@20 theo nhóm user"),
    ("popularity@20", "popularity_by_group.png", "Độ phổ biến của bài được gợi ý (warm)"),
)


def analyze(dataset, folds, reports, groups, partition):
    """Return {scenario: {model: {group: {metric: {mean, std}}}}}."""
    summary = {}
    for scenario in SCENARIOS:
        summary[scenario] = {}
        for model in MODELS:
            if (scenario, model) not in reports:
                continue
            splits = folds[scenario]
            results = load_folds_results(reports[scenario, model], splits, partition)
            summary[scenario][model] = {
                group.key: summarize(
                    [
                        fold_metrics(r, s, partition, group)
                        for r, s in zip(results, splits, strict=True)
                    ]
                )
                for group in groups
            }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--results", type=Path, default=Path("results/kaggle"))
    parser.add_argument("--partition", choices=("validation", "test"), default="test")
    parser.add_argument("--output", type=Path, default=Path("results/ablations"))
    args = parser.parse_args(argv)

    reports = find_reports(args.results)
    dataset = load_citeulike_a(args.data)
    folds = {s: load_folds(args.splits / s, dataset) for s in SCENARIOS}
    groups = activity_groups(np.diff(dataset.interactions.indptr))
    summary = analyze(dataset, folds, reports, groups, args.partition)
    group_sizes = {
        g.key: float(np.mean([np.diff(f.train.indptr)[g.users].mean() for f in folds["warm"]]))
        for g in groups
    }

    figure_dir = args.output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    models = [m for m in MODELS if any(m in by_model for by_model in summary.values())]
    for metric, name, title in FIGURES:
        group_dot_plot(summary, groups, models, LABELS, metric, title, figure_dir / name)

    (args.output / "user_activity.json").write_text(
        json.dumps({"partition": args.partition, "summary": summary}, indent=1), encoding="utf-8"
    )
    notes = args.output / "notes.md"
    write_report(
        args.output / "ablation.md",
        summary=summary,
        groups=groups,
        group_sizes=group_sizes,
        models=models,
        labels=LABELS,
        figures=[(name, title) for _, name, title in FIGURES],
        partition=args.partition,
        notes=notes.read_text(encoding="utf-8") if notes.exists() else "",
    )
    print(f"Wrote {args.output / 'ablation.md'} and {len(FIGURES)} figures", flush=True)


if __name__ == "__main__":
    main()
