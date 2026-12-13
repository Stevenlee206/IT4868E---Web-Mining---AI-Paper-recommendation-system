"""Read the per-user results that `paperrec.benchmark run` saved."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCENARIOS = ("warm", "cold")


@dataclass(frozen=True)
class FoldResult:
    users: np.ndarray  # evaluated user IDs
    top_items: np.ndarray  # [users, 20] recommended paper IDs, best first
    recall: np.ndarray  # recall@20 per user
    ndcg: np.ndarray  # ndcg@20 per user


def find_reports(root) -> dict[tuple[str, str], Path]:
    """Map (scenario, model) to its report, searching root and its job folders."""
    reports = {}
    for path in sorted(Path(root).glob("**/benchmark/*/*.json")):
        scenario, model = path.parent.name, path.stem
        if scenario not in SCENARIOS:
            continue
        if (scenario, model) in reports:
            raise ValueError(f"Two reports for {scenario} {model}: {path}")
        reports[scenario, model] = path
    if not reports:
        raise FileNotFoundError(f"No benchmark results under {root}")
    return reports


def load_folds_results(report_path: Path, splits, partition: str) -> list[FoldResult]:
    """Load one model's folds, refusing results made with different splits."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    saved = [fold["split_fingerprint"] for fold in report["folds"]]
    if saved != [split.fingerprint() for split in splits]:
        raise ValueError(f"{report_path} was produced with different splits")
    with np.load(report_path.with_suffix(".npz"), allow_pickle=False) as arrays:
        return [
            FoldResult(
                *(
                    arrays[f"{partition}_{split.fold}_{name}"]
                    for name in ("users", "top", "recall@20", "ndcg@20")
                )
            )
            for split in splits
        ]
