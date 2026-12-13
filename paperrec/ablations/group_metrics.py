"""Metrics of one model, averaged over the users of each activity group."""

import numpy as np

from .stored_results import FoldResult
from .user_groups import UserGroup

TOP_K = 20


def hits_per_user(result: FoldResult, targets) -> np.ndarray:
    """Number of held-out saves found in each user's top-20 list."""
    return np.array(
        [
            np.isin(items, targets[user].indices).sum()
            for user, items in zip(result.users, result.top_items, strict=True)
        ]
    )


def fold_metrics(result: FoldResult, split, partition: str, group: UserGroup) -> dict:
    """Accuracy and recommendation behaviour for one group on one fold."""
    targets = getattr(split, partition)
    hits = hits_per_user(result, targets)
    relevant = np.diff(targets.indptr)[result.users]
    if not np.allclose(hits / relevant, result.recall, atol=1e-6):
        raise ValueError("Stored recall does not match the split; results are misaligned")

    mask = np.isin(result.users, group.users)
    recommended = result.top_items[mask]
    metrics = {
        "users": int(mask.sum()),
        "recall@20": float(result.recall[mask].mean()),
        "ndcg@20": float(result.ndcg[mask].mean()),
        "precision@20": float(hits[mask].mean() / TOP_K),
        "hit_rate@20": float((hits[mask] > 0).mean()),
        "coverage@20": float(len(np.unique(recommended)) / split.train.shape[1]),
    }
    if split.scenario == "warm":  # cold candidates have no training saves
        popularity = np.bincount(split.train.indices, minlength=split.train.shape[1])
        metrics["popularity@20"] = float(popularity[recommended].mean())
    return metrics


def summarize(rows: list[dict]) -> dict:
    """Mean and sample standard deviation of each metric over the folds."""
    return {
        name: {
            "mean": float(np.mean([row[name] for row in rows])),
            "std": float(np.std([row[name] for row in rows], ddof=1)),
        }
        for name in rows[0]
    }
