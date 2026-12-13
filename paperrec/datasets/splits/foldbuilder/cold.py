"""
Cold-start split fold.
"""

import numpy as np

from .base import FoldBuilder


class ColdFoldBuilder(FoldBuilder):
    """
    Cold-start: articles in validation and test are not in training.

    The splitting is done by article (column), not by each save turn.
    Each article is tested correctly once across the folds.
    """

    def assign_outer(self, rng):
        # Check if num of paper is smaller than num of fold
        if self.n_items < self.n_folds:
            raise ValueError("Cold CV needs at least n_folds articles")
        # item_fold[i] = the fold in which paper i is used as the test.
        self.item_fold = np.empty(self.n_items, dtype=np.int16)
        for fold, items in enumerate(np.array_split(rng.permutation(self.all_items), self.n_folds)):
            self.item_fold[items] = fold

    def build(self, fold, inner_rng):
        """
        Split data at the article level (column-wise) for a specific fold
        """
        test_items = np.flatnonzero(self.item_fold == fold)
        remaining = np.flatnonzero(self.item_fold != fold)
        # Allocate at least one paper for validation and reserve at least one for training.
        n_val = min(max(1, round(self.n_items * self.validation_fraction)), len(remaining) - 1)
        val_items = np.sort(inner_rng.permutation(remaining)[:n_val])
        train_items = np.setdiff1d(remaining, val_items)

        # A save belongs to a section determined by the article it's associated with.
        is_test = self.item_fold[self.cols] == fold
        is_val = np.isin(self.cols, val_items)
        return is_val, is_test, train_items, val_items, test_items, None, None
