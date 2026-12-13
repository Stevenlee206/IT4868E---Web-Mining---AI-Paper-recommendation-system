"""
Base class used for creating folds.
"""

from abc import ABC, abstractmethod

import numpy as np


class FoldBuilder(ABC):
    """
    Main frame to split user x paper matrix to folds.

    2 abstract methods :
    1. assign_outer(): call once, decide the test part of each fold.
    2. build(): call for each fold, take additional validation from the part that is not test.

    """

    def __init__(self, original, n_folds, validation_fraction):
        # original: binary CSR matrix, rows are users, columns are articles.
        self.original = original
        self.n_folds = n_folds
        self.validation_fraction = validation_fraction
        self.n_users, self.n_items = original.shape # (5551,16980)
        """
        Extract 204986 cells with value 1.0 into 2 arrays (204986)
        (rows[i], cols[i]) are the coordinates of the i-th saved move
        """
        self.rows = np.repeat(np.arange(self.n_users), np.diff(original.indptr))
        self.cols = original.indices
        self.all_items = np.arange(self.n_items, dtype=np.int64) # Store id of all papers (16980,)

    @abstractmethod
    def assign_outer(self, rng):
        """
        Split outer fold, shared for all folds.
        """

    @abstractmethod
    def build(self, fold, inner_rng):
        """
        Split data for a fold.

        return (is_val, is_test, train_items, val_items, test_items, vp, tp):
        - is_val : is_val[i] = True if it is stored in the val set
        - is_test: is_test[i] = True if it is stored in the test set.
        - train_items, val_items, test_items: paper ID of each set.
        - vp, tp : mask user-article pair in compressed bit form (only warm, cold is None)
        """
