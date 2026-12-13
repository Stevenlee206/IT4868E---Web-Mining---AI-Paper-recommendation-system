"""Fold construction. The random call order here defines the folds: do not reorder."""

import numpy as np
from scipy import sparse

from .common import check_parameters, source_matrix
from .foldbuilder import ColdFoldBuilder, WarmFoldBuilder
from .split import Split
from .validation import validate_folds


def _select_positive_pairs(original, rows, keep):
    """
    Retain the entries with keep=True in a matrix of the same size.
    """
    return sparse.csr_matrix(
        (np.ones(np.count_nonzero(keep), dtype=np.float32), (rows[keep], original.indices[keep])),
        shape=original.shape,
    )


# Select the class to create the fold by script name.
BUILDERS = {"warm": WarmFoldBuilder, "cold": ColdFoldBuilder}


def make_folds( interactions, scenario="warm",
                seed=42, n_folds=5, validation_fraction=0.1) -> list[Split]:
    """
    Build genuine outer CV: each eligible save is tested exactly once.

    Validation is freshly sampled WITHIN each outer training partition, not
    taken from that fold's test set. Validation sets may overlap across runs;
    this is normal in outer CV. Outer test sets never overlap. Fractions refer
    to eligible pairs for warm and item counts for cold, not cold save counts.
    Warm articles with fewer than n_folds saves never enter validation/test.
    """
    if scenario not in BUILDERS:
        raise ValueError("scenario must be warm or cold")
    check_parameters(seed, n_folds, validation_fraction)
    seed, n_folds = int(seed), int(n_folds)
    original = source_matrix(interactions)
    n_users, n_items = original.shape
    if not n_users or not n_items or not original.nnz:
        raise ValueError("Cannot split an empty interaction dataset")

    # Seed [seed, 0] cho outer fold, [seed, 1, fold] cho validation của từng fold.
    builder = BUILDERS[scenario](original, n_folds, validation_fraction)
    builder.assign_outer(np.random.default_rng(np.random.SeedSequence([seed, 0])))
    rows = builder.rows
    folds = []
    for fold in range(n_folds):
        inner_rng = np.random.default_rng(np.random.SeedSequence([seed, 1, fold]))
        is_val, is_test, train_items, val_items, test_items, vp, tp = builder.build(fold, inner_rng)
        # Saves that are not related to testing or validation are related to training.
        result = Split(
            _select_positive_pairs(original, rows, ~(is_test | is_val)),
            _select_positive_pairs(original, rows, is_val),
            _select_positive_pairs(original, rows, is_test),
            train_items.copy(),
            val_items.copy(),
            test_items.copy(),
            scenario,
            seed,
            fold,
            n_folds,
            float(validation_fraction),
            vp,
            tp,
        )
        result.validate(original)
        folds.append(result)
    validate_folds(folds, original, validate_individual=False)
    return folds
