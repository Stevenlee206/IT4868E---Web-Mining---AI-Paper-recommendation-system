"""
Leakage and consistency checks for one split and for a full set of folds.
"""

import numpy as np
from scipy import sparse

from .common import PHASES, check_parameters, packed_contains, source_matrix


def validate_split(split, original):
    original = source_matrix(original)
    _validate_common(split, original)
    if split.scenario == "cold":
        _validate_cold(split, original)
    else:
        _validate_warm(split, original)


def _validate_common(split, original):
    if split.scenario not in ("warm", "cold"):
        raise ValueError("scenario must be warm or cold")
    check_parameters(split.seed, split.n_folds, split.validation_fraction)
    if not isinstance(split.fold, (int, np.integer)) or not 0 <= split.fold < split.n_folds:
        raise ValueError("Invalid fold index")
    matrices = [getattr(split, phase) for phase in PHASES]
    for matrix in matrices:
        if not sparse.isspmatrix_csr(matrix) or matrix.shape != original.shape:
            raise ValueError("Split matrices must be CSR with original shape")
        if not matrix.has_canonical_format or np.any(matrix.data != 1):
            raise ValueError("Split matrices must be canonical binary CSR without stored zeros")
    for a, b in ((0, 1), (0, 2), (1, 2)):
        if matrices[a].multiply(matrices[b]).nnz:
            raise ValueError("Positive interaction leakage between partitions")
    if (split.train + split.validation + split.test != original).nnz:
        raise ValueError("Partitions must reconstruct every original save")
    n_items = original.shape[1]
    for phase in PHASES:
        items = getattr(split, f"{phase}_items")
        if (
            not isinstance(items, np.ndarray)
            or items.ndim != 1
            or not np.issubdtype(items.dtype, np.integer)
            or np.any((items < 0) | (items >= n_items))
            or not np.array_equal(items, np.unique(items))
        ):
            raise ValueError(f"{phase}_items must be sorted unique valid IDs")


def _validate_cold(split, original):
    n_items = original.shape[1]
    if split.validation_candidates_packed is not None or split.test_candidates_packed is not None:
        raise ValueError("Cold candidate pools must use item IDs, not pair masks")
    combined = np.concatenate([getattr(split, f"{p}_items") for p in PHASES])
    if not np.array_equal(np.sort(combined), np.arange(n_items)):
        raise ValueError("Cold item pools must partition ALL item IDs")
    for phase in PHASES:
        matrix = getattr(split, phase)
        if not np.all(np.isin(matrix.indices, getattr(split, f"{phase}_items"))):
            raise ValueError(f"Cold {phase} contains an item from another pool")


def _validate_warm(split, original):
    n_users, n_items = original.shape
    eligible = np.flatnonzero(np.bincount(original.indices, minlength=n_items) >= split.n_folds)
    if (
        not np.array_equal(split.train_items, np.arange(n_items))
        or not np.array_equal(split.validation_items, eligible)
        or not np.array_equal(split.test_items, eligible)
    ):
        raise ValueError("Invalid warm item universe")
    expected_shape = (n_users, (n_items + 7) // 8)
    for packed in (split.validation_candidates_packed, split.test_candidates_packed):
        if (
            not isinstance(packed, np.ndarray)
            or packed.shape != expected_shape
            or packed.dtype != np.uint8
        ):
            raise ValueError("Invalid packed warm candidate mask")
        if n_items % 8 and np.any(packed[:, -1] >> (n_items % 8)):
            raise ValueError("Nonzero padding bits in candidate mask")
    vp, tp = split.validation_candidates_packed, split.test_candidates_packed
    if np.any(vp & tp):
        raise ValueError("Validation and test candidate pairs overlap")
    eligible_mask = np.zeros(n_items, dtype=np.uint8)
    eligible_mask[eligible] = 1
    allowed = np.packbits(eligible_mask, bitorder="little")
    if np.any((vp | tp) & ~allowed):
        raise ValueError("Rare-item candidate pairs must stay in training")
    for phase in PHASES:
        matrix = getattr(split, phase)
        rows = np.repeat(np.arange(n_users), np.diff(matrix.indptr))
        in_val = packed_contains(vp, rows, matrix.indices)
        in_test = packed_contains(tp, rows, matrix.indices)
        correct = (
            ~(in_val | in_test)
            if phase == "train"
            else in_val
            if phase == "validation"
            else in_test
        )
        if not np.all(correct):
            raise ValueError(f"{phase} positives disagree with pair assignment")
    counts = np.bincount(split.train.indices, minlength=n_items)
    if np.any(counts[eligible] == 0):
        raise ValueError("Warm held-out items must have positive training history")


def validate_folds(folds, original, *, validate_individual=True):
    """Also check cross-fold disjointness and complete eligible test coverage."""
    original = source_matrix(original)
    if not folds:
        raise ValueError("No folds supplied")
    first = folds[0]
    if len(folds) != first.n_folds or [f.fold for f in folds] != list(range(first.n_folds)):
        raise ValueError("Supply all outer folds in order, without duplicates")
    for fold in folds:
        if (fold.scenario, fold.seed, fold.n_folds, fold.validation_fraction) != (
            first.scenario,
            first.seed,
            first.n_folds,
            first.validation_fraction,
        ):
            raise ValueError("Folds have inconsistent settings")
        if validate_individual:
            fold.validate(original)
    total = sparse.csr_matrix(original.shape, dtype=np.float32)
    for fold in folds:
        if total.multiply(fold.test).nnz:
            raise ValueError("A positive save is tested in more than one outer fold")
        total += fold.test
    n_items = original.shape[1]
    if first.scenario == "warm":
        eligible = np.bincount(original.indices, minlength=n_items) >= first.n_folds
        expected = original.multiply(eligible).tocsr()
        expected.eliminate_zeros()
        seen = np.zeros_like(first.test_candidates_packed)
        for fold in folds:
            if np.any(seen & fold.test_candidates_packed):
                raise ValueError("A candidate pair is tested in multiple outer folds")
            seen |= fold.test_candidates_packed
        if not np.all(seen == np.packbits(eligible, bitorder="little")):
            raise ValueError("Warm outer test pools must cover all eligible 1 and 0 pairs")
    else:
        expected = original
        test_items = np.concatenate([fold.test_items for fold in folds])
        if not np.array_equal(np.sort(test_items), np.arange(n_items)):
            raise ValueError("Every article must be a cold test article exactly once")
    if (total != expected).nnz:
        raise ValueError("Outer test folds do not cover every eligible positive save")
